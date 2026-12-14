"""
说话人分段 WebSocket 微服务。

在独立 Conda 环境中运行，通过 WebSocket 接收混合音频，返回说话人分段结果。
协议：
  请求：先发 JSON 文本帧（元数据），再发 binary 帧（float32 PCM 音频）
  响应：返回 JSON 文本帧（分段结果 + 每个 turn 的音频 base64）

启动方式：
  conda activate diarize
  python diarize_service.py [--port 8767] [--device cuda]
"""

import os
import sys
import json
import time
import base64
import asyncio
import argparse
import tempfile
import traceback
from typing import Dict, List, Optional

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SAMPLE_RATE = 16000
DEFAULT_PORT = 8767
DEFAULT_HOST = "127.0.0.1"

pyannote_pipeline = None
separation_models: Dict[int, object] = {}


def resolve_pyannote_pipeline_path() -> str:
    default_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mod", "pyannote")
    pipeline_path = os.environ.get("PYANNOTE_PIPELINE_PATH", default_root)
    if os.path.isdir(pipeline_path) and os.path.basename(pipeline_path) == "pyannote":
        candidate = os.path.join(pipeline_path, "pyannote-speaker-diarization")
        if os.path.isdir(candidate):
            pipeline_path = candidate
    return pipeline_path


def resolve_separation_model_source(num_speakers: int) -> str:
    env_key = f"SEPARATION_MODEL_{num_speakers}P"
    local_path = os.environ.get(
        env_key,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "mod", f"sepformer-wsj0{num_speakers}mix"),
    )
    if os.path.isdir(local_path):
        return local_path
    if num_speakers >= 3:
        return "speechbrain/sepformer-wsj03mix"
    return "speechbrain/sepformer-wsj02mix"


def load_pyannote_pipeline():
    global pyannote_pipeline
    if pyannote_pipeline is not None:
        return pyannote_pipeline

    from speaker_registry import patch_torchaudio_for_speechbrain
    patch_torchaudio_for_speechbrain()
    from pyannote.audio import Pipeline

    pipeline_path = resolve_pyannote_pipeline_path()
    if os.path.isdir(pipeline_path):
        pipeline_path = os.path.join(pipeline_path, "config.yaml")
    if not os.path.isfile(pipeline_path):
        raise RuntimeError(f"未找到本地 pyannote pipeline 路径: {pipeline_path}")

    print(f"📦 加载 pyannote pipeline: {pipeline_path}")
    pyannote_pipeline = Pipeline.from_pretrained(pipeline_path)
    print("✅ pyannote pipeline 加载完成")
    return pyannote_pipeline


def load_separation_model(num_speakers: int, device: str):
    if num_speakers in separation_models:
        return separation_models[num_speakers]

    from speaker_registry import patch_torchaudio_for_speechbrain
    patch_torchaudio_for_speechbrain()
    from speechbrain.utils.fetching import LocalStrategy
    from speechbrain.inference.separation import SepformerSeparation

    model_source = resolve_separation_model_source(num_speakers)
    cache_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "separation_cache", f"{num_speakers}spk"
    )
    os.makedirs(cache_dir, exist_ok=True)
    print(f"📦 加载 SepFormer ({num_speakers}人): {model_source}")
    model = SepformerSeparation.from_hparams(
        source=model_source,
        savedir=cache_dir,
        run_opts={"device": device},
        local_strategy=LocalStrategy.NO_LINK,
    )
    separation_models[num_speakers] = model
    print(f"✅ SepFormer ({num_speakers}人) 加载完成")
    return model


def diarize(audio: np.ndarray, sample_rate: int, min_segment_sec: float = 0.25, merge_gap_sec: float = 0.15) -> List[Dict]:
    import torch

    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).reshape(1, -1)
    output = load_pyannote_pipeline()({"waveform": waveform, "sample_rate": sample_rate})
    diarization = getattr(output, "speaker_diarization", output)
    audio_duration = len(audio) / sample_rate
    raw_turns: List[Dict] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        start_s = max(0.0, float(turn.start))
        end_s = min(audio_duration, float(turn.end))
        if end_s - start_s < min_segment_sec:
            continue
        raw_turns.append({
            "speaker": str(speaker),
            "start": start_s,
            "end": end_s,
            "overlap": False,
        })

    if not raw_turns:
        return [{"speaker": "SPEAKER_00", "start": 0.0, "end": audio_duration, "overlap": False}]

    return partition_turns(raw_turns)


def partition_turns(turns):
    """Partition time into disjoint spans having the same active speakers."""
    events = {}
    for turn in turns:
        if turn["end"] <= turn["start"]:
            continue
        for t, delta in ((turn["start"], 1), (turn["end"], -1)):
            events.setdefault(t, []).append((turn["speaker"], delta))
    active, spans = {}, []
    previous = None
    for t, changes in sorted(events.items()):
        labels = tuple(sorted(active))
        if previous is not None and labels:
            if spans and spans[-1]["labels"] == labels and spans[-1]["end"] == previous:
                spans[-1]["end"] = t
            else:
                spans.append(dict(start=previous, end=t, labels=labels, speaker="+".join(labels),
                                  overlap=len(labels) > 1))
        for label, delta in changes:
            active[label] = active.get(label, 0) + delta
            if not active[label]:
                del active[label]
        previous = t
    return spans


def resolve_scene(scene=None):
    value = scene or os.environ.get("COMBOT_SCENE", "test_drive")
    aliases = {"外呼": "outbound", "试驾": "test_drive", "outbound": "outbound", "test_drive": "test_drive"}
    if value not in aliases:
        raise ValueError(f"Unsupported audio scene: {value}")
    return aliases[value]


def separation_model_name(count, scene):
    if count >= 3:
        return "sepformer-wsj03mix"
    return "MossFormer2_SS_16K" if resolve_scene(scene) == "outbound" else "sepformer-wsj02mix"


def separate_overlap(audio, estimated_speakers, device, scene=None):
    import torch
    from pathlib import Path
    from torchaudio.functional import resample

    count = 2 if estimated_speakers <= 2 else 3
    name = separation_model_name(count, scene)
    try:
        if name == "MossFormer2_SS_16K":
            from types import SimpleNamespace
            import yaml
            base = Path(os.environ.get("COMBOT_PROJECT") or Path(__file__).resolve().parent)
            deps = base / ".separation-deps"
            for directory in (deps, deps / "clearvoice"):
                if str(directory) not in sys.path:
                    sys.path.insert(0, str(directory))
            from models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
            key = (name, device)
            if key not in separation_models:
                config = deps / "clearvoice/config/inference/MossFormer2_SS_16K.yaml"
                args = SimpleNamespace(**yaml.safe_load(config.read_text(encoding="utf8")))
                net = MossFormer2_SS_16K(args).model
                path = base / "mod" / name / "last_best_checkpoint.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                weights = checkpoint.get("model", checkpoint)
                net.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()}, strict=True)
                separation_models[key] = net.eval().to(device)
            with torch.inference_mode():
                x = torch.as_tensor(audio, dtype=torch.float32, device=device)[None]
                power = x.square()
                active = power[power > power.mean()]
                gain = 10 ** (-25 / 20) / active.mean().sqrt().clamp_min(1e-8) if active.numel() else 1.0
                width = max(32000, ((len(audio) + 15) // 16) * 16)
                x = torch.nn.functional.pad(x * gain, (0, width - len(audio)))
                stems = torch.stack(separation_models[key](x))[:, 0, :len(audio)] / gain
        else:
            model = load_separation_model(count, device)
            with torch.inference_mode():
                x = torch.as_tensor(audio, dtype=torch.float32, device=device)[None]
                rate = int(getattr(model.hparams, "sample_rate", 8000))
                separated = model.separate_batch(resample(x, SAMPLE_RATE, rate))
                stems = resample(separated[0].T, rate, SAMPLE_RATE)[:, :len(audio)]
        out = stems.cpu().numpy()
        if out.shape != (count, len(audio)) or not np.isfinite(out).all():
            raise ValueError("Invalid separated audio")
        out = out / max(1.0, float(np.abs(out).max()) / 0.98)
        if np.any(np.max(np.abs(out), axis=1) <= 1e-7):
            return [audio]
        return list(out)
    except Exception as exc:
        print(f"Separation failed ({name}): {exc}", flush=True)
        return [audio]


def segment_audio(audio: np.ndarray, sample_rate: int, start_s: float, end_s: float) -> np.ndarray:
    start_idx = max(0, int(start_s * sample_rate))
    end_idx = min(len(audio), int(end_s * sample_rate))
    if end_idx <= start_idx:
        return np.zeros(0, dtype=np.float32)
    return audio[start_idx:end_idx].astype(np.float32)


def stream_pair_score(streams):
    """Measure speech in both outputs, independently of their relative loudness."""
    if len(streams) != 2:
        return 0.0
    from faster_whisper.vad import get_vad_model

    voices = []
    normalized = []
    for stream in streams:
        if len(stream) < 2048 or not np.isfinite(stream).all():
            return 0.0
        signal = np.asarray(stream, dtype=np.float32)
        signal = signal - np.mean(signal)
        peak = float(np.max(np.abs(signal)))
        if peak < 1e-6:
            return 0.0
        signal = signal * (.8 / peak)
        normalized.append(signal)
        padded = np.pad(signal, (0, (-len(signal)) % 512))
        probs = get_vad_model()(padded).reshape(-1)
        # Four consecutive frames (128 ms) must contain speech on the weaker track.
        voices.append(float(np.max(np.convolve(probs, np.ones(4)/4, mode="valid"))))
    a, b = normalized
    coherence = abs(float(a @ b)) / max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1e-10)
    return min(voices) * max(0., 1. - coherence)


def credible_second_stream(streams):
    return stream_pair_score(streams) >= .80



PROBE_SPEECH_THRESHOLD = 0.90


def meeting_candidates(audio, rate, device, turns, registered, refine=False):
    # Partitioning a short overlapping exchange can leave only a few frames
    # for embedding. Propose intact windows without forcing a speaker count.
    if registered < 2 or not .45 <= len(audio)/rate <= 5.0:
        return []
    overlap = any(t['overlap'] for t in turns)
    if not overlap and len(turns) != 1:
        return []
    proposals = []
    routes = [(2, 'outbound'), (2, 'test_drive')]
    if registered >= 3:
        routes.append((3, 'test_drive'))
    for count, scene in routes:
        name = separation_model_name(count, scene)
        stems = separate_overlap(audio, count, device, scene)
        print('[window_probe]', name, len(stems), flush=True)
        if len(stems) != count:
            continue
        proposals.append(dict(model=name, detected=overlap,
            streams=[base64.b64encode(np.asarray(x, dtype='<f4').tobytes()).decode('ascii')
                     for x in stems]))
        if refine and count==3 and overlap and rate==16000:
            try:
                from residual_voice import proposals as refine_pairs
                proposals[-1]["residuals"]=refine_pairs(audio,stems,
                    lambda x:separate_overlap(x,2,device,"outbound"))
            except Exception as exc:
                print("[residual] keeping first pass:",repr(exc),flush=True)
    return proposals


def process_request(audio: np.ndarray, sample_rate: int, segment_id: str, device: str, scene=None, verify_probe=False, registered=0, ecapa_only=False) -> Dict:
    meeting_route = (os.getenv("COMBOT_TRACK_SEP", "1") == "1" and scene is None
                     and not os.environ.get("COMBOT_SCENE"))
    scene = resolve_scene(scene)
    start_time = time.time()
    turns = diarize(audio, sample_rate)
    diarize_time = time.time() - start_time

    result_turns: List[Dict] = []
    backup_pair = None

    for turn in turns:
        turn_audio = segment_audio(audio, sample_rate, turn["start"], turn["end"])
        if len(turn_audio) == 0:
            continue

        probe = (meeting_route and len(turns) == 1 and not turn["overlap"]
                 and 0.60 <= len(turn_audio)/sample_rate <= 1.50)
        split_route = scene
        provisional = False
        if turn["overlap"] or probe:
            start = int(turn["start"] * sample_rate)
            count = 2 if probe else min(3, len(turn["labels"]))
            if meeting_route and count == 2:
                split_route = 'outbound'
            width = max(len(turn_audio), int(0.8 * sample_rate))
            offset = max(0, min(start - (width - len(turn_audio)) // 2, len(audio) - width))
            if meeting_route and count == 2:
                # Preserve the neighboring acoustic context before cropping back to the span.
                pad = int(.24 * sample_rate)
                right = min(len(audio), offset + width + pad)
                offset = max(0, offset - pad)
                width = max(width, right - offset)
            context = audio[offset:offset + width]
            if len(context) < width:
                context = np.pad(context, (0, width - len(context)))
            streams = separate_overlap(context, count, device, split_route)
            crop = start - offset
            separated = [stream[crop:crop + len(turn_audio)] for stream in streams]
            pair_scores = {}
            if meeting_route and count == 2:
                try:
                    first = stream_pair_score(separated)
                    pair_scores[split_route] = first
                    if probe or first < .80:
                        alternate = separate_overlap(context, count, device, 'test_drive')
                        cropped = [stream[crop:crop + len(turn_audio)] for stream in alternate]
                        second = stream_pair_score(cropped)
                        pair_scores['test_drive'] = second
                        if (probe and verify_probe and os.getenv("COMBOT_PAIR_RETRY", "1")=="1"
                                and .35 <= max(first, second)
                                and (max(first, second) < PROBE_SPEECH_THRESHOLD or os.getenv("COMBOT_MEMORY_V2") == "1")
                                and len(separated)==len(cropped)==2):
                            backup_route, backup = ('outbound', separated) if second > first else ('test_drive', cropped)
                            backup_pair = dict(model=separation_model_name(2, backup_route),
                                               audio=[base64.b64encode(x.astype(np.float32).tobytes()).decode('ascii')
                                                      for x in backup])
                        if len(cropped) == 2 and (second > first or len(separated) != 2):
                            split_route, streams, separated = 'test_drive', alternate, cropped
                    if probe and max(pair_scores.values()) < PROBE_SPEECH_THRESHOLD:
                        provisional = verify_probe and max(pair_scores.values()) >= .35 and len(separated) == 2
                        if not provisional:
                            separated = []
                except Exception as exc:
                    print(f"[meeting_vad] speech evidence unavailable: {exc}", flush=True)
                    if probe:
                        separated = []
            if probe and verify_probe and os.getenv("COMBOT_MEMORY_V2") == "1" and separated:
                # A non-overlap VAD span is only a hypothesis. Require two different
                # confident speaker matches even when the pair has high speech energy.
                provisional = True
            if meeting_route:
                print("[meeting_split] " + json.dumps(dict(segment=segment_id,start=turn["start"],
                      end=turn["end"],path="probe" if probe else "detected",
                      model=separation_model_name(count,split_route),outputs=len(streams),
                      scores=pair_scores,provisional=provisional,accepted=len(separated)>1)),flush=True)
        else:
            separated = []
        if separated:
            for sep_idx, sep_audio in enumerate(separated):
                if len(sep_audio) == 0:
                    continue
                audio_bytes = sep_audio.astype(np.float32).tobytes()
                result_turns.append({
                    "start": turn["start"],
                    "end": turn["end"],
                    "speaker": f"{turn['speaker']}_sep{sep_idx + 1}" if len(separated) > 1 else turn["speaker"],
                    "overlap": True,
                    "separation_applied": len(separated) > 1,
                    "verify_probe": provisional,
                    "separation_model": separation_model_name(count, split_route) if len(separated) > 1 else None,
                    "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
                })
        else:
            audio_bytes = turn_audio.astype(np.float32).tobytes()
            result_turns.append({
                "start": turn["start"],
                "end": turn["end"],
                "speaker": turn["speaker"],
                "overlap": False,
                "separation_applied": False,
                "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
            })

    candidates = []
    if (meeting_route and verify_probe and registered >= 2 and
            (not ecapa_only or any(t.get("overlap") for t in turns))):
        try:
            refine=(ecapa_only and os.getenv("COMBOT_MEMORY_V2")=="1"
                    and os.getenv("COMBOT_TRIPLE_REFINE","1")=="1")
            candidates = meeting_candidates(audio, sample_rate, device, turns, registered,refine=refine)
        except Exception as exc:
            print(f"[window_probe] keeping original turns: {exc}", flush=True)
    total_time = time.time() - start_time
    print(
        f"🧩 [{segment_id}] 分段完成: {len(result_turns)} turns, "
        f"diarize={diarize_time:.3f}s, total={total_time:.3f}s"
    )

    return {
        "segment_id": segment_id,
        "turns": result_turns,
        "backup_pair": backup_pair,
        "candidates": candidates,
        "diarize_time": diarize_time,
        "total_time": total_time,
    }


async def handle_client(websocket, device: str, inference_lock):
    try:
        async for message in websocket:
            if isinstance(message, str):
                try:
                    metadata = json.loads(message)
                except json.JSONDecodeError:
                    await websocket.send(json.dumps({"error": "无效的 JSON 元数据"}))
                    continue

                segment_id = metadata.get("segment_id", "unknown")
                sample_rate = int(metadata.get("sample_rate", SAMPLE_RATE))

                try:
                    audio_data = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                except asyncio.TimeoutError:
                    await websocket.send(json.dumps({"error": "等待音频数据超时", "segment_id": segment_id}))
                    continue

                if not isinstance(audio_data, bytes):
                    await websocket.send(json.dumps({"error": "音频数据应为 binary 帧", "segment_id": segment_id}))
                    continue

                audio = np.frombuffer(audio_data, dtype=np.float32)
                if len(audio) == 0:
                    await websocket.send(json.dumps({
                        "segment_id": segment_id,
                        "turns": [],
                    }))
                    continue

                try:
                    if sample_rate != SAMPLE_RATE:
                        raise ValueError("expected 16000 Hz audio")
                    async with inference_lock:
                        result = await asyncio.to_thread(process_request, audio, sample_rate, segment_id, device, metadata.get("scene"), metadata.get("verify_probe") is True, int(metadata.get("registered", 0)), metadata.get("ecapa_only") is True)
                    await websocket.send(json.dumps(result, ensure_ascii=False))
                except Exception as e:
                    print(f"❌ 处理请求失败 [{segment_id}]: {e}")
                    traceback.print_exc()
                    await websocket.send(json.dumps({
                        "error": str(e),
                        "segment_id": segment_id,
                        "turns": [],
                    }))
            else:
                await websocket.send(json.dumps({"error": "请先发送 JSON 元数据帧"}))
    except Exception as e:
        print(f"⚠️ 客户端连接异常: {e}")


async def main(host: str, port: int, device: str):
    import websockets

    print("=" * 60)
    print("🧩 说话人分段 WebSocket 微服务")
    print("=" * 60)
    print(f"地址: ws://{host}:{port}")
    print(f"设备: {device}")
    print(f"pyannote 路径: {resolve_pyannote_pipeline_path()}")
    print("=" * 60)

    print("📦 预加载 pyannote pipeline...")
    import torch
    load_pyannote_pipeline().to(torch.device(device))

    print(f"🚀 服务启动: ws://{host}:{port}")
    inference_lock = asyncio.Lock()
    async with websockets.serve(
        lambda ws: handle_client(ws, device, inference_lock),
        host,
        port,
        max_size=50 * 1024 * 1024,
        ping_interval=30,
        ping_timeout=10,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="说话人分段 WebSocket 微服务")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="监听地址")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="监听端口")
    parser.add_argument("--device", type=str, default="cuda", help="推理设备 (cuda/cpu)")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.host, args.port, args.device))
    except KeyboardInterrupt:
        print("\n🛑 分段服务已停止")
