"""Local CosyVoice SFT WebSocket service for the combot PCM protocol."""
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed


def load_voice():
    root = Path(os.getenv("COSYVOICE_ROOT", "mod/CosyVoice")).resolve()
    weights = Path(os.getenv("COSYVOICE_MODEL_PATH", "mod/CosyVoice-300M-SFT")).resolve()
    if not (root / "cosyvoice").is_dir() or not weights.is_dir():
        raise FileNotFoundError(f"CosyVoice source or weights missing: {root}, {weights}")
    sys.path[:0] = [str(root), str(root / "third_party" / "Matcha-TTS")]
    from cosyvoice.cli.cosyvoice import AutoModel
    import torch
    model = AutoModel(model_dir=str(weights), fp16=torch.cuda.is_available())
    configure_stream(model)
    return model


def configure_stream(model):
    # CosyVoice v1 uses a variable hop. Keep the overlap and vocoder caches intact.
    engine = getattr(model, "model", None)
    if not hasattr(engine, "token_min_hop_len"):
        return
    rate = engine.flow.input_frame_rate
    ms = max(600,min(2000,int(os.getenv("COMBOT_TTS_FIRST_HOP_MS","1400"))))
    hop = max(round(rate * ms/1000), engine.token_overlap_len + 1)
    engine.token_min_hop_len = min(engine.token_min_hop_len, hop)
    print(f"[tts] first hop={engine.token_min_hop_len} overlap={engine.token_overlap_len}", flush=True)


async def serve_voice(model):
    voices = model.list_available_spks()
    default = "中文女" if "中文女" in voices else voices[0]
    # Finish warm-up before announcing readiness. No warm-up audio reaches a client.
    for _ in model.inference_sft("你好，语音服务已就绪。", default, stream=True):
        pass
    inference = asyncio.Lock()

    async def handle(ws):
        async for message in ws:
            request_id = None
            try:
                request = json.loads(message)
                text = request["text"].strip()
                speaker = request.get("speaker", default)
                request_id = request["request_id"]
                if not text or speaker not in voices:
                    raise ValueError("empty text or unknown voice")
                async with inference:
                    await ws.send(json.dumps(dict(status="success", request_id=request_id,
                                                  sample_rate=model.sample_rate, streaming=True)))
                    chunks = model.inference_sft(text, speaker, stream=True)
                    try:
                        while True:
                            chunk = await asyncio.to_thread(next, chunks, None)
                            if chunk is None:
                                break
                            wave = chunk["tts_speech"].detach().cpu().numpy().reshape(-1)
                            pcm = (np.clip(wave, -1, 1) * 32767).astype("<i2")
                            await ws.send(pcm.tobytes())
                    finally:
                        chunks.close()
                    await ws.send(json.dumps(dict(status="end", request_id=request_id)))
            except ConnectionClosed:
                return
            except Exception as exc:
                await ws.send(json.dumps(dict(status="error", request_id=request_id, message=str(exc))))

    async with websockets.serve(handle, "127.0.0.1", 8765):
        print("CosyVoice listening on ws://127.0.0.1:8765", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(serve_voice(load_voice()))
