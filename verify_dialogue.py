"""Replay a labelled WAV through the live services and verify the returned audio and memory."""
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf

from AudioClient import AudioClient, CircularQueue
from run_local import ROOT, local_command, runtime_environment


class PlaybackProbe(AudioClient):
    def __init__(self):
        super().__init__(CircularQueue(50))
        self.rendered = []
        self.sample_count = 0
        self.lock = threading.Lock()

    def _write_playback(self, stream, chunk):
        super()._write_playback(stream, chunk)
        with self.lock:
            self.rendered.append(chunk.copy().reshape(-1))
            self.sample_count += len(chunk)

    def take(self):
        with self.lock:
            audio = np.concatenate(self.rendered)
            self.rendered.clear()
            self.sample_count = 0
            return audio


def wait_for(check, processes, seconds, name):
    end = time.monotonic()+seconds
    while time.monotonic()<end:
        for key, proc in processes.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{key} exited with {proc.returncode}. See {key}.log")
        result = check()
        if result:
            return result
        time.sleep(.1)
    raise TimeoutError(name)


def read_log(path, offset=0):
    with path.open("rb") as logfile:
        logfile.seek(offset)
        return logfile.read().decode("utf-8", errors="replace")


def run(wav, manifest, dest):
    dest.mkdir(parents=True, exist_ok=False)
    wave, rate = sf.read(wav, dtype="float32")
    assert wave.ndim==1 and rate==16000
    turns = json.loads(manifest.read_text(encoding="utf8"))
    settings = runtime_environment()
    settings.update(COMBOT_DATA_DIR=str(dest/"state"), COMBOT_RECORDINGS=str(dest/"recordings"),
                    COMBOT_HOST="127.0.0.1", COMBOT_BIND_HOST="127.0.0.1",
                    PYTHONUNBUFFERED="1", PYANNOTE_METRICS_ENABLED="0")
    ports = {"tts":8765,"diarize":8767,"server":9000}
    for port in ports.values():
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1",port)) == 0:
                raise RuntimeError(f"port {port} already in use; stop existing services for isolated test")
    handles, processes = {}, {}
    client = None
    results, returned = [], []
    report = {"device":sd.query_devices(kind="output")["name"], "turns":results}
    log = dest/"server.log"
    try:
        for key, marker in (("tts","CosyVoice listening"),("diarize","服务启动"),("server","等待客户端连接")):
            logfile = dest/(key+".log")
            handle = handles[key] = logfile.open("wb")
            proc = processes[key] = subprocess.Popen(
                local_command(key), cwd=ROOT, env=settings,
                stdout=handle, stderr=subprocess.STDOUT, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            wait_for(lambda:marker in read_log(logfile), processes, 240, f"{key} startup")
        for turn in turns:
            if client is None or turn.get("reconnect"):
                if client:
                    client.stop()
                client = PlaybackProbe()
                client.start()
                wait_for(client.is_connected,processes,15,"TCP connection")
            offset = log.stat().st_size
            clip = wave[turn["start_sample"]:turn["end_sample"]]
            for frame in np.array_split(np.r_[clip,np.zeros(11200,np.float32)], max(1,(len(clip)+11200)//800)):
                client.audio_queue.put(frame)
                time.sleep(len(frame)/rate)

            def complete():
                events = read_log(log,offset)
                queued = events.count("[tts] queued")
                sizes = re.findall(r"\[tts\] completed pcm_bytes=(\d+)",events)
                full = re.findall(r"LLM完整输出: ([^\r\n]+)",events)
                if full and queued and queued==len(sizes) and client.sample_count*2==sum(map(int,sizes)):
                    return events
            events = wait_for(complete, processes, 180, f"audio delivery for {turn['label']}")
            roles = re.findall(r"\(speaker=([^,]+), conf=([.\d]+)",events)
            replies = re.findall(r"LLM完整输出: ([^\r\n]+)",events)
            asr = re.findall(r"turn识别: \[[^\]]+\] (.*?)\.\.\. ",events)
            audio = client.take()
            returned.extend([audio,np.zeros(rate//2,np.float32)])
            sf.write(dest/f"turn-{len(results)+1:03d}-reply.wav",audio,rate)
            result = dict(label=turn["label"], speaker_ids=[r[0] for r in roles], confidences=[r[1] for r in roles],
                          transcript=asr, reply=replies, rendered_samples=len(audio),
                          rms=float(np.sqrt(np.mean(audio**2))), connection=list(client.sock.getsockname()))
            results.append(result)
            print(json.dumps(result,ensure_ascii=False),flush=True)
        for key, proc in processes.items():
            if proc.poll() is not None: raise RuntimeError(key+" failed")
        logs=read_log(log)
        if "分段微服务不可用" in logs or "ECAPA 声纹模型不可用" in logs:
            raise RuntimeError("unexpected perception fallback")
        identities={}
        for turn,res in zip(turns,results):
            ids=set(res["speaker_ids"])
            assert len(ids)==1 and "unknown" not in ids, res
            sid=ids.pop()
            assert identities.setdefault(turn["voice"],sid)==sid,res
            assert res["rms"]>0.001 and res["rendered_samples"]>rate//4,res
            if turn.get("recall"):
                assert turn["fact"] in "".join(res["reply"]),res
                assert turn["other_fact"] not in "".join(res["reply"]),res
        assert len(set(identities.values()))==2
        mode = settings["COMBOT_MEMORY_MODE"]
        v2 = settings["COMBOT_MEMORY_V2"] == "1"
        folder = "memories_v2_" + mode if v2 else ("memories" if mode == "summary" else "memories_" + mode)
        memories=[json.loads(f.read_text(encoding="utf8")) for f in (dest/"state"/folder).glob("*.json")]
        assert len(memories)==2
        for voice,sid in identities.items():
            turn=next(t for t in turns if t["voice"]==voice)
            if v2:
                data=next(m for m in memories if m["owner_v2"]["speaker"] == sid)
            else:
                data=next(m for m in memories if sid in m["speaker_map"])
            history=data["recent_messages"]
            assert data["turn_count"]==sum(t["voice"]==voice for t in turns)
            assert turn["fact"] in "".join(m["content"] for m in history) and turn["other_fact"] not in "".join(m["content"] for m in history)
        report.update(passed=True,identities=identities)
    finally:
        if client: client.stop()
        for proc in reversed(list(processes.values())):
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=15)
        for handle in handles.values(): handle.close()
        if returned: sf.write(dest/"replies.wav",np.concatenate(returned),rate)
        (dest/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path, default=ROOT/"verification"/datetime.now().strftime("%Y%m%d-%H%M%S"))
    args=parser.parse_args()
    print(json.dumps(run(args.wav,args.manifest,args.out.resolve()),ensure_ascii=False,indent=2))
