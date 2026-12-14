"""Check local resources or launch the offline voice services."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
COMPONENTS = {"server": "AudioServer.py", "diarize": "diarize_service.py",
              "tts": "tts_service.py", "client": "AudioClient.py"}


PATH_KEYS = (
    "NUMBA_CACHE_DIR", "HF_HOME", "QWEN_MODEL_PATH", "WHISPER_MODEL_PATH",
    "COMBOT_CUBLAS12_DIR", "BGE_EMBED_MODEL", "BGE_RERANKER_MODEL",
    "PYANNOTE_PIPELINE_PATH", "COSYVOICE_ROOT", "COSYVOICE_MODEL_PATH",
    "SPEAKER_MODEL_PATH", "SEPARATION_MODEL_2P", "SEPARATION_MODEL_3P",
    "COMBOT_VECTOR_DB", "COMBOT_PROJECT", "COMBOT_MANDARIN_PYTHON",
    "COMBOT_MANDARIN_MODEL", "COMBOT_DATA_DIR", "COMBOT_RECORDINGS",
)


def runtime_environment():
    settings = json.loads((ROOT / "runtime.example.json").read_text(encoding="utf-8-sig"))
    overrides = ROOT / "runtime.local.json"
    if overrides.is_file():
        settings.update(json.loads(overrides.read_text(encoding="utf-8-sig")))
    env = os.environ.copy()
    for key, value in settings.items():
        env.setdefault(key, str(value))
    for key in PATH_KEYS:
        if env.get(key):
            # Keep venv executable symlinks intact when resolving relative paths.
            env[key] = os.path.abspath(ROOT / Path(env[key]).expanduser())
    if os.name == "nt":
        env["PATH"] = os.pathsep.join([str(Path(sys.base_prefix)/"Lib/site-packages/torch/lib"),
                                        str(Path(sys.base_prefix)/"Library/bin"), env.get("PATH", "")])
    return env


def missing_resources(env):
    """Check paths for the full local pipeline without loading models or audio devices."""
    dirs = ["QWEN_MODEL_PATH", "WHISPER_MODEL_PATH", "BGE_EMBED_MODEL",
            "BGE_RERANKER_MODEL", "COSYVOICE_MODEL_PATH",
            "SPEAKER_MODEL_PATH", "SEPARATION_MODEL_2P", "SEPARATION_MODEL_3P"]
    project = Path(env["COMBOT_PROJECT"])
    db = Path(env["COMBOT_VECTOR_DB"])
    pipeline = Path(env["PYANNOTE_PIPELINE_PATH"])
    if pipeline.name == "pyannote" and (pipeline / "pyannote-speaker-diarization").is_dir():
        pipeline = pipeline / "pyannote-speaker-diarization"
    if pipeline.is_dir():
        pipeline = pipeline / "config.yaml"
    files = [pipeline, pipeline.parent / "embedding/pytorch_model.bin",
             db / "chunks.pkl", db / "embeddings.npy",
             project / ".separation-deps/clearvoice/config/inference/MossFormer2_SS_16K.yaml",
             project / "mod/MossFormer2_SS_16K/last_best_checkpoint.pt"]
    if env.get("COMBOT_MEMORY_V2") == "1" and env.get("COMBOT_MANDARIN_ENABLED") == "1":
        dirs.append("COMBOT_MANDARIN_MODEL")
        files.append(Path(env["COMBOT_MANDARIN_PYTHON"]))
    if os.name == "nt" and env.get("WHISPER_DEVICE") == "cuda" and env.get("COMBOT_CUBLAS12_DIR"):
        files.extend(Path(env["COMBOT_CUBLAS12_DIR"]) / name
                     for name in ("cublasLt64_12.dll", "cublas64_12.dll"))
    for key in dirs:
        if not env.get(key) or not Path(env[key]).is_dir():
            yield f"{key} = {env.get(key)}"
    for sub in ("cosyvoice", "third_party/Matcha-TTS/matcha"):
        path = Path(env["COSYVOICE_ROOT"]) / sub
        if not path.is_dir():
            yield str(path)
    for path in files:
        if not path.is_file():
            yield str(path)


def local_command(component,*extra):
    # bitsandbytes runs the Windows shell for the optional Gaudi backend.
    # Its stderr is in the active code page. I/O to the client/log stays UTF-8.
    options = ["-X","utf8=0"] if os.name=="nt" and component=="server" else []
    return [sys.executable,*options,"-u",str(ROOT/COMPONENTS[component]),*extra]


def run_all():
    env = runtime_environment()
    processes = []
    markers = {"tts": "CosyVoice listening", "diarize": "服务启动", "server": "等待客户端连接"}

    def forward(name, proc, ready):
        for line in proc.stdout:
            print(f"[{name}] {line}", end="", flush=True)
            if markers[name] in line:
                ready.set()

    try:
        for name in ("tts", "diarize", "server"):
            proc = subprocess.Popen(local_command(name),
                                    cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace")
            processes.append(proc)
            ready = threading.Event()
            threading.Thread(target=forward, args=(name,proc,ready), daemon=True).start()
            deadline = time.monotonic() + 240
            while not ready.wait(.2):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{name} startup failed. See output above.")
        client = subprocess.Popen([sys.executable, "-u", str(ROOT/COMPONENTS["client"])],
                                  cwd=ROOT, env=env)
        processes.append(client)
        while client.poll() is None:
            if any(proc.poll() is not None for proc in processes[:-1]):
                raise RuntimeError("A voice service exited. See output above.")
            time.sleep(.5)
        return client.returncode
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=[*COMPONENTS, "all", "check"])
    args, extra = parser.parse_known_args()
    if args.component == "check":
        missing = list(missing_resources(runtime_environment()))
        if missing:
            print("Missing local resources for the full pipeline:", *missing, sep="\n  ")
            raise SystemExit(1)
        print("Resource paths found. Models and audio devices have not been opened.")
        raise SystemExit(0)
    if args.component == "all":
        raise SystemExit(run_all())
    raise SystemExit(subprocess.call(local_command(args.component,*extra),
                                     env=runtime_environment(), cwd=ROOT))
