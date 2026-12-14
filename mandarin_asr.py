"""Small synchronous client, isolated from the main server's PyTorch environment."""
import atexit
import base64
import contextlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import numpy as np


class MandarinDecoder:
    def __init__(self, executable, weights):
        self.lock = threading.Lock()
        self.replies = queue.Queue()
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
        # A venv interpreter can be a symlink to a Python without FunASR.
        runtime = Path(executable).absolute()
        if not runtime.is_file():
            raise FileNotFoundError(runtime)
        env["PATH"] = os.pathsep.join((str(runtime.parent), str(runtime.parent/"Library/bin"),
                                       str(runtime.parent/"Lib/site-packages/torch/lib"), env["PATH"]))
        self.proc = subprocess.Popen(
            [str(runtime), "-u", str(Path(__file__).with_name("mandarin_worker.py")), str(weights)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, name="MandarinASRReader", daemon=True).start()
        try:
            if not self._next(120).get("ready"):
                raise RuntimeError("Cannot initialize the Mandarin decoder")
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def _read(self):
        try:
            for line in self.proc.stdout:
                if line.startswith(b"{"):
                    with contextlib.suppress(ValueError):
                        record = json.loads(line.decode("utf8"))
                        if isinstance(record, dict) and any(k in record for k in ("text","ready","error")):
                            self.replies.put(record)
        finally:
            self.replies.put({"error":"decoder ended"})

    def _next(self, timeout):
        try:
            msg = self.replies.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError("ASR decoder response timed out")
        if msg.get("error"):
            raise RuntimeError(msg["error"])
        return msg

    def transcribe(self, audio):
        data = np.ascontiguousarray(audio, dtype="<f4")
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError("Mandarin decoder unavailable")
            self.proc.stdin.write(base64.b64encode(data.tobytes()) + b"\n")
            self.proc.stdin.flush()
            return self._next(20)

    def close(self):
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)
