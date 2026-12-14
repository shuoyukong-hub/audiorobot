"""Offline Mandarin recognizer. Run with the separate SenseVoice Python environment.

Protocol consists only of base64 float32 samples on stdin and JSON results on stdout.
No speaker identity, memory, test prompt or known answer is sent to this process.
"""
from pathlib import Path
import base64
import json
import os
import re
import sys
import time

protocol = sys.stdout.buffer
sys.stdout = sys.stderr


def send(obj):
    protocol.write(json.dumps(obj, ensure_ascii=True).encode("ascii") + b"\n")
    protocol.flush()


def main():
    import numpy as np
    import torch
    from funasr import AutoModel
    torch.set_num_threads(4)
    folder = Path(sys.argv[1]).resolve(strict=True)
    alphabet = json.loads((folder / "tokens.json").read_text(encoding="utf-8-sig"))
    model = AutoModel(model=str(folder), device="cpu", disable_update=True, disable_pbar=True,
                      disable_log=True, ncpu=4)
    # Inference cannot depend on the number, order or timing of earlier calls.
    # The bundled WavFrontend otherwise dithers each frame on every request.
    frontend = model.kwargs["frontend"]
    frontend.dither = float(os.getenv("COMBOT_ASR_DITHER","0"))
    if not 0 <= frontend.dither <= 1:
        raise ValueError("COMBOT_ASR_DITHER must be between zero and one")
    print("[asr] WavFrontend dither",frontend.dither,flush=True)
    trace = []

    def store_logits(_module, _args, tensor):
        # The first four output positions encode language, emotion and other metadata.
        trace.append(tensor[0, 4:].detach().float().log_softmax(dim=-1).topk(9))

    model.model.ctc.ctc_lo.register_forward_hook(store_logits)
    send({"ready": True})
    for line in sys.stdin.buffer:
        trace.clear()
        started = time.perf_counter()
        try:
            if len(line) > 4_000_000:
                raise ValueError("Oversized turn")
            x = np.frombuffer(base64.b64decode(line.strip(), validate=True), dtype="<f4").copy()
            if not len(x) or not np.isfinite(x).all():
                raise ValueError("Invalid input")
            if frontend.dither:
                # Restore reproducibility even if the deployment requests nonzero dither.
                torch.manual_seed(0)
            result = model.generate(input=x, language="zh", use_itn=True, batch_size_s=0, disable_pbar=True)
            text = re.sub(r"<\|.*?\|>", "", result[0]["text"]).strip() if result else ""
            tokens = []
            if trace:
                values, ids = trace[-1]
                previous = None
                for vs, ix in zip(values.tolist(), ids.tolist()):
                    if ix[0] != model.model.blank_id and ix[0] != previous:
                        tokens.append([(alphabet[k], round(v, 3)) for k, v in zip(ix, vs) if vs[0] - v <= 6.0])
                    previous = ix[0]
            send({"text": text, "tokens": tokens, "elapsed_ms": 1000*(time.perf_counter()-started)})
        except Exception as exc:
            send({"error": type(exc).__name__})


if __name__ == "__main__":
    main()
