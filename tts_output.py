"""Ordered TTS requests, a reusable WebSocket, and length-prefixed PCM16."""
import audioop
import json
import queue
import select
import struct
import threading
import time
import uuid

from websockets.sync.client import connect


class SpeechOutput:
    def __init__(self, conn, url, sample_rate):
        self.conn = conn
        self.url = url
        self.sample_rate = sample_rate
        self.pending = queue.Queue(maxsize=30)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, text):
        if self.stopped.is_set():
            print("[tts] output closed, skipping phrase",flush=True)
            return False
        try:
            # Keep order and apply bounded backpressure for a temporary burst.
            # A permanently blocked device must not stall every voice client.
            self.pending.put(text,timeout=1.5)
            print("[tts] queued", flush=True)
            return True
        except queue.Full:
            print("[tts] output queue full, skipping phrase",flush=True)
            return False

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=1)

    def _run(self):
        ws = None
        try:
            while not self.stopped.is_set():
                try:
                    text = self.pending.get(timeout=0.1)
                except queue.Empty:
                    continue
                for attempt in range(2):
                    delivered = False
                    try:
                        if ws is None:
                            ws = connect(self.url, open_timeout=3, close_timeout=1)
                        started = time.monotonic()
                        request_id = uuid.uuid4().hex
                        ws.send(json.dumps(dict(text=text, request_id=request_id)))
                        header = json.loads(ws.recv(timeout=30))
                        if header.get("status") != "success" or header.get("request_id") != request_id:
                            raise ValueError(f"invalid TTS header: {header}")
                        rate = int(header["sample_rate"])
                        state = None
                        pcm_bytes = 0
                        while not self.stopped.is_set():
                            frame = ws.recv(timeout=30)
                            if isinstance(frame, str):
                                if json.loads(frame).get("status") != "end":
                                    raise ValueError("incomplete TTS stream")
                                print(f"[tts] completed pcm_bytes={pcm_bytes}", flush=True)
                                break
                            pcm, state = audioop.ratecv(frame, 2, 1, rate, self.sample_rate, state)
                            if pcm:
                                pcm_bytes += len(pcm)
                                packet = memoryview(struct.pack(">I", len(pcm)) + pcm)
                                deadline = time.monotonic() + 5
                                while packet:
                                    if self.stopped.is_set():
                                        return
                                    if time.monotonic() > deadline:
                                        raise TimeoutError("client playback stalled")
                                    if select.select([], [self.conn], [], 0.1)[1]:
                                        count = self.conn.send(packet[:16384])
                                        if not count:
                                            raise ConnectionError("client closed")
                                        if not delivered:
                                            print(f"[tts] first_pcm_sent_ms={1000*(time.monotonic()-started):.1f}")
                                        delivered = True
                                        packet = packet[count:]
                        break
                    except Exception as exc:
                        print(f"[tts] request failed: {exc}")
                        if ws:
                            ws.close()
                        ws = None
                        if delivered or attempt or self.stopped.is_set():
                            break
        finally:
            if ws:
                ws.close()
