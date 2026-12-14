"""Cancellable CPU-only ASR preview during an endpoint's silence interval.

Per-connection slots do not retain words once a new speech span is observed.
Only the final, sample-identical, non-separated solo stream can use the result.
No tracking, text generation, retrieval, saving or playback is speculative.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
import numpy as np


@dataclass
class Ticket:
    start: int
    end: int
    audio: np.ndarray
    submitted: float
    future: object

    def resolve(self, actual):
        if not self.future.done() or not np.array_equal(self.audio,actual):
            return None
        try:
            completed,job=self.future.result()
            if not job or not job.get("text"):
                return None
            return dict(job,preview_elapsed_ms=round((completed-self.submitted)*1000,3),
                        preview_ready_ms=round((time.perf_counter()-completed)*1000,3))
        except Exception:
            return None


class Preview:
    def __init__(self,decoder,delay=.40):
        self.delay=delay
        self.decoder=decoder
        self.pool=ThreadPoolExecutor(1,thread_name_prefix="EndpointPreview")
        self.ticket=None
        self.last=None
        self.count=0
        self.discarded=0

    def _infer(self,audio):
        job=self.decoder.transcribe(audio)
        return time.perf_counter(),job

    def update(self,ep):
        body=ep.samples-ep.tail
        t=self.ticket
        if t and (t.start!=ep.start or t.end!=body):
            t.future.cancel()
            self.discarded+=1
            self.ticket=None
        if (self.ticket is not None or not ep.frames or ep.tail<ep.rate*self.delay
                or body<.30*ep.rate or body>10*ep.rate or ep.tail<ep.rate*8//100):
            return
        if self.last is not None and not self.last.done():
            return
        # The same final 80 ms is retained by MeetingEndpoint._finish().
        data=np.concatenate(ep.frames)[:body+ep.rate*8//100].copy()
        began=time.perf_counter()
        self.last=self.pool.submit(self._infer,data)
        self.ticket=Ticket(ep.start,body,data,began,self.last)
        self.count+=1

    def take(self,start,audio):
        t,self.ticket=self.ticket,None
        if t is None:
            return None
        if t.start!=start or not np.array_equal(t.audio,audio):
            self.discarded+=1
            t.future.cancel()
            return None
        return t

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.ticket=None
