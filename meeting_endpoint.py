"""Connection-local RMS endpointing. All positions refer to original input samples."""
from collections import deque
import numpy as np


class MeetingEndpoint:
    def __init__(self, rate, silence_s, *, deep_quiet_s=.24, protect_tail=False):
        self.rate = rate
        self.frame_size = rate // 100
        self.hangover = max(self.frame_size, round(rate * silence_s))
        # Only sustained deep quiet can shorten the normal, noise-tolerant pause.
        self.quiet_limit = max(self.frame_size, min(self.hangover, round(rate * deep_quiet_s)))
        self.quiet_samples = 0
        self.preroll = deque(maxlen=12)
        self.levels = deque(maxlen=100)
        self.floor_tick = 0
        self.floor = 0.00025
        self.onset_floor = self.floor
        self.protect_tail = protect_tail
        self.pending = np.empty(0, dtype=np.float32)
        self.frames = []
        self.position = self.tail = self.start = self.samples = 0

    def _finish(self):
        samples = self.samples - self.tail
        audio = np.concatenate(self.frames)
        self.frames.clear()
        end = min(len(audio), samples + self.rate * 8 // 100)
        if self.protect_tail and self.tail>=self.rate*.20:
            # A chorus can raise the rolling noise estimate above the last
            # speaker. Inspect the buffer we already have, without changing
            # the silence timer. Require a modulated, syllable-length tail
            # above the pre-speech floor and a quiet boundary after it.
            n = self.frame_size
            buf = audio[end:]
            rms = np.sqrt(np.mean(buf[:len(buf)//n*n].reshape(-1,n)**2,axis=1))
            voiced = np.flatnonzero(rms>max(.0004, self.onset_floor*1.6))
            if (len(voiced)>=8 and voiced[0]<6 and len(rms)-voiced[-1]>4 and
                    np.std(rms[voiced])>.15*np.mean(rms[voiced])):
                end = min(len(audio),end+(voiced[-1]+9)*n)
        self.samples = self.tail = self.quiet_samples = 0
        if samples < self.rate // 10:
            return None
        return self.start, audio[:end]

    def _frame(self, frame):
        pos = self.position
        self.position += len(frame)
        level = float(np.sqrt(np.mean(frame * frame)))
        self.levels.append(level)
        self.floor_tick += 1
        if self.floor_tick >= 10 and len(self.levels) >= 10:
            estimate = max(.0002, float(np.percentile(self.levels, 15)))
            self.floor = min(estimate, .8 * self.floor + .2 * estimate)
            self.floor_tick = 0
        if not self.frames:
            self.preroll.append((pos, frame))
            if level < max(.00065, self.floor * 3):
                return None
            self.onset_floor = self.floor
            self.start = self.preroll[0][0]
            self.frames.extend(v for _, v in self.preroll)
            self.samples = sum(map(len, self.frames))
            self.preroll.clear()
        else:
            self.frames.append(frame)
            self.samples += len(frame)
        self.tail = self.tail + len(frame) if level < max(.0004, self.floor * 1.6) else 0
        quiet = min(.00005, self.floor * .2)
        self.quiet_samples = self.quiet_samples + len(frame) if level < quiet else 0
        if (self.tail >= self.hangover or self.quiet_samples >= self.quiet_limit
                or self.samples >= 30 * self.rate):
            return self._finish()
        return None

    def feed(self, chunk):
        chunk = np.concatenate((self.pending, chunk)) if self.pending.size else chunk
        stop = len(chunk) // self.frame_size * self.frame_size
        self.pending = chunk[stop:].copy()
        for pos in range(0, stop, self.frame_size):
            segment = self._frame(chunk[pos:pos+self.frame_size])
            if segment is not None:
                yield segment

    def flush(self):
        if self.pending.size:
            segment = self._frame(self.pending)
            self.pending = np.empty(0, dtype=np.float32)
            if segment is not None:
                yield segment
        if self.frames:
            segment = self._finish()
            if segment is not None:
                yield segment

def contains_speech(audio):
    """Reject stationary noise in the perception worker, without changing input PCM."""
    from faster_whisper.vad import get_speech_timestamps
    scale = min(32., .9 / max(.001, float(np.max(np.abs(audio)))))
    return bool(get_speech_timestamps(audio * scale, threshold=.35,
                                      min_speech_duration_ms=96, min_silence_duration_ms=150))
