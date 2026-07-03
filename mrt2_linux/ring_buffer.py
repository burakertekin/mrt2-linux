"""Single-producer / single-consumer stereo ring buffer.

Under CPython's GIL a single aligned int read/write is atomic, so an SPSC ring
needs no lock: the inference thread owns the write index, the audio callback owns
the read index. The buffer is preallocated and neither path allocates, keeping
the audio callback free of GC-triggering work (Phase 0 confirmed 0 steady-state
underruns with this design).

One slot is kept empty to disambiguate full from empty.
"""
import numpy as np

from .config import CHANNELS


class StereoRingBuffer:
    def __init__(self, capacity_frames: int, frame_samples: int):
        self._cap = capacity_frames * frame_samples
        self._buf = np.zeros((self._cap, CHANNELS), dtype=np.float32)
        self._w = 0   # producer-owned (inference thread)
        self._r = 0   # consumer-owned (audio thread)

    @property
    def capacity(self) -> int:
        return self._cap

    def available(self) -> int:
        """Samples currently readable."""
        return (self._w - self._r) % self._cap

    def free(self) -> int:
        """Samples currently writable (one slot reserved)."""
        return self._cap - self.available() - 1

    def write(self, frame: np.ndarray) -> bool:
        """Producer: append ``frame`` of shape [N, 2]. False if it doesn't fit."""
        n = frame.shape[0]
        if self.free() < n:
            return False
        w = self._w
        end = w + n
        if end <= self._cap:
            self._buf[w:end] = frame
        else:
            k = self._cap - w
            self._buf[w:] = frame[:k]
            self._buf[:n - k] = frame[k:]
        self._w = end % self._cap
        return True

    def read_into(self, out: np.ndarray, n: int) -> bool:
        """Consumer: copy ``n`` stereo samples into ``out[:n]``.

        Returns False on underrun, zero-filling the missing tail so the audio
        callback always emits a full block.
        """
        m = min(n, self.available())
        r = self._r
        end = r + m
        if end <= self._cap:
            out[:m] = self._buf[r:end]
        else:
            k = self._cap - r
            out[:k] = self._buf[r:]
            out[k:m] = self._buf[:m - k]
        if m < n:
            out[m:n] = 0.0
        self._r = end % self._cap
        return m == n

    def drain(self):
        """Consumer-side: discard all buffered audio (catch up to the producer)."""
        self._r = self._w
