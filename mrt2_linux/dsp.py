"""Small DSP helpers ported from core/realtime_runner.h.

`OnePoleEnvelope` mirrors the C++ `ExponentialEnvelope`: an attack/release
one-pole smoother used for click-free volume/mute and the reset fade-in. Here it
is ticked once per audio block (so "time" is measured in blocks, not samples).
"""
import math


class OnePoleEnvelope:
    def __init__(self, value: float = 0.0):
        self.value = value
        self._a_attack = 1.0
        self._a_release = 1.0

    def set_attack_blocks(self, blocks: float):
        # alpha reaching ~-40 dB of the gap after `blocks` ticks
        self._a_attack = 1.0 - math.exp(-4.60517 / max(1.0, blocks))

    def set_release_blocks(self, blocks: float):
        self._a_release = 1.0 - math.exp(-4.60517 / max(1.0, blocks))

    def tick(self, target: float) -> float:
        a = self._a_attack if target > self.value else self._a_release
        self.value += (target - self.value) * a
        return self.value


def db_to_gain(db: float) -> float:
    return 0.0 if db <= -60.0 else 10.0 ** (db / 20.0)
