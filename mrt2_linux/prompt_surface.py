"""PromptSurface — the 2D prompt-blending model behind Collider.

Several text prompts are placed as points on a unit square; a movable query
point blends them by inverse-distance weighting (IDW). Dragging the query toward
one prompt morphs the output toward that style; sitting between several mixes
them. Blending happens on the 768-d MusicCoCa embedding (cheap), and the result
is re-tokenized to RVQ style tokens off the inference thread (Phase 0 A1: 0.4 ms).

Mirrors the `PromptSurface` controls in core/realtime_runner.h (per-slot blend
weights by inverse-distance of an (x, y) query), reimplemented for the JAX path.
"""
import numpy as np


class PromptSlot:
    def __init__(self, text: str, x: float, y: float):
        self.text = text
        self.x = x
        self.y = y
        self.embedding: np.ndarray | None = None   # filled lazily by the control worker


class PromptSurface:
    def __init__(self, power: float = 2.0):
        self.slots: list[PromptSlot] = []
        self.qx = 0.5
        self.qy = 0.5
        self.power = power      # IDW falloff exponent

    def add(self, text: str, x: float, y: float) -> int:
        self.slots.append(PromptSlot(text, x, y))
        return len(self.slots) - 1

    def set_query(self, x: float, y: float):
        self.qx, self.qy = float(x), float(y)

    def weights(self) -> np.ndarray:
        """Inverse-distance weights over the slots, summing to 1."""
        n = len(self.slots)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        d2 = np.array([(s.x - self.qx) ** 2 + (s.y - self.qy) ** 2
                       for s in self.slots], dtype=np.float64)
        w = 1.0 / np.power(d2 + 1e-9, self.power / 2.0)
        return (w / w.sum()).astype(np.float32)

    def blended_embedding(self) -> np.ndarray | None:
        """Weighted-mean embedding, or None if any slot is not yet embedded."""
        if not self.slots or any(s.embedding is None for s in self.slots):
            return None
        w = self.weights()
        acc = np.zeros_like(self.slots[0].embedding, dtype=np.float32)
        for wi, s in zip(w, self.slots):
            acc += wi * s.embedding
        return acc
