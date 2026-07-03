"""Thin wrapper over `MagentaRT2Jax` exposing exactly what the runner needs:
embedding, tokenization, fresh state, and a single decoded audio frame per step.

This is the only module that reaches into the (underscore-prefixed) JAX internals
`_jit_init_state` / `_jit_streaming_step` / `_build_conditioning`. Driving them
directly (instead of `generate()`'s internal loop) is what lets us rebuild the
conditioning `block` every frame from live control state with no recompile —
Phase 0 A3/A4 confirmed this is stable and correct.
"""
import jax
import numpy as np
import magenta_rt  # noqa: F401  (registers the vendored sequence_layers on sys.path)
import sequence_layers.jax as sl

from .config import DEFAULT_MODEL, enable_compile_cache


class JaxEngine:
    def __init__(self, model: str = DEFAULT_MODEL):
        enable_compile_cache()
        from magenta_rt import MagentaRT2Jax
        self._mrt = MagentaRT2Jax(size=model)
        self.num_style = self._mrt._num_musiccoca_tokens
        self.num_notes = self._mrt._num_notes
        self.num_drums = self._mrt._drum_tokens

    # --- conditioning (control thread) ---
    def embed(self, text: str) -> np.ndarray:
        """Text -> 768-d style embedding (MusicCoCa text encoder, ~88 ms, CPU)."""
        return np.asarray(self._mrt.embed_style(text, use_mapper=True), dtype=np.float32)

    def style_tokens(self, embedding: np.ndarray) -> list[int]:
        """768-d embedding -> RVQ style tokens, padded/truncated to length (~0.4 ms)."""
        toks = self._mrt.tokenize_style(np.asarray(embedding, dtype=np.float32)).tolist()
        return (toks + [-1] * self.num_style)[:self.num_style]

    # --- streaming (inference thread) ---
    def init_state(self):
        return self._mrt._jit_init_state(self._mrt._params, {})

    @staticmethod
    def _cfg_tokens(cfg_musiccoca, cfg_notes, cfg_drums):
        """Discretize CFG scales to conditioning tokens (matches generate())."""
        def disc(v, step, n):
            return int(max(0, min(n, round((v + 1.0) / step))))
        return [disc(cfg_musiccoca, 0.2, 40), disc(cfg_notes, 0.2, 40),
                disc(cfg_drums, 1.0, 8)]

    def step(self, style_tokens, state, notes=None, drums=None, temperature=None,
             top_k=None, cfg_musiccoca=None, cfg_notes=None, cfg_drums=None):
        """One 40 ms frame. Returns ([1920, 2] float32 in [-1, 1], new_state).

        ``style_tokens=None`` -> masked/silent conditioning. ``drums`` is the
        drums conditioning (``num_drums`` ints: -1 masked / 0 no-drum / 1 play);
        None -> masked (model decides). CFG scales set guidance strength per frame.
        """
        if style_tokens is None:
            style_tokens = [-1] * self.num_style
        cfgs = None
        if cfg_musiccoca is not None:
            cfgs = self._cfg_tokens(cfg_musiccoca, cfg_notes, cfg_drums)
        block, constants = self._mrt._build_conditioning(
            style_tokens, notes, drums, cfgs, temperature, top_k)
        out, state, _ = self._mrt._jit_streaming_step(
            self._mrt._params, block, constants, state)
        vals = sl.Sequence.concatenate_sequences([out]).values[0]
        audio = np.asarray(jax.device_get(vals)).astype(np.float32) / 32768.0
        return audio, state
