"""JaxRealtimeRunner — the real-time host.

Ports the engine-agnostic core of core/realtime_runner.h to Python around the
JAX engine:

  - an inference thread that generates one 40 ms frame at a time and paces itself
    to real time by blocking when the ring buffer is full;
  - a preallocated SPSC stereo ring decoupling generation from the audio thread;
  - block-rate one-pole gain (volume/mute) + a reset fade-in applied on the audio
    thread, click-free;
  - a prime-then-open sequence: fill ~0.5 s of buffer before starting the audio
    stream so the t=0 warmup never underruns (Phase 0 finding);
  - `gc.disable()` + `gc.freeze()` during streaming to keep GC out of the audio
    jitter path.

Implements `ControlSource` directly for in-process control (CLI). A Phase 3
WebSocket bridge will forward UI events to these same setters.
"""
import gc
import threading
import time

import numpy as np

from .audio import AudioSink, SounddeviceSink
from .config import CHANNELS, FPS, FRAME_SAMPLES
from .control import ControlSource, ControlState
from .dsp import OnePoleEnvelope, db_to_gain
from .engine import JaxEngine
from .prompt_surface import PromptSurface

# How long a struck piano key stays highlighted after its hit (seconds). Long
# enough to span several 60 Hz meter frames so React can't batch the flash away.
_HIGHLIGHT_LINGER_S = 0.13


class JaxRealtimeRunner(ControlSource):
    def __init__(self, model: str = "mrt2_small", sink: AudioSink | None = None,
                 ring_seconds: float = 2.0, latency_seconds: float = 0.12):
        self.engine = JaxEngine(model)
        self.control = ControlState()
        self.ring = StereoRing(ring_seconds)
        self.sink = sink if sink is not None else SounddeviceSink()
        # Playback latency = how full we keep the ring. The inference thread runs
        # ~4× ahead, so left unchecked it would fill the whole 2 s ring -> ~2 s of
        # control-to-audio lag (unplayable for notes). We instead hold the ring at
        # ~`latency_seconds` of audio: low enough to play in time, with frames of
        # slack over the ~11 ms p99 step to stay underrun-free. Live-tunable
        # (Jam's buffer-size control) via `set_latency_frames`.
        self._target = self._frames_to_samples(round(latency_seconds * FPS))

        self._gain = OnePoleEnvelope(0.0)
        self._gain.set_attack_blocks(2.0)
        self._gain.set_release_blocks(2.0)
        self._reset = OnePoleEnvelope(1.0)
        self._reset.set_attack_blocks(2.0)
        self._midi = OnePoleEnvelope(1.0)          # MIDI-gate envelope
        self._midi.set_attack_blocks(1.0)
        self._midi.set_release_blocks(3.0)

        # PromptSurface (Phase 2): blended live off the inference thread.
        self.surface = PromptSurface()
        self._surface_dirty = False
        self._worker = None
        self._emb_cache: dict[str, object] = {}   # text -> 768-d embedding (Phase 3)

        self._state = None
        self._thread = None
        self._running = False
        self.underruns = 0
        self.frames_done = 0
        self.last_level = 0.0      # RMS of the most recent frame (for UI meter)
        self.last_step_ms = 0.0    # wall time of the last inference step (UI timing)
        self.encoder_busy = False  # True while a new prompt is being embedded (UI spinner)
        self._lit_until = [0.0] * 128   # per-pitch highlight expiry (UI flash linger)

    # ── inference thread (producer) ────────────────────────────────────
    def _loop(self):
        self._state = self.engine.init_state()
        while self._running:
            if self.control.reset_request:
                self._state = self.engine.init_state()
                self.control.reset_request = False
                self.control.drain_request = True   # audio thread flushes stale audio
            t0 = time.time()
            drums = [0] * self.engine.num_drums if self.control.drumless else None
            audio, self._state = self.engine.step(
                self.control.style_tokens, self._state, notes=self._build_notes(),
                drums=drums,
                temperature=self.control.temperature, top_k=self.control.top_k,
                cfg_musiccoca=self.control.cfg_musiccoca, cfg_notes=self.control.cfg_notes,
                cfg_drums=self.control.cfg_drums)
            self.last_step_ms = (time.time() - t0) * 1000.0
            self.last_level = float(np.sqrt((audio * audio).mean()))
            # pace to real time AND cap latency: hold the ring at ~`_target`
            # samples (not physically full), so control changes reach the speaker
            # in ~`_target/FPS` seconds rather than a full 2 s ring.
            while self._running and self.ring.buf.available() >= self._target:
                time.sleep(0.001)
            self.ring.buf.write(audio)
            self.frames_done += 1

    def _build_notes(self):
        """128-pitch conditioning (one slot per pitch; states per system.py):
        2 = onset (first frame of a key press) -> a real attack the model plays in
        time; 1 = held continuation; 0 = explicitly off; -1 = masked. A pressed key
        emits 2 once, then 1 while held. Unheld pitches are masked (-1) in Jam so the
        model keeps the backing under your notes, or off (0) in Solo for strict
        melodic playing. None when nothing is held -> model is unconstrained."""
        if self.control.active_notes <= 0:
            return None
        held = self.control.note_held
        onset = self.control.note_onset
        off = 0 if self.control.midi_gate_enabled else -1   # Solo strict / Jam backing
        notes = []
        for p in range(self.engine.num_notes):
            if onset[p]:
                notes.append(2)
                onset[p] = 0
            elif held[p]:
                notes.append(1)
            else:
                notes.append(off)
        return notes

    # ── control worker (off the inference + audio threads) ─────────────
    def _control_worker(self):
        """Resolve the active blend to style tokens off the inference/audio threads.
        UI-driven weighted prompts (Phase 3) take priority over the geometric
        surface (Phase 2). Throttled ~10 Hz; embeddings cached (88 ms once each),
        re-tokenize is 0.4 ms."""
        import numpy as np
        while self._running:
            if self._surface_dirty:
                wp = self.control.weighted_prompts
                emb = None
                if wp:
                    acc, wsum = None, 0.0
                    for text, w in wp:
                        if text not in self._emb_cache:
                            self._emb_cache[text] = self.engine.embed(text)
                        e = self._emb_cache[text]
                        acc = e * w if acc is None else acc + e * w
                        wsum += w
                    if acc is not None and wsum > 0:
                        emb = (acc / wsum).astype(np.float32)
                elif self.surface.slots:
                    for slot in self.surface.slots:
                        if slot.embedding is None:
                            slot.embedding = self.engine.embed(slot.text)
                    emb = self.surface.blended_embedding()
                if emb is not None:
                    self.control.style_tokens = self.engine.style_tokens(emb)
                self._surface_dirty = False
                self.encoder_busy = False   # embedding done -> UI clears its spinner
            time.sleep(0.1)

    # ── audio thread (consumer) ────────────────────────────────────────
    def _render(self, outdata: np.ndarray, frames: int):
        if self.control.drain_request:
            self.ring.buf.drain()
            self.control.drain_request = False
            self._reset.value = 0.0            # fade the post-reset audio in
        if not self.ring.buf.read_into(outdata, frames):
            self.underruns += 1
        target = 0.0 if (self.control.mute or self.control.bypass) \
            else db_to_gain(self.control.volume_db)
        midi_target = 1.0
        if self.control.midi_gate_enabled:
            midi_target = 1.0 if self.control.active_notes > 0 else 0.0
        # block-rate one-poles, no allocation on the audio thread
        gain = self._gain.tick(target) * self._reset.tick(1.0) * self._midi.tick(midi_target)
        if gain != 1.0:
            outdata *= gain

    # ── lifecycle ──────────────────────────────────────────────────────
    @staticmethod
    def _frames_to_samples(frames: int) -> int:
        return max(1, int(frames)) * FRAME_SAMPLES

    def set_latency_frames(self, frames: int):
        """Set playback latency to `frames` × 40 ms (Jam's buffer-size control).
        Higher = more dropout-proof; lower = snappier note response."""
        self._target = self._frames_to_samples(frames)

    def start(self):
        gc.collect(); gc.freeze(); gc.disable()
        self._running = True
        self._worker = threading.Thread(target=self._control_worker, daemon=True)
        self._worker.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        # loading gate: prime the ring to the operating latency before opening the
        # audio stream, so the first block never underruns at t=0.
        while self._running and self.ring.buf.available() < self._target:
            time.sleep(0.005)
        self.sink.start(self._render)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._worker:
            self._worker.join(timeout=2.0)
        self.sink.stop()
        gc.enable()

    def swap_sink(self, new_sink: AudioSink):
        """Re-point audio output at a new sink live, without stopping generation
        (the I/O picker). Stops the current sink and starts `new_sink` against the
        same `_render`; the inference thread + ring keep running, so at most one
        block glitches at the switch. If the new sink fails to start (e.g. `jack`
        with no `pw-jack`), the previous sink is restarted so audio continues, and
        the error re-raised for the caller to surface. Call from any non-audio
        thread (the GUI/bridge thread)."""
        if not self._running:
            self.sink = new_sink            # not started yet -> start() will open it
            return
        old = self.sink
        try:
            old.stop()
        except Exception:
            pass
        try:
            new_sink.start(self._render)
        except BaseException:               # incl. SystemExit from JackSink
            try:
                old.start(self._render)     # restore the previous output
            except Exception:
                pass
            self.sink = old
            raise
        self.sink = new_sink

    # ── ControlSource (any thread) ─────────────────────────────────────
    def set_prompt(self, text: str):
        emb = self.engine.embed(text)                     # ~88 ms, off the audio path
        self.control.style_tokens = self.engine.style_tokens(emb)

    def set_volume_db(self, db: float):
        self.control.volume_db = db

    def set_mute(self, on: bool):
        self.control.mute = bool(on)

    def set_temperature(self, t: float):
        self.control.temperature = float(t)

    def set_top_k(self, k: int):
        self.control.top_k = int(k)

    def set_cfg_musiccoca(self, v: float):
        self.control.cfg_musiccoca = float(v)

    def set_cfg_notes(self, v: float):
        self.control.cfg_notes = float(v)

    def set_cfg_drums(self, v: float):
        self.control.cfg_drums = float(v)

    def set_drumless(self, on: bool):
        self.control.drumless = bool(on)

    def trigger_reset(self):
        self.control.reset_request = True

    # ── PromptSurface (Phase 2) ────────────────────────────────────────
    def add_prompt(self, text: str, x: float = 0.5, y: float = 0.5) -> int:
        idx = self.surface.add(text, x, y)
        self._surface_dirty = True
        return idx

    def set_query(self, x: float, y: float):
        self.surface.set_query(x, y)
        self._surface_dirty = True

    def set_weighted_prompts(self, items):
        """UI-driven blend: items = [{'text': str, 'weight': float}, ...].
        The React PromptSurface computes the IDW weights; we just blend + tokenize."""
        self.control.weighted_prompts = [
            (d["text"], float(d.get("weight", 0.0))) for d in items if d.get("text")]
        self.encoder_busy = True      # latched here, cleared by the control worker
        self._surface_dirty = True

    # ── MIDI (Phase 2) ─────────────────────────────────────────────────
    def note_on(self, pitch: int):
        if 0 <= pitch < 128 and not self.control.note_held[pitch]:
            self.control.note_held[pitch] = 1
            self.control.note_onset[pitch] = 1   # attack -> onset (2) on next frame
            self.control.active_notes += 1
            self._lit_until[pitch] = time.time() + _HIGHLIGHT_LINGER_S

    def note_off(self, pitch: int):
        if 0 <= pitch < 128 and self.control.note_held[pitch]:
            self.control.note_held[pitch] = 0
            self.control.active_notes -= 1
            # linger past the release so even a fast tap stays visible for a beat
            self._lit_until[pitch] = time.time() + _HIGHLIGHT_LINGER_S

    def set_midi_gate(self, on: bool):
        self.control.midi_gate_enabled = bool(on)

    def held_notes(self) -> list[int]:
        """Currently held MIDI pitches."""
        held = self.control.note_held
        return [p for p in range(128) if held[p]]

    def ui_active_notes(self) -> list[int]:
        """Pitches to light on the piano: currently held, plus any struck within the
        last `_HIGHLIGHT_LINGER_S` (even if already released). The linger keeps each
        hit on screen across several 60 Hz meter frames so a fast tap can't be
        batched away by React, and gives a natural key-flash. Works for every input
        path (computer keys, mouse, hardware MIDI) since it reads shared note state."""
        now = time.time()
        held = self.control.note_held
        lit = self._lit_until
        return [p for p in range(128) if held[p] or lit[p] > now]


class StereoRing:
    """Sizes and holds the SPSC ring (kept separate so the audio path touches
    only `.buf`)."""
    def __init__(self, seconds: float):
        from .ring_buffer import StereoRingBuffer
        self.buf = StereoRingBuffer(int(seconds * FPS) + 1, FRAME_SAMPLES)
