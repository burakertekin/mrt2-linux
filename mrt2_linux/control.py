"""Control plane: a thread-shared state bag + the `ControlSource` interface.

`ControlState` holds the values the inference and audio threads read every frame.
Writes come from controllers (CLI now; a WebSocket bridge in Phase 3). Plain
attribute reads/writes are atomic enough under the GIL for scalars and object
references; nothing here is in a tight numeric loop.

`ControlSource` is the swappable input interface (D7): the runner implements it
in-process now; a future plugin/WS host implements the same surface remotely.
"""
from abc import ABC, abstractmethod


class ControlState:
    def __init__(self):
        self.style_tokens = None     # list[int] | None  (None => masked/silent)
        self.volume_db = 0.0
        self.mute = False
        self.bypass = False
        self.temperature = 1.3
        self.top_k = 40
        self.cfg_musiccoca = 1.6     # style / prompt strength (0–5)
        self.cfg_notes = 2.4         # note strength (0–5)
        self.cfg_drums = 4.0
        self.drumless = False        # True => force no drums (drums token 0, not masked)
        self.reset_request = False   # consumed by inference thread
        self.drain_request = False   # consumed by audio thread (flush stale audio)
        # MIDI (Phase 2): 128-pitch held state + gate
        self.note_held = bytearray(128)   # 1 = held, 0 = off
        self.note_onset = bytearray(128)  # 1 = attack pending (emit onset state 2 once)
        self.active_notes = 0
        self.midi_gate_enabled = False    # attenuate output while no note is held
        # UI-driven blend (Phase 3): list[(text, weight)] from the React PromptSurface;
        # takes priority over the geometric `surface` when present.
        self.weighted_prompts = None
        self.playing = False


class ControlSource(ABC):
    @abstractmethod
    def set_prompt(self, text: str): ...
    @abstractmethod
    def set_volume_db(self, db: float): ...
    @abstractmethod
    def set_mute(self, on: bool): ...
    @abstractmethod
    def set_temperature(self, t: float): ...
    @abstractmethod
    def set_top_k(self, k: int): ...
    @abstractmethod
    def trigger_reset(self): ...
    # PromptSurface (Phase 2)
    @abstractmethod
    def add_prompt(self, text: str, x: float, y: float) -> int: ...
    @abstractmethod
    def set_query(self, x: float, y: float): ...
    # MIDI (Phase 2)
    @abstractmethod
    def note_on(self, pitch: int): ...
    @abstractmethod
    def note_off(self, pitch: int): ...
    @abstractmethod
    def set_midi_gate(self, on: bool): ...
