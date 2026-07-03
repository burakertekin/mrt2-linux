"""Audio output sinks. `AudioSink` is the swappable output interface (D7).

The sink calls a `render(outdata, frames)` callback supplied by the runner; the
runner fills `outdata` from the ring buffer and applies gain. Two implementations:

- `SounddeviceSink` — real low-latency output via PortAudio; the callback runs on
  PortAudio's realtime thread and does only a buffer copy + scalar gain.
- `NullSink` — a 25 Hz software clock that pulls frames into a scratch buffer, for
  headless validation / CI where no audio device is desired.

A future C++/LV2 plugin host would implement this same interface over a
shared-memory ring instead of PortAudio.
"""
import threading
import time
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from .config import CHANNELS, FPS, FRAME_SAMPLES, SAMPLE_RATE

RenderFn = Callable[[np.ndarray, int], None]


class AudioSink(ABC):
    @abstractmethod
    def start(self, render: RenderFn): ...
    @abstractmethod
    def stop(self): ...


class SounddeviceSink(AudioSink):
    def __init__(self, device=None):
        self._device = device
        self._stream = None
        self.underflows = 0

    def start(self, render: RenderFn):
        import sounddevice as sd

        def cb(outdata, frames, time_info, status):
            if status.output_underflow:
                self.underflows += 1
            render(outdata, frames)

        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32",
            blocksize=FRAME_SAMPLES, device=self._device, latency="low", callback=cb)
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class JackSink(AudioSink):
    """Expose the instrument as named **JACK** output ports (D2) — so a DAW,
    TouchDesigner/Canvas, or **VCV Rack** can take MRT2 as a live audio source and
    process/record it. Registers a `MRT2:out_L/out_R` client; JACK's process callback
    pulls one block from the runner ring via the same `render` contract as the other
    sinks (a block copy + scalar gain, no allocation on the RT thread).

    `monitor=True` also auto-connects the ports to the first physical playback pair so
    you hear it *and* can route it (JACK fans one output out to many inputs — patch
    `MRT2:out_*` into VCV's `Audio` module alongside the speakers).

    `connect=[names…]` auto-wires `out_L/out_R` into the audio inputs of any client
    matching a name (e.g. `["VCV"]`) — so `mrt2 --jack --connect VCV` patches itself
    into VCV every launch, no patchbay needed. A port-registration callback re-applies
    it when matching ports appear later, so launch order (MRT2 first or VCV first)
    doesn't matter.

    MUST run under `pw-jack` so libjack resolves to PipeWire's shim (else it tries to
    spawn the absent legacy jackd). Requires a 48 kHz JACK graph (= MRT2's rate); a
    mismatch would mis-pitch + mis-rate the ring, so it's a hard error.
    """
    def __init__(self, client_name: str = "MRT2", monitor: bool = True, connect=None):
        self._name = client_name
        self._monitor = monitor
        self._connect = [c for c in (connect or []) if c]   # client-name substrings to wire into
        self._client = None
        self._outs = None
        self._scratch = None
        self._target_client = self._connect[0] if self._connect else None  # exact panel target
        self.underflows = 0   # JACK xruns (named like SounddeviceSink for the CLI print)

    def start(self, render: RenderFn):
        import jack

        try:
            self._client = jack.Client(self._name, no_start_server=True)
        except jack.JackOpenError as e:
            raise SystemExit(
                f"JackSink: could not connect to the JACK/PipeWire server ({e}).\n"
                "Launch under PipeWire's JACK shim, e.g.:  pw-jack python -m mrt2_linux …\n"
                "(plain libjack tries to spawn legacy jackd, which isn't installed)") from e

        if self._client.samplerate != SAMPLE_RATE:
            self._client.close()
            raise SystemExit(
                f"JackSink: JACK graph is {self._client.samplerate} Hz but MRT2 is "
                f"{SAMPLE_RATE} Hz. Set the PipeWire/JACK rate to {SAMPLE_RATE} "
                "(e.g. `pw-metadata -n settings 0 clock.force-rate 48000`).")

        self._outs = [self._client.outports.register("out_L"),
                      self._client.outports.register("out_R")]
        self._scratch = np.zeros((self._client.blocksize, CHANNELS), dtype=np.float32)

        @self._client.set_blocksize_callback
        def _resize(blocksize):
            # Non-RT thread: re-allocate the scratch when PipeWire changes the period.
            self._scratch = np.zeros((blocksize, CHANNELS), dtype=np.float32)

        @self._client.set_xrun_callback
        def _xrun(delay):
            self.underflows += 1

        @self._client.set_process_callback
        def _process(frames):
            scratch = self._scratch
            scratch[:] = 0.0
            render(scratch, frames)              # ring read + gain (same contract as PortAudio)
            self._outs[0].get_array()[:] = scratch[:, 0]
            self._outs[1].get_array()[:] = scratch[:, 1]

        if self._connect:
            # Re-apply the auto-wire whenever new ports appear (handles VCV starting
            # after MRT2). Runs on JACK's non-RT notification thread — connect() is safe
            # there; keep it idempotent + best-effort.
            @self._client.set_port_registration_callback
            def _on_port(port, register):
                if register:
                    self._wire_targets()

        self._client.activate()
        if self._monitor:
            self._connect_playback()
        if self._connect:
            self._wire_targets()

    def _wire_targets(self):
        """Connect out_L/out_R into the audio-input pair of each requested client.
        Idempotent: already-connected / unmatched are skipped."""
        for pattern in self._connect:
            for out, dst in zip(self._outs, self._match_inputs(pattern)):
                try:
                    self._client.connect(out, dst)
                    print(f"  JACK: {out.name} -> {dst.name}", flush=True)
                except Exception:
                    pass   # already connected, or transient — fine

    def _match_inputs(self, pattern: str):
        """The (≤2) audio-input ports of the target client: prefer an EXACT client-name
        match so 'VCV Rack' never grabs a transient 'VCV Rack-153'; fall back to a
        substring match only when nothing matches exactly."""
        ports = [p for p in self._client.get_ports(is_input=True, is_audio=True)
                 if not p.name.startswith(self._name + ":")]
        exact = [p for p in ports if p.name.split(":")[0] == pattern]
        if exact:
            return exact[:2]
        pat = pattern.lower()
        return [p for p in ports if pat in p.name.lower()][:2]

    def list_input_clients(self):
        """Distinct client names exposing audio-input ports — the live routing targets
        for the I/O panel's 'Route to' dropdown. Excludes ourselves and raw hardware
        playback (that's the monitor/speakers path)."""
        if self._client is None:
            return []
        names = []
        for p in self._client.get_ports(is_input=True, is_audio=True):
            c = p.name.split(":")[0]
            if c == self._name or p.is_physical:
                continue
            if c not in names:
                names.append(c)
        return sorted(names)

    def connect_to(self, target: str):
        """Route out_L/out_R to a SINGLE destination (exclusive), so the output is never
        heard doubled: `''` -> not routed (silent); `'__monitor__'` -> the speakers;
        anything else -> the exact JACK/PipeWire client (VCV Rack, …). Persists a client
        target so one that (re)appears later is auto-wired by the port-registration
        callback — no patchbay, no relaunch."""
        if self._client is None:
            return
        for out in self._outs:                      # exclusive: drop every current dest
            for dst in self._client.get_all_connections(out):
                try:
                    self._client.disconnect(out, dst)
                except Exception:
                    pass
        self._connect = []
        self._target_client = target or None
        if target == "__monitor__":
            self._connect_playback()                # explicit direct-monitor on speakers
        elif target:
            self._connect = [target]
            self._wire_targets()
        # '' / None -> stay silent (audio flows only once you route it)

    def _connect_playback(self):
        play = self._client.get_ports(is_physical=True, is_input=True, is_audio=True)
        if len(play) >= 2:
            try:
                self._client.connect(self._outs[0], play[0])
                self._client.connect(self._outs[1], play[1])
                dev = play[0].name.rsplit(":", 1)[0]
                print(f"  JACK: MRT2:out_L/out_R live; monitoring via {dev}. "
                      "Patch MRT2:out_* into VCV/DAW; --no-monitor to skip speakers.",
                      flush=True)
            except Exception as e:
                print(f"  JACK: ports live (auto-connect to playback failed: {e}). "
                      "Patch MRT2:out_* manually (qpwgraph).", flush=True)
        else:
            print("  JACK: MRT2:out_L/out_R live (no physical playback found to monitor); "
                  "patch MRT2:out_* manually.", flush=True)

    def stop(self):
        if self._client is not None:
            try:
                self._client.deactivate()
                self._client.close()
            except Exception:
                pass
            self._client = None


# ── output-device discovery + sink factory (I/O picker) ────────────────────
# Curated virtual outputs offered first, regardless of PortAudio enumeration: the
# system default, and the PulseAudio / PipeWire servers (both follow the desktop's
# default sink + per-app volume). PortAudio hardware devices are appended, then the
# JACK routing option (named MRT2 ports) last.
_VIRTUAL_OUTPUTS = [
    {"id": "default",  "label": "System default",            "backend": "sounddevice"},
    {"id": "pulse",    "label": "PulseAudio (system mixer)", "backend": "sounddevice"},
    {"id": "pipewire", "label": "PipeWire",                  "backend": "sounddevice"},
]


def list_output_devices():
    """`[{id, label, backend}]` for the I/O picker (UI + `--audio-out`).

    The three virtual outputs, then every PortAudio output device by name, then
    `jack` (our named `MRT2:out_L/R` ports for routing into VCV / a DAW). `id` is the
    stable key `make_sink` consumes; hardware ids are the PortAudio device name."""
    outs = list(_VIRTUAL_OUTPUTS)
    try:
        import sounddevice as sd
        seen = set()
        for d in sd.query_devices():
            if d.get("max_output_channels", 0) <= 0:
                continue
            name = d["name"]
            if name.strip().lower() in ("default", "pulse", "pipewire", "sysdefault"):
                continue                      # already covered by the virtual entries
            if name in seen:
                continue
            seen.add(name)
            outs.append({"id": name, "label": name, "backend": "sounddevice"})
    except Exception:
        pass                                  # no PortAudio -> virtuals + jack still offered
    outs.append({"id": "jack", "label": "JACK ports (MRT2:out_L/R)", "backend": "jack"})
    return outs


def make_sink(device_id, monitor: bool = True, connect=None) -> AudioSink:
    """Build the `AudioSink` for a `list_output_devices` id.

    `jack` -> named JACK ports (needs `pw-jack`; see `JackSink`). `default`/None ->
    the system default output. Any other id is a PortAudio device name (or a numeric
    index as a string) routed through `SounddeviceSink`."""
    if device_id in (None, "", "default"):
        return SounddeviceSink(device=None)
    if device_id == "jack":
        return JackSink(monitor=monitor, connect=connect)
    dev = int(device_id) if isinstance(device_id, str) and device_id.isdigit() else device_id
    return SounddeviceSink(device=dev)


class NullSink(AudioSink):
    """Headless sink: pulls audio at real-time rate into a scratch buffer."""
    def __init__(self):
        self._run = False
        self._thread = None
        self._scratch = np.zeros((FRAME_SAMPLES, CHANNELS), dtype=np.float32)

    def start(self, render: RenderFn):
        self._run = True

        def loop():
            next_t = time.time()
            while self._run:
                render(self._scratch, FRAME_SAMPLES)
                next_t += 1 / FPS
                dt = next_t - time.time()
                if dt > 0:
                    time.sleep(dt)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._run = False
        if self._thread:
            self._thread.join(timeout=1.0)
