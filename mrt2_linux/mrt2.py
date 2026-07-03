"""mrt2 web bridge (native plan, D1 Phase 4).

Serves the reference React **mrt2** UI — the full control-panel app, a superset of
Collider (prompt blend + 2D surface) and Jam (on-screen piano + computer-keyboard
MIDI). Built unmodified on Linux (`config/vite.linux.config.ts`) and wired to the
`JaxRealtimeRunner` through the shared `make_handlers` trio, delivered over either
the WebSocket bridge (`--web`) or the in-process QWebChannel host (default), exactly
like Jam/Collider — the React source is never edited.

Its message protocol (from `mrt2/react_ui/src/App.tsx`) is the union of the other
two: `textPrompts` (weighted blend), `kbdNote` (piano/keyboard notes), `param`
(the full panel, index-based), `togglePlay`, `selectMidiSource`, plus native-only
messages — `loadAudioPrompt`/`clearAudioPrompt` (audio-prompt cloning), model
management (`downloadModel`/`deleteModel`/`selectModel`/`selectDownloadFolder`) and
`checkBanks` — which have no Linux backend yet and are acked as inert no-ops
(audio-prompt cloning + offline `mrt2_base` render are deferred follow-ups).
"""
import os
import pathlib

from . import config, webapp, webview
from .io_panel import IO_PANEL_SHIM, IoController
from .jam import BUFFER_FRAMES

DIST = config.ui_dist("mrt2/react_ui")

# The mrt2 (and Collider) icon buttons are Material-Symbols/Material-Icons font
# ligatures whose Google-Fonts `@import` QtWebEngine ignores from a file:// page (they
# render their ligature *name as text* otherwise). The bundled-woff2 `@font-face` fix
# now lives in `webapp.icon_fonts_shim()` (shared, native path only; `--web` keeps the
# upstream @import).

DEBUG_NOTES = os.environ.get("MRT2_DEBUG_NOTES") == "1"

# AU parameter addresses -> runner setters (from mrt2/react_ui/src/App.tsx
# `paramKeyForAddress`). Live on Linux = the same set as Jam + mute/bypass/midigate.
# Addresses with no live JAX path (7 unmaskwidth, 9 latencycomp, 46 onsetmode,
# 47 seedrotation, 10-15 weight_N — per-prompt weights already ride `textPrompts`)
# are absent here -> acked as no-ops.
PARAM = {0: "temperature", 1: "top_k", 3: "cfg_musiccoca", 4: "cfg_notes",
         5: "volume", 6: "mute", 8: "buffersize", 31: "reset", 32: "bypass",
         39: "drumless", 45: "midigate", 48: "cfg_drums"}


def make_handlers(runner, model_name: str, midi=None, io=None):
    """mrt2's transport-agnostic trio — see `jam.make_handlers`. Same closures feed
    the WS bridge (`build_app`) or the native QWebChannel host (`serve(native=True)`).
    `io` (optional) is the live audio-out I/O picker."""
    store = {"computerKeyboardMidi": True}

    def initial_state():
        st = {
            "modelName": model_name, "isPlaying": runner.control.playing,
            "resourcesMissing": False,
            "remoteModels": ["mrt2_small", "mrt2_base"], "localModels": [model_name],
            "computerKeyboardMidi": store["computerKeyboardMidi"],
            "midiSources": midi.list_ports() if midi else [],
            "bankStatus": [False, False, False],   # prefill banks: none on Linux yet
            "solomode": runner.control.midi_gate_enabled,
            "params": _params(runner),
        }
        if io:
            st.update(io.state())   # audio-out picker (MIDI stays in the reference UI)
        return st

    last = {}

    def meter_state():
        playing = runner.control.playing and not runner.control.mute
        lvl = round(min(1.0, runner.last_level * 4), 2) if playing else 0.0
        cur = {
            "audioLevels": {"left": lvl, "right": lvl},
            "activeNotes": runner.ui_active_notes(),
            "metrics": {"frameMs": int(round(runner.last_step_ms)) if playing else 0,
                        "droppedFrames": runner.underruns,
                        "textEncoderStatus": 1 if runner.encoder_busy else 0},
        }
        out = {}
        for k, v in cur.items():
            if v != last.get(k):
                out[k] = v
                last[k] = v
        return out

    def on_message(msg):
        if io:
            r = io.handle(msg)   # audio-out picker owns listIo/selectAudioOutput/…
            if r is not None:
                return r
        return handle(runner, msg, store, midi)

    return on_message, initial_state, meter_state


def build_app(runner, model_name: str, midi=None, io=None):
    on_message, initial_state, meter_state = make_handlers(runner, model_name, midi, io)
    return webapp.build_app(DIST, on_message, initial_state, meter_state,
                            extra_shim=webapp.KEYBOARD_SELFHEAL_SHIM + IO_PANEL_SHIM,
                            meter_hz=15.0)


def handle(runner, msg, store, midi):
    t = msg.get("type")
    if t == "textPrompts":
        # mrt2 sends [{text, weight, isAudio}]; audio prompts have no Linux backend
        # yet -> keep only the text entries (cloning is a deferred follow-up). The
        # dict shape is passed through as-is (runner.set_weighted_prompts reads them).
        prompts = [p for p in msg.get("value", [])
                   if p.get("text") and not p.get("isAudio")]
        runner.set_weighted_prompts(prompts)
    elif t == "kbdNote":
        note = int(msg.get("note", -1))
        on = bool(msg.get("on"))
        (runner.note_on if on else runner.note_off)(note)
        if DEBUG_NOTES:
            print(f"[note] {'ON ' if on else 'OFF'} {note:3d}  held={runner.control.active_notes}"
                  f"  {runner.held_notes()}", flush=True)
    elif t == "togglePlay":
        playing = not runner.control.playing
        runner.control.playing = playing
        runner.set_mute(not playing)
        return {"isPlaying": playing}
    elif t == "selectMidiSource":
        endpoint = int(msg.get("endpoint", 0))
        store["computerKeyboardMidi"] = endpoint == 0
        if midi:
            midi.open(endpoint)
        return {"computerKeyboardMidi": store["computerKeyboardMidi"],
                "midiSources": midi.list_ports() if midi else []}
    elif t == "param":
        idx = msg.get("index")
        _set_param(runner, idx, msg.get("value"))
        # Echo any applied param so the controlled UI control holds its value (the
        # custom volume/buffer sliders snap back otherwise — see webapp.PARAM_KEY).
        if idx in webapp.PARAM_KEY and idx in PARAM:
            return {"params": {webapp.PARAM_KEY[idx]: msg.get("value")}}
    elif t == "checkBanks":
        return {"bankStatus": [False, False, False]}
    # uiReady / listRemoteModels -> handshake-on-connect.
    # loadAudioPrompt / clearAudioPrompt (audio cloning), selectModel / downloadModel /
    # deleteModel / selectDownloadFolder (model management), promptSurfaceState
    # (UI persistence) -> native-only, no Linux backend yet: inert no-ops.


def _set_param(runner, index, v):
    name = PARAM.get(index)
    if name == "temperature":
        runner.set_temperature(v)
    elif name == "top_k":
        runner.set_top_k(int(v))
    elif name == "volume":
        runner.set_volume_db(v)
    elif name == "mute":
        runner.set_mute(bool(v))
    elif name == "bypass":
        runner.control.bypass = bool(v)
    elif name == "cfg_musiccoca":
        runner.set_cfg_musiccoca(v)
    elif name == "cfg_notes":
        runner.set_cfg_notes(v)
    elif name == "cfg_drums":
        runner.set_cfg_drums(v)
    elif name == "drumless":
        runner.set_drumless(bool(v))
    elif name == "midigate":
        runner.set_midi_gate(bool(v))   # solo: play only while a note is held
    elif name == "buffersize":
        runner.set_latency_frames(BUFFER_FRAMES.get(int(v), 3))
    elif name == "reset" and v:
        runner.trigger_reset()
    # unmaskwidth / latencycomp / onsetmode / seedrotation / weight_N -> no live path


def _params(runner):
    c = runner.control
    return {"temperature": c.temperature, "topk": c.top_k,
            "cfgnotes": c.cfg_notes, "cfgmusiccoca": c.cfg_musiccoca,
            "cfgdrums": c.cfg_drums, "volume": c.volume_db,
            "mute": c.mute, "bypass": c.bypass, "drumless": c.drumless,
            "midigate": c.midi_gate_enabled, "unmaskwidth": 0, "buffersize": 0,
            "latencycomp": False, "onsetmode": False, "seedrotation": 0,
            "weight_0": 0, "weight_1": 0, "weight_2": 0,
            "weight_3": 0, "weight_4": 0, "weight_5": 0}


def serve(model="mrt2_small", host="127.0.0.1", port=62422, latency_ms=120,
          native=True, jack=False, monitor=True, connect=None, audio_out="default",
          midi_in=None):
    """Run the mrt2 control-panel app. `native` (default) opens a QtWebEngine window
    via the in-process bridge; `native=False` serves the WS+browser build (CI/fallback).
    `jack=True` (D2) routes audio out as named JACK ports (run under `pw-jack`);
    `connect` auto-wires them into matching JACK clients (e.g. ['VCV']). `audio_out`
    picks the initial output device; all outputs are also switchable live from the
    in-window I/O panel."""
    from .audio import make_sink
    from .midi import MidiSource
    from .runner import JaxRealtimeRunner

    if not DIST.exists():
        raise SystemExit(f"mrt2 UI not built: {DIST}\n"
                         "Build it: ./scripts/install-ui-configs.sh && "
                         "cd examples/mrt2/react_ui && "
                         "npx vite build --config config/vite.linux.config.ts\n"
                         "(Do NOT run postbuild.js — it rewrites the ES module to a classic "
                         "<script>, leaking Popper's top-level getComputedStyle onto window "
                         "-> infinite recursion. It's a macOS-WKWebView step; QtWebEngine loads "
                         "the inline module fine, like jam/collider.)")
    print(f"Loading {model} (warm cache ~4 s)…", flush=True)
    initial_out = "jack" if (jack or connect) else audio_out
    sink = make_sink(initial_out, monitor=monitor, connect=connect) \
        if initial_out != "default" else None
    runner = JaxRealtimeRunner(model=model, sink=sink, latency_seconds=latency_ms / 1000.0)
    runner.control.playing = False     # an instrument shouldn't sound on launch
    runner.set_mute(True)
    midi = MidiSource(runner)
    if midi_in:
        midi.open_named(midi_in)
    io = IoController(runner, midi=midi, panel_midi=False,   # MIDI via the reference UI
                      monitor=monitor, connect=connect, current=initial_out)
    runner.start()
    ports = [p["name"] for p in midi.list_ports()]
    print(f"  MIDI input: computer keyboard + on-screen piano; "
          f"physical ports: {ports or 'none detected'}", flush=True)
    try:
        if native:
            on_message, initial_state, meter_state = make_handlers(runner, model, midi, io)
            print("mrt2 native window opening (QtWebEngine, no browser; close to stop)…",
                  flush=True)
            webview.run_app(DIST, on_message, initial_state, meter_state,
                            extra_shim=webapp.icon_fonts_shim() + webapp.KEYBOARD_SELFHEAL_SHIM
                            + IO_PANEL_SHIM, meter_hz=15.0, title=f"MRT2 — {model}")
        else:
            import uvicorn
            print(f"mrt2 web bridge ready → http://{host}:{port}  (Ctrl-C to stop)",
                  flush=True)
            uvicorn.run(build_app(runner, model, midi, io), host=host, port=port,
                        log_level="warning")
    finally:
        midi.shutdown()
        runner.stop()
