"""Collider web bridge (Phase 3).

Serves the reference React Collider UI (built unmodified on Linux) and connects
it to the `JaxRealtimeRunner` over a WebSocket via the shared `webapp` plumbing.
The React source is never edited; a polyfill shim (`webapp.SHIM_BASE`) forwards
`window.webkit…postMessage` over the socket and `window.updateState` pushes state
back. This module only supplies Collider's message handler + state payloads.

Inbound (UI -> bridge) message types handled: uiReady, listRemoteModels,
textPrompts (the IDW-weighted prompt blend), togglePlay, param (index-based).
Native-only messages (loadAudioPrompt, downloadModel, selectDownloadFolder, …)
are acked/ignored — see Phase 5 for audio-prompt cloning.
"""
from . import config, webapp
from .io_panel import IO_PANEL_SHIM, IoController
from .jam import BUFFER_FRAMES

DIST = config.ui_dist("collider/ui")

# native AU parameter indices -> runner setters (from collider/ui/src/App.tsx).
# 5 (volume) -> the TransportControls volume slider; it is a *controlled* slider bound
# to params.volume, so `param` must both set the volume AND echo params.volume back or
# the thumb snaps back (can't scrub). 39 (drumless) -> no-drum token (same path as Jam).
PARAM = {0: "temperature", 1: "top_k", 3: "cfg_musiccoca", 4: "cfg_notes",
         5: "volume", 8: "buffersize", 48: "cfg_drums", 31: "reset", 39: "drumless"}

# Hide controls with no JAX backend (audio-prompt upload — needs the native file
# picker; audio cloning lands in Phase 5). PCA is macOS-only and absent here.
HIDE_UNSUPPORTED_SHIM = """
<script>
(function () {
  const hide = () => {
    document.querySelectorAll('span.material-symbols-outlined').forEach((s) => {
      if (s.textContent.trim() === 'upload') {
        const b = s.closest('button'); if (b) b.style.display = 'none';
      }
    });
  };
  setTimeout(hide, 800);
  new MutationObserver(hide).observe(document.documentElement, {childList: true, subtree: true});
})();
</script>
"""


def make_handlers(runner, model_name: str, io=None):
    """Collider's transport-agnostic trio — see jam.make_handlers. The same closures
    feed either the WS bridge (`build_app`) or the native QWebChannel host. `io`
    (optional) is the live audio-out + MIDI-in I/O picker (Collider has no reference
    MIDI selector, so its panel carries both)."""
    def initial_state():
        st = {
            "modelName": model_name, "isPlaying": runner.control.playing,
            "resourcesMissing": False,
            "remoteModels": ["mrt2_small", "mrt2_base"],
            "params": {"temperature": runner.control.temperature,
                       "topk": runner.control.top_k, "volume": runner.control.volume_db,
                       "drumless": runner.control.drumless},
        }
        if io:
            st.update(io.state())   # audio-out + MIDI-in picker
        return st

    def meter_state():
        return {"audioLevel": round(min(1.0, runner.last_level * 4), 3),
                "metrics": {"underruns": runner.underruns}}

    def on_message(msg):
        if io:
            r = io.handle(msg)   # I/O panel owns listIo/selectAudioOutput/selectMidiInput
            if r is not None:
                return r
        handle(runner, msg, model_name)
        if msg.get("type") == "togglePlay":
            return {"isPlaying": runner.control.playing}
        if msg.get("type") == "param":
            # Echo any applied param back so the controlled UI control holds its value
            # (the custom volume/buffer sliders snap back otherwise — see webapp.PARAM_KEY).
            idx = msg.get("index")
            if idx in webapp.PARAM_KEY and idx in PARAM:
                return {"params": {webapp.PARAM_KEY[idx]: msg.get("value")}}
        return None

    return on_message, initial_state, meter_state


def build_app(runner, model_name: str, io=None):
    on_message, initial_state, meter_state = make_handlers(runner, model_name, io)
    return webapp.build_app(DIST, on_message, initial_state, meter_state,
                            extra_shim=HIDE_UNSUPPORTED_SHIM + IO_PANEL_SHIM)


def handle(runner, msg, model_name):
    t = msg.get("type")
    if t == "textPrompts":
        runner.set_weighted_prompts(msg.get("value", []))
    elif t == "togglePlay":
        runner.control.playing = not runner.control.playing
        runner.set_mute(not runner.control.playing)
    elif t == "param":
        name = PARAM.get(msg.get("index"))
        v = msg.get("value")
        if name == "temperature":
            runner.set_temperature(v)
        elif name == "top_k":
            runner.set_top_k(int(v))
        elif name == "cfg_musiccoca":
            runner.set_cfg_musiccoca(v)
        elif name == "cfg_notes":
            runner.set_cfg_notes(v)
        elif name == "volume":
            runner.set_volume_db(v)
        elif name == "cfg_drums":
            runner.set_cfg_drums(v)
        elif name == "drumless":
            runner.set_drumless(bool(v))
        elif name == "buffersize":
            runner.set_latency_frames(BUFFER_FRAMES.get(int(v), 3))
        elif name == "reset" and v:
            runner.trigger_reset()
    elif t in ("uiReady", "listRemoteModels", "initResources"):
        pass  # handshake handled on connect
    # else: native-only message (audio prompt, model download) — ignored for now


def serve(model="mrt2_small", host="127.0.0.1", port=62420, start_muted=False,
          native=True, jack=False, monitor=True, connect=None, audio_out="default",
          midi_in=None):
    """Run Collider. `native` (default) opens a QtWebEngine window via the in-process
    bridge; `native=False` serves the WebSocket+browser build (CI/fallback).
    `jack=True` (D2) routes audio out as named JACK ports (run under `pw-jack`);
    `connect` auto-wires them into matching JACK clients (e.g. ['VCV']). `audio_out`
    picks the initial output device; all outputs + the MIDI-in port are switchable
    live from the in-window I/O panel (Collider also gets the always-on virtual
    `MRT2:in` MIDI port for CC->param control)."""
    from .audio import make_sink
    from .midi import MidiSource
    from .runner import JaxRealtimeRunner

    if not DIST.exists():
        raise SystemExit(f"Collider UI not built: {DIST}\n"
                         "Build it: see plans/mrt2-linux (Phase 3 Linux build recipe).")
    print(f"Loading {model} (warm cache ~4 s)…", flush=True)
    initial_out = "jack" if (jack or connect) else audio_out
    sink = make_sink(initial_out, monitor=monitor, connect=connect) \
        if initial_out != "default" else None
    runner = JaxRealtimeRunner(model=model, sink=sink)
    runner.control.playing = not start_muted
    runner.set_mute(start_muted)
    midi = MidiSource(runner)   # always-on virtual MRT2:in (CC->params) + selectable ports
    if midi_in:
        midi.open_named(midi_in)
    io = IoController(runner, midi=midi, panel_midi=True,   # Collider has no reference MIDI UI
                      monitor=monitor, connect=connect, current=initial_out)
    runner.start()
    ports = [p["name"] for p in midi.list_ports()]
    print(f"  MIDI input: virtual MRT2:in (CC->params); "
          f"physical ports: {ports or 'none detected'}", flush=True)
    try:
        if native:
            from . import webview
            on_message, initial_state, meter_state = make_handlers(runner, model, io)
            print("Collider native window opening (QtWebEngine, no browser; close to stop)…",
                  flush=True)
            webview.run_app(DIST, on_message, initial_state, meter_state,
                            extra_shim=HIDE_UNSUPPORTED_SHIM + webapp.icon_fonts_shim()
                            + IO_PANEL_SHIM, title=f"MRT2 Collider — {model}")
        else:
            import uvicorn
            print(f"Collider web bridge ready → http://{host}:{port}  (Ctrl-C to stop)",
                  flush=True)
            uvicorn.run(build_app(runner, model, io), host=host, port=port, log_level="warning")
    finally:
        midi.shutdown()
        runner.stop()
