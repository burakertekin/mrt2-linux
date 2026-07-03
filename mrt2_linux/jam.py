"""Jam web bridge (Phase 4).

Serves the reference React Jam UI (built unmodified on Linux) on the shared
`webapp` plumbing and wires Jam's message protocol to the `JaxRealtimeRunner`.
Jam's interaction model is MIDI-first: an on-screen piano + computer keyboard
(both arrive as `kbdNote` messages) and any physical MIDI port (via `MidiSource`)
drive `runner.note_on/off`, which condition the model in real time. Presets are
the reference UI's built-in PROMPT_SUGGESTIONS; switching one just sends a
`textPrompts` blend, so the live-control path from Collider is reused as-is.

New vs Collider: kbdNote (note on/off), physical MIDI selection, `activeNotes`
push (piano highlight + auto-play), `audioLevels {left,right}` + richer metrics,
the volume param, Solo mode (mapped to the MIDI gate), buffer-size (-> playback
latency), and drumless (-> no-drum conditioning token). Controls with no live JAX
equivalent — unmask_width, onset-mode — are acked as no-ops.
"""
import os
import pathlib

from . import config, webapp
from .io_panel import IO_PANEL_SHIM, IoController

DIST = config.ui_dist("jam/ui")

# Set MRT2_DEBUG_NOTES=1 to log every note on/off + the live held count — use this
# to tell a stuck note (no OFF arrives / held never returns to 0) from expected
# Jam-mode sustain.
DEBUG_NOTES = os.environ.get("MRT2_DEBUG_NOTES") == "1"

# AU parameter indices -> runner setters (from jam/ui/src/App.tsx). Indices with
# no live JAX equivalent (7 unmaskwidth, 46 onsetmode) are absent -> acked as
# no-ops. 8 (buffersize) -> playback latency; 39 (drumless) -> force no-drum token.
PARAM = {0: "temperature", 1: "top_k", 3: "cfg_musiccoca", 4: "cfg_notes",
         5: "volume", 48: "cfg_drums", 31: "reset", 8: "buffersize", 39: "drumless"}

# Jam's buffer-size control (param 8) -> ring-fill latency in 40 ms frames. The
# macOS app's 43/85/171 ms options assume just-in-time RT-thread generation; our
# decoupled Python producer needs a couple of frames of slack over the ~11 ms p99
# step, so the Linux floor is higher: 120 / 200 / 320 ms (low/med/high).
BUFFER_FRAMES = {0: 3, 1: 5, 2: 8}

# Direct-DOM optimistic highlight (Phase 1, #2): the React-routed highlight was
# fast WHEN it fired but intermittently never painted — the heavy MUI tree doesn't
# reconcile reliably under real-time load. So we bypass React entirely: toggle an
# `!important` CSS class straight on the key element. React leaves it alone (it
# never rewrites the key's constant className), and our class overrides React's
# inline background — so the flash never depends on a React render. Covers
# computer-keyboard + on-screen piano (both post `kbdNote`); hardware MIDI still
# lights via the server meter (it never reaches this browser channel). Accent color
# is read live from the App's colored header so the look stays exact. React source
# untouched.
HIGHLIGHT_SHIM = """
<script>
(function () {
  // Make OUR class the sole authority for key color: force the default key colors
  // with !important (overriding React's inline backgroundColor, which it sets from
  // activeNotes but under load sometimes fails to re-render away -> stuck-lit key).
  // `.mrt2-lit` then wins (more specific + !important). So the highlight no longer
  // depends on React rendering at all. Default colors match the reference
  // (whiteKeyColor #FAFAFA / blackKeyColor #000), so the look is unchanged.
  var s = document.createElement('style');
  s.textContent =
    '.white-key{background-color:#FAFAFA !important;}' +
    '.black-key{background-color:#000 !important;}' +
    '.white-key.mrt2-lit,.black-key.mrt2-lit{background-color:var(--mrt2-accent,#bbb) !important;}';
  (document.head || document.documentElement).appendChild(s);

  var GRACE = 80, pressedAt = {};
  function refreshAccent() {
    try {
      var root = document.querySelector('#root');
      var hdr = root && root.firstElementChild && root.firstElementChild.firstElementChild;
      var c = hdr && getComputedStyle(hdr).backgroundColor;
      if (c && c !== 'rgba(0, 0, 0, 0)' && c !== 'transparent')
        document.documentElement.style.setProperty('--mrt2-accent', c);
    } catch (e) {}
  }
  function keyEl(n) { return document.querySelector('[data-note="' + n + '"]'); }

  // Instant optimistic light on PRESS — no React, no round-trip.
  var au = window.webkit.messageHandlers.auHost;
  var realPost = au.postMessage.bind(au);
  au.postMessage = function (m) {
    try {
      if (m && m.type === 'kbdNote' && m.on) {
        var el = keyEl(m.note);
        if (el) { refreshAccent(); el.classList.add('mrt2-lit'); pressedAt[m.note] = Date.now(); }
      }
    } catch (e) {}
    return realPost(m);
  };

  // Reconcile to the server's authoritative held(+linger) set: light confirmed
  // keys and CLEAR any lit key the server no longer lists (past a short grace).
  // This is what un-sticks a key whose browser key-up was dropped — the server
  // watchdog auto-releases it, the held-set changes, and we remove the class here.
  window.__onActiveNotes = function (active) {
    try {
      var set = {}; for (var i = 0; i < active.length; i++) set[active[i]] = 1;
      for (var k in set) { var e = keyEl(k); if (e) e.classList.add('mrt2-lit'); }
      var lit = document.querySelectorAll('[data-note].mrt2-lit');
      for (var j = 0; j < lit.length; j++) {
        var note = lit[j].getAttribute('data-note');
        if (!set[note] && Date.now() - (pressedAt[note] || 0) > GRACE)
          lit[j].classList.remove('mrt2-lit');
      }
    } catch (e) {}
  };

  // (computer-keyboard chord-safe key-up self-heal lives in webapp.KEYBOARD_SELFHEAL_SHIM,
  // injected alongside this shim by both Jam and mrt2)
})();
</script>
"""


def make_handlers(runner, model_name: str, midi=None, io=None):
    """The transport-agnostic Jam trio: ``(on_message, initial_state, meter_state)``.

    These three closures (plus ``HIGHLIGHT_SHIM``) are the entire Jam ↔ host
    contract — they touch only the runner and never the transport. `build_app`
    wires them to a WebSocket; the native-webview app wires the *same* closures to
    an in-process QWebChannel bridge. Returned in the order `webapp.build_app`
    expects so callers can splat them straight through. `io` (optional) is the
    live audio-out I/O picker — its state seeds the panel and it handles the io
    messages before Jam's own handler.
    """
    # In-memory persistence for the reference UI's preset overrides (echoed back
    # on connect so the UI behaves identically to the macOS native store).
    store = {"rockerIndex": 0, "userPresets": {"solo": {}, "jam": {}},
             "computerKeyboardMidi": True}

    def initial_state():
        st = {
            "modelName": model_name, "isPlaying": runner.control.playing,
            "resourcesMissing": False,
            "remoteModels": ["mrt2_small", "mrt2_base"], "localModels": [model_name],
            "computerKeyboardMidi": store["computerKeyboardMidi"],
            "midiSources": midi.list_ports() if midi else [],
            "solomode": runner.control.midi_gate_enabled,
            "savedUserPresets": store["userPresets"],
            "savedRockerIndex": store["rockerIndex"],
            "prompt": "",   # "" -> UI seeds the first preset and sends it back
            "params": _params(runner),
        }
        if io:
            st.update(io.state())   # audio-out picker (MIDI stays in the reference UI)
        return st

    # Change-detected meter: every push runs `window.updateState`, which re-renders
    # the whole (heavy MUI) Jam tree — so a naive high-rate poll re-renders 60×/s
    # and saturates the browser main thread (the lag/jank). We only emit fields that
    # actually changed (idle → {} → zero re-renders) and poll at a modest rate. The
    # optimistic shim handles the press highlight instantly; this just reconciles.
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
    # 15 Hz: smooth-enough meter, ~4× fewer re-renders than 60 Hz, and change
    # detection drops it to ~0 when idle. Press highlight is instant via the shim.
    return webapp.build_app(DIST, on_message, initial_state, meter_state,
                            extra_shim=HIGHLIGHT_SHIM + webapp.KEYBOARD_SELFHEAL_SHIM
                            + IO_PANEL_SHIM, meter_hz=15.0)


def _params(runner):
    c = runner.control
    return {"temperature": c.temperature, "topk": c.top_k,
            "cfgnotes": c.cfg_notes, "cfgnotesuser": c.cfg_notes,
            "cfgmusiccoca": c.cfg_musiccoca, "cfgdrums": c.cfg_drums,
            "unmaskwidth": 0, "buffersize": 0, "volume": c.volume_db,
            "drumless": c.drumless, "onsetmode": False}


def handle(runner, msg, store, midi):
    t = msg.get("type")
    if t == "textPrompts":
        runner.set_weighted_prompts(msg.get("value", []))
    elif t == "kbdNote":
        note = int(msg.get("note", -1))
        on = bool(msg.get("on"))
        (runner.note_on if on else runner.note_off)(note)
        if DEBUG_NOTES:
            print(f"[note] {'ON ' if on else 'OFF'} {note:3d}  held={runner.control.active_notes}"
                  f"  {runner.held_notes()}", flush=True)
        # Highlight is handled client-side: the shim lights the key instantly on
        # press (direct DOM) and reconciles to the server's held-set via the meter's
        # activeNotes pushes — so no per-message echo (which would force an extra
        # heavy React re-render) is needed here.
    elif t == "togglePlay":
        playing = bool(msg.get("value", not runner.control.playing))
        runner.control.playing = playing
        runner.set_mute(not playing)
        return {"isPlaying": playing}
    elif t == "setSoloMode":
        runner.set_midi_gate(bool(msg.get("value")))   # solo = play only while held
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
    elif t == "saveRockerIndex":
        store["rockerIndex"] = msg.get("value", 0)
    elif t == "saveUserPresets":
        store["userPresets"] = {"solo": msg.get("solo", {}), "jam": msg.get("jam", {})}
    # uiReady / listRemoteModels / openSettings / model + audio-prompt + resource
    # messages -> handshake-on-connect or native-only: acked as no-ops.


def _set_param(runner, index, v):
    name = PARAM.get(index)
    if name == "temperature":
        runner.set_temperature(v)
    elif name == "top_k":
        runner.set_top_k(int(v))
    elif name == "volume":
        runner.set_volume_db(v)
    elif name == "cfg_musiccoca":
        runner.set_cfg_musiccoca(v)
    elif name == "cfg_notes":
        runner.set_cfg_notes(v)
    elif name == "cfg_drums":
        runner.set_cfg_drums(v)
    elif name == "reset" and v:
        runner.trigger_reset()
    elif name == "buffersize":
        runner.set_latency_frames(BUFFER_FRAMES.get(int(v), 3))
    elif name == "drumless":
        runner.set_drumless(bool(v))
    # unmaskwidth / onsetmode -> no live JAX path (no-op)


def serve(model="mrt2_small", host="127.0.0.1", port=62421, latency_ms=120,
          native=True, jack=False, monitor=True, connect=None, audio_out="default",
          midi_in=None):
    """Run the Jam instrument. `native` (default) opens a self-contained QtWebEngine
    window via the in-process bridge (D1); `native=False` serves the WebSocket+browser
    build instead — kept as the CI/fallback harness (`spikes/jam_e2e.py`, no display).
    `jack=True` (D2) routes audio out as named JACK ports (run under `pw-jack`);
    `connect` auto-wires them into matching JACK clients (e.g. ['VCV']). `audio_out`
    picks the initial output device (any `list_output_devices` id); all of these are
    also switchable live from the in-window I/O panel."""
    from .audio import make_sink
    from .midi import MidiSource
    from .runner import JaxRealtimeRunner

    if not DIST.exists():
        raise SystemExit(f"Jam UI not built: {DIST}\n"
                         "Build it: cd examples/jam/ui && "
                         "npx vite build --config config/vite.linux.config.ts")
    print(f"Loading {model} (warm cache ~4 s)…", flush=True)
    initial_out = "jack" if (jack or connect) else audio_out
    sink = make_sink(initial_out, monitor=monitor, connect=connect) \
        if initial_out != "default" else None
    runner = JaxRealtimeRunner(model=model, sink=sink, latency_seconds=latency_ms / 1000.0)
    # Start paused/silent: an instrument shouldn't generate audio on launch. The
    # UI's play button (or playing a note -> the UI auto-starts) begins output.
    runner.control.playing = False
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
            from . import webview
            on_message, initial_state, meter_state = make_handlers(runner, model, midi, io)
            print("Jam native window opening (QtWebEngine, no browser; close to stop)…",
                  flush=True)
            webview.run_app(DIST, on_message, initial_state, meter_state,
                            extra_shim=HIGHLIGHT_SHIM + webapp.KEYBOARD_SELFHEAL_SHIM
                            + IO_PANEL_SHIM, meter_hz=15.0, title=f"MRT2 Jam — {model}")
        else:
            import uvicorn
            print(f"Jam web bridge ready → http://{host}:{port}  (Ctrl-C to stop)",
                  flush=True)
            uvicorn.run(build_app(runner, model, midi, io), host=host, port=port,
                        log_level="warning")
    finally:
        midi.shutdown()
        runner.stop()
