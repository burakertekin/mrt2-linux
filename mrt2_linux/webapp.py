"""Shared web-bridge plumbing for the reference React UIs (Phase 3+).

The macOS apps talk to their host through
``window.webkit.messageHandlers.auHost.postMessage``; we serve each app's
single-file Vite bundle with a small ``<script>`` shim that polyfills that exact
interface onto a WebSocket and pushes engine state back via ``window.updateState``.
The React sources are never edited. Collider (Phase 3) and Jam (Phase 4) supply
their own message handlers + state payloads; everything else is identical and
lives here.
"""
import asyncio
import json
import pathlib

# webkit -> WS polyfill: the single channel every reference UI posts through.
SHIM_BASE = """
<script>
(function () {
  const ws = new WebSocket("ws://" + location.host + "/ws");
  const outbox = [];
  ws.onopen = () => { while (outbox.length) ws.send(outbox.shift()); };
  ws.onmessage = (e) => {
    try { const s = JSON.parse(e.data);
      if (window.updateState) window.updateState(s);
      // Optional hook for an app shim that drives a non-React view (e.g. Jam's
      // direct-DOM highlight reconcile). Unused by apps that don't set it.
      if (s && s.activeNotes && window.__onActiveNotes) window.__onActiveNotes(s.activeNotes);
      if (window.__onHostState) window.__onHostState(s);   // raw host state (I/O panel)
    } catch (_) {}
  };
  const send = (m) => { const s = JSON.stringify(m);
    (ws.readyState === 1) ? ws.send(s) : outbox.push(s); };
  window.webkit = { messageHandlers: { auHost: { postMessage: send } } };
})();
</script>
"""


# Chord-safe dropped-keyup self-heal for the computer keyboard (shared by Jam + mrt2).
# QtWebEngine can drop a key-up under fast play, leaving a note stuck ON — and the
# reference then ignores the re-press (its pressedKeys map still thinks the key is held).
# On a fresh (non-repeat) key-DOWN for a note key we synthesize a key-up for THAT SAME
# key first: a genuinely-up key is a no-op (no held note in the reference), a stale one is
# released so the key-down re-triggers cleanly. It only ever touches the key being pressed,
# so held CHORD notes are never disturbed — no timer, and no dependency on OS key-repeat
# (which repeats only the LAST key, the old watchdog's chord-breaking flaw). Capture phase
# runs before the reference handler; blur (reference) still releases all on focus loss.
KEYBOARD_SELFHEAL_SHIM = """
<script>
(function () {
  var NOTE_KEYS = {a:1,w:1,s:1,e:1,d:1,f:1,t:1,g:1,y:1,h:1,u:1,j:1,k:1,o:1,l:1,p:1,';':1};
  function inField() { var a = document.activeElement;
    return !!a && (a.tagName === 'INPUT' || a.tagName === 'TEXTAREA'); }
  window.addEventListener('keydown', function (e) {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    var k = (e.key || '').toLowerCase();
    if (NOTE_KEYS[k] && !inField())
      window.dispatchEvent(new KeyboardEvent('keyup', { key: k, bubbles: true }));
  }, true);
})();
</script>
"""


# AU parameter address -> UI params-state key (from the reference `paramKeyForAddress`).
# The reference UIs bind their controls to a params state that only updates from a
# server-echoed `params`, with NO optimistic local update — so an applied param must be
# echoed back or a *controlled* control (notably the custom TransportControls volume /
# buffer sliders) snaps back to its old value (can't scrub). Apps echo via this map for
# the indices they actually apply; reset (31) is momentary and never echoed.
PARAM_KEY = {0: "temperature", 1: "topk", 3: "cfgmusiccoca", 4: "cfgnotes",
             5: "volume", 6: "mute", 8: "buffersize", 32: "bypass",
             39: "drumless", 45: "midigate", 48: "cfgdrums"}


# ── icon fonts for the native file:// path (shared by mrt2 + Collider) ─────
FONTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "ui" / "mrt2" / "fonts"


def icon_fonts_shim() -> str:
    """`<style>` that replaces the reference UIs' Google-Fonts `@import` (QtWebEngine
    ignores it from a file:// page): the bundled Material Symbols / Material Icons
    woff2 as `@font-face` (absolute file:// URLs) AND the class→family bindings, so the
    icon-ligature <span>s render as glyphs instead of their literal names. Needed by
    both mrt2 and Collider on the native path; the browser (`--web`) keeps the @import."""
    sym = (FONTS_DIR / "material-symbols-outlined.woff2").as_uri()
    ico = (FONTS_DIR / "material-icons.woff2").as_uri()
    return f"""
<style>
@font-face {{ font-family: 'Material Symbols Outlined'; font-style: normal;
  font-weight: 100 700; src: url('{sym}') format('woff2'); font-display: block; }}
@font-face {{ font-family: 'Material Icons'; font-style: normal;
  font-weight: 400; src: url('{ico}') format('woff2'); font-display: block; }}
.material-symbols-outlined {{ font-family: 'Material Symbols Outlined' !important;
  font-weight: normal; font-style: normal; line-height: 1; letter-spacing: normal;
  text-transform: none; display: inline-block; white-space: nowrap; word-wrap: normal;
  direction: ltr; -webkit-font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }}
.material-icons {{ font-family: 'Material Icons' !important;
  font-weight: normal; font-style: normal; line-height: 1; letter-spacing: normal;
  text-transform: none; display: inline-block; white-space: nowrap; word-wrap: normal;
  direction: ltr; -webkit-font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }}
</style>
"""


def build_app(dist: pathlib.Path, on_message, initial_state, meter_state,
              extra_shim: str = "", meter_hz: float = 10.0):
    """Generic FastAPI app for a reference UI.

    Args:
      dist: path to the built single-file ``index.html``.
      on_message: ``(msg) -> dict | None`` — handles one inbound UI message and
        optionally returns a state dict to push back immediately.
      initial_state: ``() -> dict`` — handshake state sent once on connect.
      meter_state: ``() -> dict`` — pushed every ``1/meter_hz`` s (level, metrics…).
      extra_shim: app-specific ``<script>`` injected after ``SHIM_BASE``.
    """
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return dist.read_text().replace("<head>", "<head>" + SHIM_BASE + extra_shim, 1)

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()

        async def push(state):
            await sock.send_text(json.dumps(state))

        # The on-connect push can be dropped: the polyfill shim opens the socket
        # from <head>, before React mounts and registers window.updateState. Every
        # reference UI re-announces with `uiReady` from its mount effect, so we
        # replay the handshake then — that's the deterministic delivery.
        await push(initial_state())

        async def meter():
            try:
                while True:
                    await push(meter_state())
                    await asyncio.sleep(1.0 / meter_hz)
            except Exception:
                pass

        meter_task = asyncio.create_task(meter())
        try:
            while True:
                msg = json.loads(await sock.receive_text())
                if msg.get("type") == "uiReady":
                    await push(initial_state())   # deterministic handshake (see above)
                reply = on_message(msg)
                if reply:
                    await push(reply)
        except WebSocketDisconnect:
            pass
        finally:
            meter_task.cancel()

    return app
