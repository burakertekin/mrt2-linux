"""In-process QtWebEngine host — the native-window sibling of `webapp.py`.

Same contract as `webapp.build_app` — `(dist, on_message, initial_state,
meter_state, extra_shim, meter_hz)` — but delivers the reference React UI in an
embedded **QtWebEngine** (Chromium) window with NO browser and NO WebSocket: an
in-process **QWebChannel** object carries the same JSON protocol. The macOS bridge
interface (`window.webkit.messageHandlers.auHost.postMessage`) is polyfilled onto
the channel exactly as `webapp.SHIM_BASE` polyfills it onto a socket, so the React
sources stay untouched and any app's `extra_shim` (e.g. Jam's `HIGHLIGHT_SHIM`) is
reused byte-for-byte. The WS path in `webapp.py` is kept as the CI/fallback harness.

Threading: like webapp's asyncio meter, engine state is *polled* on a QTimer in the
GUI thread (never pushed from the runner thread), so there is no cross-thread JS
call — the timer fires and the signal runs JS, both on the GUI thread.
"""
import json
import os
import pathlib
import tempfile

# Opt-in (MRT2_JS_DEBUG=1): surface uncaught JS errors + full stacks to the terminal.
# Qt prints page console output to stderr as `js: …`; builds are minify:false so the
# stack names real functions. Catches recursion/render-loop bugs the headless gates miss.
DEBUG_JS_SHIM = """
<script>
window.addEventListener('error', function (e) {
  try { console.error('MRT2_JS_ERROR ' + ((e.error && e.error.stack) || e.message)); } catch (x) {}
}, true);
window.addEventListener('unhandledrejection', function (e) {
  try { console.error('MRT2_JS_REJECT ' + ((e.reason && e.reason.stack) || e.reason)); } catch (x) {}
});
</script>
"""

# QWebChannel transport shim — the in-process analogue of webapp.SHIM_BASE.
# Polyfills the SAME macOS bridge interface onto a QWebChannel object instead of a
# socket: postMessage -> bridge.fromUi (a Python @Slot), and the bridge's toUi
# signal -> window.updateState / window.__onActiveNotes. Defined synchronously
# (queues until the channel connects) so an extra_shim can wrap postMessage and the
# React bundle can post before the channel is ready — same role as the WS outbox.
TRANSPORT_SHIM = """
<script>
(function () {
  var bridge = null, outbox = [];
  function send(m) { var s = JSON.stringify(m);
    (bridge) ? bridge.fromUi(s) : outbox.push(s); }
  window.webkit = { messageHandlers: { auHost: { postMessage: send } } };
  function onState(s) {
    try { var st = JSON.parse(s);
      if (window.updateState) window.updateState(st);
      if (st && st.activeNotes && window.__onActiveNotes) window.__onActiveNotes(st.activeNotes);
      if (window.__onHostState) window.__onHostState(st);   // raw host state (I/O panel)
    } catch (e) {}
  }
  new QWebChannel(qt.webChannelTransport, function (channel) {
    bridge = channel.objects.bridge;
    bridge.toUi.connect(onState);
    while (outbox.length) bridge.fromUi(outbox.shift());   // flush queued posts
  });
})();
</script>
"""


def _bridge_class():
    """Build the Bridge QObject lazily so importing this module doesn't require Qt
    (keeps `import mrt2_linux.jam` cheap for the WS path / headless tooling)."""
    from PySide6.QtCore import QObject, Signal, Slot

    class Bridge(QObject):
        """In-process replacement for webapp's `/ws` endpoint.

        `fromUi` mirrors the WS receive loop (uiReady -> replay the handshake, then
        `on_message`, push any immediate reply); `push` + the meter timer mirror the
        meter task. Lives only on the GUI thread, so no cross-thread push.
        """
        toUi = Signal(str)

        def __init__(self, on_message, initial_state):
            super().__init__()
            self._on_message = on_message
            self._initial_state = initial_state

        @Slot(str)
        def fromUi(self, s):
            msg = json.loads(s)
            if msg.get("type") == "uiReady":
                self.push(self._initial_state())   # deterministic handshake (see webapp)
            reply = self._on_message(msg)
            if reply:
                self.push(reply)

        def push(self, state):
            self.toUi.emit(json.dumps(state))

    return Bridge


def _inject(html: str, extra_shim: str) -> str:
    """Inline qwebchannel.js (from Qt's qrc, so no scheme/CORS games on a file://
    page) + the transport shim + the app's extra_shim, right after <head> so they
    run before the bundle — identical injection point to webapp."""
    from PySide6.QtCore import QFile, QIODevice
    f = QFile(":/qtwebchannel/qwebchannel.js")
    if not f.open(QIODevice.ReadOnly):
        raise RuntimeError("could not read qrc:///qtwebchannel/qwebchannel.js")
    qwc = bytes(f.readAll().data()).decode()
    f.close()
    head = f"<head><script>{qwc}</script>{TRANSPORT_SHIM}{extra_shim}"
    return html.replace("<head>", head, 1)


def run_app(dist: pathlib.Path, on_message, initial_state, meter_state,
            extra_shim: str = "", meter_hz: float = 10.0, title: str = "MRT2",
            size=(1280, 860)):
    """Open the native webview window and run the Qt event loop until it closes.

    Blocking — the caller sets up the runner before and tears it down after (in its
    own try/finally), exactly as `jam.serve` brackets `uvicorn.run` for the WS path.
    Args mirror `webapp.build_app` so an app wires either transport with one swap.
    """
    from PySide6.QtCore import QTimer, QUrl
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    view = QWebEngineView()
    view.setWindowTitle(title)
    view.resize(*size)

    bridge = _bridge_class()(on_message, initial_state)
    channel = QWebChannel()
    channel.registerObject("bridge", bridge)
    view.page().setWebChannel(channel)   # must precede load() so qt.webChannelTransport exists

    # Change-detected meter polled in the GUI thread; skip empty pushes so idle ->
    # zero JS work (meter_state returns {} when nothing changed).
    timer = QTimer()
    timer.setInterval(int(1000 / meter_hz))

    def _tick():
        st = meter_state()
        if st:
            bridge.push(st)
    timer.timeout.connect(_tick)
    timer.start()

    # Single-file bundle (~0.9 MB) exceeds setHtml's reliable size; load injected
    # HTML from a temp file:// instead, and clean it up on exit.
    if os.environ.get("MRT2_JS_DEBUG") == "1":
        extra_shim = DEBUG_JS_SHIM + extra_shim   # error capture must register first
    tmp = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False)
    tmp.write(_inject(dist.read_text(), extra_shim))
    tmp.close()
    view.load(QUrl.fromLocalFile(tmp.name))
    view.show()
    try:
        app.exec()
    finally:
        timer.stop()
        pathlib.Path(tmp.name).unlink(missing_ok=True)
