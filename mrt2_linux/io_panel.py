"""Live I/O picker — a floating audio-out (+ optional MIDI-in) selector shared by
all three apps, without touching the upstream React bundle.

Two pieces, mirroring the rest of the codebase:

- ``IO_PANEL_SHIM`` — a self-contained ``<script>`` (like Jam's ``HIGHLIGHT_SHIM``)
  injected after the transport shim. It appends a small overlay to ``document.body``
  (outside ``#root`` so React never reconciles it), posts ``selectAudioOutput`` /
  ``selectMidiInput`` / ``listIo`` over the existing ``auHost`` channel, and reads the
  device lists back through the ``window.__onHostState`` hook the transports call on
  every pushed state (symmetric with ``__onActiveNotes``).
- ``IoController`` — the host side: ``state()`` contributes the device lists to an
  app's ``initial_state``; ``handle(msg)`` performs the live ``runner.swap_sink`` /
  ``midi.open`` and echoes the new selection back. Wired into jam/mrt2 (audio only —
  they already have the reference UI's MIDI selector) and Collider (audio + MIDI).

Message types owned here (never collide with the reference UIs' own types):
``listIo``, ``selectAudioOutput``, ``selectMidiInput``.
"""
from . import audio

# The io messages this controller owns; apps route these to `IoController.handle`
# before their own handler (see `on_message` wiring in each app).
IO_TYPES = ("listIo", "selectAudioOutput", "selectMidiInput", "jackConnect")


class IoController:
    """Host-side state + handlers for the I/O panel. One per app instance."""

    def __init__(self, runner, midi=None, panel_midi: bool = False,
                 monitor: bool = True, connect=None, current: str = "default"):
        self.runner = runner
        self.midi = midi
        self.panel_midi = panel_midi      # show the MIDI-in dropdown in the panel?
        self._monitor = monitor
        self._connect = connect
        self.current = current            # currently selected audio-out id

    def state(self) -> dict:
        """Fields merged into the app's `initial_state` so the panel can populate."""
        s = {
            "audioOutputs": audio.list_output_devices(),
            "selectedAudioOutput": self.current,
        }
        s.update(self._jack_state())
        if self.panel_midi and self.midi is not None:
            s["panelMidi"] = True
            s["midiSources"] = self.midi.list_ports()
        return s

    def _jack_state(self) -> dict:
        """Live JACK routing targets when JACK is the active output (else cleared, so
        the panel hides the 'Route to' row)."""
        sink = self.runner.sink
        if self.current == "jack" and isinstance(sink, audio.JackSink):
            return {"jackTargets": sink.list_input_clients(),
                    "jackTarget": sink._target_client or ""}
        return {"jackTargets": [], "jackTarget": ""}

    def handle(self, msg) -> dict | None:
        """Handle one io message; returns a state dict for `IO_TYPES`, else None."""
        t = msg.get("type")
        if t == "listIo":
            return self.state()
        if t == "selectAudioOutput":
            return self._select_audio(msg.get("id"))
        if t == "selectMidiInput":
            if self.midi is not None:
                self.midi.open(int(msg.get("endpoint", 0)))
            return {"midiSources": self.midi.list_ports() if self.midi else []}
        if t == "jackConnect":
            sink = self.runner.sink
            if isinstance(sink, audio.JackSink):
                sink.connect_to(msg.get("client") or "")
            return self._jack_state()
        return None

    def _select_audio(self, device_id) -> dict:
        try:
            # JACK: start SILENT (no speaker monitor) so you only hear it once routed
            # to VCV / a DAW — unless a --connect target was given at launch. Other
            # backends monitor normally.
            mon = self._monitor and device_id != "jack"
            sink = audio.make_sink(device_id, monitor=mon, connect=self._connect)
            self.runner.swap_sink(sink)
            self.current = device_id
        except (Exception, SystemExit) as e:   # JackSink raises SystemExit on no pw-jack
            return {"audioError": str(e), "selectedAudioOutput": self.current}
        reply = {"selectedAudioOutput": self.current}
        reply.update(self._jack_state())       # surface routing targets when jack is picked
        return reply


# Injected overlay. Vanilla JS, no framework; appended to <body> outside React's
# #root. Populated + kept in sync via window.__onHostState (called by the transport
# on every pushed state). Posts through the polyfilled auHost channel.
IO_PANEL_SHIM = r"""
<script>
(function () {
  var state = { outs: [], sel: null, midi: null, panelMidi: false,
                jackTargets: [], jackTarget: '' };
  function post(m) {
    try { window.webkit.messageHandlers.auHost.postMessage(m); } catch (e) {}
  }

  var root, btn, body, audioSel, midiRow, midiSel, jackRow, jackSel, status;
  // Position persists per app (keyed on the window-title prefix) so a drag sticks
  // across launches, and each app — whose busy corners differ — keeps its own spot.
  var POS_KEY = 'mrt2-io-pos:' + (document.title || '').split('—')[0].trim();
  function savePos() {
    try { localStorage.setItem(POS_KEY, root.style.left + '|' + root.style.top); } catch (e) {}
  }
  function loadPos() {
    try { var v = localStorage.getItem(POS_KEY);
      if (v) { var p = v.split('|'); return { left: p[0], top: p[1] }; } } catch (e) {}
    return null;
  }
  function clamp() {   // keep the button on-screen after drags / window resizes
    var r = root.getBoundingClientRect();
    var maxL = Math.max(0, window.innerWidth - r.width - 4);
    var maxT = Math.max(0, window.innerHeight - btn.offsetHeight - 4);
    root.style.left = Math.min(Math.max(0, parseFloat(root.style.left) || 0), maxL) + 'px';
    root.style.top = Math.min(Math.max(0, parseFloat(root.style.top) || 0), maxT) + 'px';
  }
  function build() {
    if (root || !document.body) return;
    root = document.createElement('div');
    root.id = 'mrt2-io';
    root.style.cssText =
      'position:fixed;left:0;top:0;z-index:2147483647;font:12px/1.4 ' +
      '-apple-system,Segoe UI,Roboto,sans-serif;color:#eee;';
    btn = document.createElement('button');
    btn.textContent = '🎚 I/O';
    btn.title = 'Drag to move · click to open I/O';
    btn.style.cssText =
      'background:#1e1e24;color:#eee;border:1px solid #3a3a44;border-radius:8px;' +
      'padding:6px 10px;cursor:grab;box-shadow:0 2px 8px rgba(0,0,0,.4);touch-action:none;';
    body = document.createElement('div');
    body.style.cssText =
      'display:none;margin-top:6px;background:#1e1e24;border:1px solid #3a3a44;' +
      'border-radius:8px;padding:10px;min-width:240px;box-shadow:0 4px 16px rgba(0,0,0,.5);';
    function toggle() {
      var open = body.style.display === 'none';
      body.style.display = open ? 'block' : 'none';
      if (open) post({ type: 'listIo' });   // refresh lists on open
    }
    body.appendChild(mkRow('Audio out', audioSel = mkSelect(function (v) {
      setStatus('switching…'); post({ type: 'selectAudioOutput', id: v });
    })));
    midiRow = mkRow('MIDI in', midiSel = mkSelect(function (v) {
      post({ type: 'selectMidiInput', endpoint: parseInt(v, 10) });
    }));
    midiRow.style.display = 'none';
    body.appendChild(midiRow);
    // JACK routing target — shown only when the output is 'jack'. Picks the live
    // client (VCV Rack, Ardour…) to wire MRT2:out_* into, so no patchbay step.
    jackRow = mkRow('Route to', jackSel = mkSelect(function (v) {
      setStatus('routing…'); post({ type: 'jackConnect', client: v });
    }));
    jackRow.style.display = 'none';
    body.appendChild(jackRow);
    status = document.createElement('div');
    status.style.cssText = 'margin-top:6px;color:#9a9aa5;min-height:14px;';
    body.appendChild(status);
    root.appendChild(btn); root.appendChild(body);
    document.body.appendChild(root);

    // Initial placement: the saved spot, else top-center — clear of every app's
    // corner clusters (Collider's transport/model/timing/add-prompt buttons, Jam &
    // mrt2's bottom piano + mrt2's right-edge meter column). Drag to taste; it sticks.
    var saved = loadPos();
    if (saved) { root.style.left = saved.left; root.style.top = saved.top; }
    else { root.style.left = Math.round(window.innerWidth / 2 - root.offsetWidth / 2) + 'px';
           root.style.top = '12px'; }
    clamp();

    // Drag the button to move the panel; a real click (no drag) opens it. A move of
    // >4px is treated as a drag, so the trailing click is suppressed.
    var dragging = false, moved = false, sx = 0, sy = 0, ox = 0, oy = 0;
    btn.addEventListener('mousedown', function (e) {
      dragging = true; moved = false; sx = e.clientX; sy = e.clientY;
      ox = parseFloat(root.style.left) || 0; oy = parseFloat(root.style.top) || 0;
      btn.style.cursor = 'grabbing'; e.preventDefault();
    });
    window.addEventListener('mousemove', function (e) {
      if (!dragging) return;
      var dx = e.clientX - sx, dy = e.clientY - sy;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) moved = true;
      root.style.left = (ox + dx) + 'px'; root.style.top = (oy + dy) + 'px';
    });
    window.addEventListener('mouseup', function () {
      if (!dragging) return;
      dragging = false; btn.style.cursor = 'grab';
      if (moved) { clamp(); savePos(); }
    });
    btn.addEventListener('click', function () {
      if (moved) { moved = false; return; }   // was a drag, not a click
      toggle();
    });
    window.addEventListener('resize', clamp);
    render();
  }
  function mkRow(label, ctrl) {
    var row = document.createElement('div');
    row.style.cssText = 'display:flex;align-items:center;gap:8px;margin:4px 0;';
    var l = document.createElement('span');
    l.textContent = label; l.style.cssText = 'width:64px;color:#bbb;';
    row.appendChild(l); row.appendChild(ctrl); return row;
  }
  function mkSelect(onchange) {
    var s = document.createElement('select');
    s.style.cssText =
      'flex:1;background:#111;color:#eee;border:1px solid #3a3a44;border-radius:6px;' +
      'padding:4px 6px;max-width:200px;';
    s.onchange = function () { onchange(s.value); };
    return s;
  }
  function setStatus(t) { if (status) status.textContent = t || ''; }

  function fill(sel, items, value) {
    if (!sel) return;
    sel.innerHTML = '';
    items.forEach(function (it) {
      var o = document.createElement('option');
      o.value = String(it.value); o.textContent = it.label;
      if (String(it.value) === String(value)) o.selected = true;
      sel.appendChild(o);
    });
  }
  function render() {
    if (!root) return;
    fill(audioSel, state.outs.map(function (d) {
      return { value: d.id, label: d.label };
    }), state.sel);
    if (state.panelMidi && state.midi) {
      midiRow.style.display = 'flex';
      var items = [{ value: 0, label: 'None (virtual MRT2:in only)' }];
      state.midi.forEach(function (m) { items.push({ value: m.endpoint, label: m.name }); });
      var cur = 0;
      state.midi.forEach(function (m) { if (m.connected) cur = m.endpoint; });
      fill(midiSel, items, cur);
    }
    if (state.sel === 'jack') {
      jackRow.style.display = 'flex';
      var jitems = [{ value: '', label: 'Not routed (silent)' },
                    { value: '__monitor__', label: 'Speakers (monitor)' }];
      (state.jackTargets || []).forEach(function (c) { jitems.push({ value: c, label: c }); });
      fill(jackSel, jitems, state.jackTarget || '');
    } else if (jackRow) {
      jackRow.style.display = 'none';
    }
  }

  // Receives every host push; updates only the fields present (meter pushes omit
  // the device lists, so the panel keeps them).
  window.__onHostState = function (st) {
    try {
      if (st.audioOutputs) state.outs = st.audioOutputs;
      if (typeof st.selectedAudioOutput !== 'undefined') { state.sel = st.selectedAudioOutput; setStatus(''); }
      if (typeof st.panelMidi !== 'undefined') state.panelMidi = st.panelMidi;
      if (st.midiSources) state.midi = st.midiSources;
      if (typeof st.jackTargets !== 'undefined') state.jackTargets = st.jackTargets;
      if (typeof st.jackTarget !== 'undefined') { state.jackTarget = st.jackTarget; setStatus(''); }
      if (st.audioError) setStatus('⚠ ' + st.audioError.split('\n')[0]);
      render();
    } catch (e) {}
  };

  if (document.body) build();
  else document.addEventListener('DOMContentLoaded', build);
})();
</script>
"""
