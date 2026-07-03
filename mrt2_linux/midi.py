"""MIDI input for the Jam / mrt2 apps (Phase 4; D2 adds the virtual port + CC).

Wraps python-rtmidi: enumerates input ports, opens one, and translates note
on/off into `runner.note_on` / `note_off`. The rtmidi callback runs on its own
native thread; the runner's note setters only toggle a bytearray + counter
(atomic enough under the GIL), so they're safe to call from there.

Endpoint convention matches the reference `MidiSelector`: endpoint 0 is reserved
by the UI for "Computer Keyboard", so physical ports are exposed as
``endpoint = port_index + 1``.

D2: also opens an always-on **virtual** input port named ``MRT2`` so a DAW,
controller, or **VCV Rack** (`CV-MIDI` module) can connect *to* the instrument and
drive its notes — and **Control-Change** messages on that path map to params
(VCV CV / LFOs → temperature/volume/CFG). Under PipeWire the ALSA-seq virtual port
is bridged into the graph, so it's reachable from JACK/ALSA hosts alike.
"""
import rtmidi

NOTE_ON = 0x90
NOTE_OFF = 0x80
CONTROL_CHANGE = 0xB0

# MIDI-CC -> param: cc number -> (runner setter name, value_lo, value_hi). The raw
# 0..127 CC is scaled into [lo, hi]. Standard-ish assignments (mod wheel, channel
# volume, sound-controller CCs) so a generic controller / VCV CV-MIDI just works.
CC_PARAMS = {
    1:  ("set_temperature", 0.5, 2.0),    # mod wheel
    7:  ("set_volume_db", -40.0, 6.0),    # channel volume
    71: ("set_cfg_notes", 0.0, 8.0),      # "resonance" -> note guidance
    74: ("set_cfg_musiccoca", 0.0, 8.0),  # "brightness" -> style guidance
}


class MidiSource:
    def __init__(self, runner, virtual_name: str = "MRT2"):
        self.runner = runner
        self._in = rtmidi.MidiIn()
        self.open_port = None        # currently open hardware port index, or None
        # Always-on virtual input so external hosts (DAW / VCV CV-MIDI / controller)
        # can connect TO us and drive notes + params. Separate MidiIn so it coexists
        # with a user-selected hardware port.
        self._virtual = None
        try:
            v = rtmidi.MidiIn(name=virtual_name)   # client name -> port shows as MRT2:in
            v.open_virtual_port("in")
            v.ignore_types(sysex=True, timing=True, active_sense=True)
            v.set_callback(self._on_message)
            self._virtual = v
        except Exception:
            pass   # some backends don't support virtual ports; hardware ports still work

    def list_ports(self):
        """[{name, endpoint, connected}] for the UI's MidiSelector."""
        return [{"name": name, "endpoint": i + 1, "connected": i == self.open_port}
                for i, name in enumerate(self._in.get_ports())]

    def open(self, endpoint: int):
        """Open the physical port for `endpoint` (= port_index + 1). Closes any
        previously open port first. endpoint <= 0 (computer keyboard) -> just close."""
        self.close()
        if endpoint <= 0:
            return
        idx = endpoint - 1
        ports = self._in.get_ports()
        if 0 <= idx < len(ports):
            self._in.open_port(idx)
            self._in.set_callback(self._on_message)
            self.open_port = idx

    def open_named(self, spec: str):
        """Open a hardware port by `--midi-in` spec: a port index (0-based) or a
        case-insensitive substring of the port name. No match -> left closed (the
        always-on virtual `MRT2:in` still works)."""
        ports = self._in.get_ports()
        if spec.isdigit():
            self.open(int(spec) + 1)   # endpoint = index + 1
            return
        for i, name in enumerate(ports):
            if spec.lower() in name.lower():
                self.open(i + 1)
                return
        print(f"  MIDI: no input port matching {spec!r} "
              f"(have: {ports or 'none'}); virtual MRT2:in still open.", flush=True)

    def close(self):
        if self.open_port is not None:
            try:
                self._in.cancel_callback()
                self._in.close_port()
            except Exception:
                pass
            self.open_port = None

    def _on_message(self, event, _data=None):
        msg, _dt = event
        if len(msg) < 2:
            return
        status, d1 = msg[0] & 0xF0, msg[1]
        d2 = msg[2] if len(msg) > 2 else 0
        if status == NOTE_ON and d2 > 0:
            self.runner.note_on(d1)
        elif status == NOTE_OFF or (status == NOTE_ON and d2 == 0):
            self.runner.note_off(d1)
        elif status == CONTROL_CHANGE:
            self._apply_cc(d1, d2)

    def _apply_cc(self, cc: int, value: int):
        spec = CC_PARAMS.get(cc)
        if spec is None:
            return
        setter, lo, hi = spec
        scaled = lo + (hi - lo) * (value / 127.0)
        getattr(self.runner, setter)(scaled)

    def shutdown(self):
        self.close()
        for port in (self._virtual, self._in):
            try:
                if port is not None:
                    port.close_port()
                    port.delete()
            except Exception:
                pass
