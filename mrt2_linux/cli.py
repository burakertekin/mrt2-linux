"""`python -m mrt2_linux play` — minimal headless driver for the runner."""
import argparse
import time


def play(args):
    from .audio import JackSink, NullSink, SounddeviceSink, make_sink
    from .runner import JaxRealtimeRunner

    targets = args.connect.split(",") if args.connect else None
    if args.headless:
        sink = NullSink()
    elif args.jack or targets:
        sink = JackSink(monitor=not args.no_monitor, connect=targets)
    elif getattr(args, "audio_out", "default") != "default":
        sink = make_sink(args.audio_out)
    else:
        sink = SounddeviceSink(device=args.device)
    print(f"Loading {args.model} (warm cache ~4 s)…", flush=True)
    runner = JaxRealtimeRunner(model=args.model, sink=sink)
    runner.set_prompt(args.prompt)
    runner.set_volume_db(args.volume_db)

    print(f"Streaming '{args.prompt}' for {args.seconds}s "
          f"({'headless' if args.headless else 'audio out'})… Ctrl-C to stop.", flush=True)
    runner.start()
    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds:
            time.sleep(2.0)
            up = getattr(sink, "underflows", 0)
            print(f"  t={time.time()-t0:5.1f}s  frames={runner.frames_done}  "
                  f"ring_underruns={runner.underruns}  sink_underflows={up}", flush=True)
    except KeyboardInterrupt:
        print("\nstopping…", flush=True)
    finally:
        runner.stop()
    print(f"DONE  frames={runner.frames_done}  ring_underruns={runner.underruns}  "
          f"sink_underflows={getattr(sink, 'underflows', 0)}", flush=True)


def morph(args):
    """PromptSurface demo: place prompts at corners, sweep the query between them."""
    import math
    from .audio import NullSink, SounddeviceSink
    from .runner import JaxRealtimeRunner

    prompts = args.prompts or ["deep house", "ambient drone", "aggressive techno"]
    # place prompts evenly on a circle around the unit square
    pts = []
    for i, text in enumerate(prompts):
        a = 2 * math.pi * i / len(prompts)
        pts.append((text, 0.5 + 0.4 * math.cos(a), 0.5 + 0.4 * math.sin(a)))

    sink = NullSink() if args.headless else SounddeviceSink(device=args.device)
    print(f"Loading {args.model} (warm cache ~4 s)…", flush=True)
    runner = JaxRealtimeRunner(model=args.model, sink=sink)
    for text, x, y in pts:
        runner.add_prompt(text, x, y)
        print(f"  prompt @({x:.2f},{y:.2f}): {text}", flush=True)
    runner.set_volume_db(args.volume_db)

    print(f"Morphing across {len(prompts)} prompts for {args.seconds}s… Ctrl-C to stop.", flush=True)
    runner.start()
    t0 = time.time()
    period = max(4.0, args.period)
    try:
        while time.time() - t0 < args.seconds:
            t = time.time() - t0
            # orbit the query around the circle so it passes through each prompt
            a = 2 * math.pi * (t / period)
            qx, qy = 0.5 + 0.4 * math.cos(a), 0.5 + 0.4 * math.sin(a)
            runner.set_query(qx, qy)
            w = runner.surface.weights()
            dom = prompts[int(w.argmax())] if len(w) else "?"
            time.sleep(0.1)
            if int(t * 10) % 20 == 0:
                print(f"  t={t:5.1f}s  query=({qx:.2f},{qy:.2f})  dominant='{dom}'  "
                      f"underruns={runner.underruns}/{getattr(sink,'underflows',0)}", flush=True)
    except KeyboardInterrupt:
        print("\nstopping…", flush=True)
    finally:
        runner.stop()
    print(f"DONE  frames={runner.frames_done}  ring_underruns={runner.underruns}  "
          f"sink_underflows={getattr(sink, 'underflows', 0)}", flush=True)


def _add_jack_args(parser):
    """`--jack` routes audio out as named JACK ports (D2; auto-relaunches under
    `pw-jack`). `--no-monitor` skips the speaker auto-connect (pure routing)."""
    parser.add_argument("--jack", action="store_true",
                        help="expose audio as named JACK ports (MRT2:out_L/out_R) for "
                             "VCV Rack / a DAW / TouchDesigner; auto-runs under pw-jack")
    parser.add_argument("--no-monitor", action="store_true",
                        help="with --jack, don't also auto-connect to the speakers")
    parser.add_argument("--connect", default=None, metavar="NAME[,NAME…]",
                        help="auto-wire MRT2:out_* into the audio inputs of matching JACK "
                             "client(s), e.g. --connect VCV (implies --jack; no patchbay needed)")
    parser.add_argument("--audio-out", default="default", metavar="ID",
                        help="initial output device: default|pulse|pipewire|<device name>|jack "
                             "(see `list_output_devices`); also switchable live in the I/O panel")


def _add_midi_in_arg(parser):
    """`--midi-in` opens a hardware MIDI input port at launch (GUI apps only; the
    always-on virtual MRT2:in and live I/O-panel selection work regardless)."""
    parser.add_argument("--midi-in", default=None, metavar="PORT",
                        help="open a hardware MIDI input at launch (port index or name "
                             "substring); also selectable live in the I/O panel")


def main():
    p = argparse.ArgumentParser("mrt2_linux")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("play", help="Stream a fixed prompt in real time.")
    pl.add_argument("--prompt", default="disco funk")
    pl.add_argument("--model", default="mrt2_small")
    pl.add_argument("--seconds", type=float, default=60.0)
    pl.add_argument("--volume-db", type=float, default=0.0)
    pl.add_argument("--device", default=None, help="sounddevice output device (name or index)")
    pl.add_argument("--headless", action="store_true", help="NullSink, no audio device")
    _add_jack_args(pl)
    pl.set_defaults(func=play)

    mo = sub.add_parser("morph", help="PromptSurface demo: orbit a query across prompts.")
    mo.add_argument("--prompts", nargs="+", default=None, help="prompt texts (2-4)")
    mo.add_argument("--model", default="mrt2_small")
    mo.add_argument("--seconds", type=float, default=60.0)
    mo.add_argument("--period", type=float, default=12.0, help="seconds per full orbit")
    mo.add_argument("--volume-db", type=float, default=0.0)
    mo.add_argument("--device", default=None)
    mo.add_argument("--headless", action="store_true")
    mo.set_defaults(func=morph)

    co = sub.add_parser("collider", help="Run the Collider 2D morph UI: a native QtWebEngine "
                                         "window by default, or the browser build with --web.")
    co.add_argument("--model", default="mrt2_small")
    co.add_argument("--host", default="127.0.0.1")
    co.add_argument("--port", type=int, default=62420)
    co.add_argument("--start-muted", action="store_true")
    co.add_argument("--web", action="store_true",
                    help="serve the browser+WebSocket build instead of the native window "
                         "(CI/fallback; --host/--port apply only here)")
    _add_jack_args(co)
    _add_midi_in_arg(co)
    co.set_defaults(func=lambda a: __import__("mrt2_linux.bridge", fromlist=["serve"]).serve(
        model=a.model, host=a.host, port=a.port, start_muted=a.start_muted, native=not a.web,
        jack=a.jack, monitor=not a.no_monitor,
        connect=(a.connect.split(',') if a.connect else None),
        audio_out=a.audio_out, midi_in=a.midi_in))

    jm = sub.add_parser("jam", help="Run the Jam instrument (MIDI + presets): a native "
                                    "QtWebEngine window by default, or the browser build with --web.")
    jm.add_argument("--model", default="mrt2_small")
    jm.add_argument("--host", default="127.0.0.1")
    jm.add_argument("--port", type=int, default=62421)
    jm.add_argument("--latency-ms", type=int, default=120,
                    help="playback latency / note responsiveness (lower = snappier, "
                         "riskier for dropouts; also live-tunable via the UI buffer-size)")
    jm.add_argument("--web", action="store_true",
                    help="serve the browser+WebSocket build instead of the native window "
                         "(CI/fallback; --host/--port apply only here)")
    _add_jack_args(jm)
    _add_midi_in_arg(jm)
    jm.set_defaults(func=lambda a: __import__("mrt2_linux.jam", fromlist=["serve"]).serve(
        model=a.model, host=a.host, port=a.port, latency_ms=a.latency_ms, native=not a.web,
        jack=a.jack, monitor=not a.no_monitor,
        connect=(a.connect.split(',') if a.connect else None),
        audio_out=a.audio_out, midi_in=a.midi_in))

    m2 = sub.add_parser("mrt2", help="Run the full mrt2 control-panel app (prompts + piano + "
                                     "full param panel): native QtWebEngine window, or --web.")
    m2.add_argument("--model", default="mrt2_small")
    m2.add_argument("--host", default="127.0.0.1")
    m2.add_argument("--port", type=int, default=62422)
    m2.add_argument("--latency-ms", type=int, default=120,
                    help="playback latency / note responsiveness (default 120; also live "
                         "via the buffer-size control)")
    m2.add_argument("--web", action="store_true",
                    help="serve the browser+WebSocket build instead of the native window "
                         "(CI/fallback; --host/--port apply only here)")
    _add_jack_args(m2)
    _add_midi_in_arg(m2)
    m2.set_defaults(func=lambda a: __import__("mrt2_linux.mrt2", fromlist=["serve"]).serve(
        model=a.model, host=a.host, port=a.port, latency_ms=a.latency_ms, native=not a.web,
        jack=a.jack, monitor=not a.no_monitor,
        connect=(a.connect.split(',') if a.connect else None),
        audio_out=a.audio_out, midi_in=a.midi_in))

    args = p.parse_args()
    _reexec_under_pwjack(args)
    args.func(args)


def _reexec_under_pwjack(args):
    """`--jack` needs PipeWire's libjack (via `pw-jack`); plain libjack tries to spawn
    the absent legacy jackd. Re-exec the same command under `pw-jack` so the user
    doesn't have to — for an explicit `--jack`/`--connect`, and for every GUI app
    (collider/jam/mrt2) so the I/O panel can switch to JACK *live* mid-session. It's a
    no-op env wrap (just resolves libjack to PipeWire's shim) when JACK is unused."""
    import os
    import shutil
    import sys
    gui = getattr(args, "cmd", None) in ("collider", "jam", "mrt2")
    wants_jack = getattr(args, "jack", False) or getattr(args, "connect", None)
    if ((wants_jack or gui) and os.environ.get("MRT2_PWJACK") != "1" and shutil.which("pw-jack")):
        os.environ["MRT2_PWJACK"] = "1"
        os.execvp("pw-jack", ["pw-jack", sys.executable, "-m", "mrt2_linux", *sys.argv[1:]])


if __name__ == "__main__":
    main()
