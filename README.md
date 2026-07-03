# MRT2 Linux

A Linux/NVIDIA real-time **live music instrument** built on Google's
[Magenta RealTime 2](https://github.com/magenta/magenta-realtime) (MRT2).

It brings MRT2's real-time interaction models to Linux with an NVIDIA (CUDA) GPU:

- **Jam** — play the model like an instrument (on-screen piano, computer keyboard, or MIDI).
- **Collider** — a 2D surface where you morph between text prompts in real time.
- **mrt2** — the full control panel (prompt blend + piano + all parameters).

Google ships MRT2's real-time engine for Apple Silicon only, but the model itself already
generates audio faster than real time on a modern NVIDIA GPU. This project supplies the
missing real-time **host** — audio I/O, buffering, and live control — and reuses MRT2's own
reference UIs unmodified.

## What it's based on

- **[Magenta RealTime 2](https://github.com/magenta/magenta-realtime)** — Google's open-weights
  real-time music model (JAX backend). This project imports its `magenta-rt` engine and serves
  its reference React UIs. You need **both** repos: the upstream `magenta-realtime` (engine,
  model tooling, UIs, and the Python virtualenv) and this one (the real-time host).
- The **model weights** are downloaded from Hugging Face by the upstream tooling
  ([`google/magenta-realtime-2`](https://huggingface.co/google/magenta-realtime-2)).

## Requirements

- Linux with an **NVIDIA GPU + CUDA**.
- **Python 3.12** and **JAX with CUDA** (`jax[cudaXX]` matching your CUDA version).
- **Node.js / npm** (to build the UIs).
- Optional: `JACK-Client` for routing audio into a DAW / other apps.

## Setup

```bash
# 1. Upstream engine + Python venv
git clone --recurse-submodules https://github.com/magenta/magenta-realtime.git
cd magenta-realtime
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[jax]" "jax[cuda13]"          # match your installed CUDA

# 2. Model (open weights + resources)
export MAGENTA_HOME="$HOME/models"                 # any directory you like
mrt models init
mrt checkpoints download mrt2_small.safetensors    # the real-time model
mrt checkpoints download mrt2_base.safetensors     # optional, higher quality but offline-only

# 3. This app (installed into the same venv)
git clone https://github.com/YOUR_USERNAME/mrt2-linux.git
uv pip install -e ./mrt2-linux sounddevice fastapi uvicorn websockets
# optional, for JACK routing:  uv pip install JACK-Client

# 4. Build the UIs (a Linux Vite config is provided per app)
./mrt2-linux/scripts/install-ui-configs.sh
cd magenta-realtime/examples && rm -f package-lock.json && npm install
npm install @rollup/rollup-linux-x64-gnu --no-save
for app in collider/ui jam/ui mrt2/react_ui; do
  ( cd "$app" && npx vite build --config config/vite.linux.config.ts )
done
```

## Usage

Run with the upstream venv active:

```bash
source /path/to/magenta-realtime/.venv/bin/activate
```

> The apps look for the built UIs under the upstream checkout. If yours isn't at the default
> `~/repos/magenta-realtime`, set `MAGENTA_REALTIME_DIR=/path/to/magenta-realtime`.

The first launch compiles the model (a few seconds; cached for subsequent launches). Every
mode streams `mrt2_small` in real time.

### `play` — stream a fixed prompt

```bash
python -m mrt2_linux play --prompt "deep house"
python -m mrt2_linux play --prompt "lofi hip hop, rainy night" --seconds 120
```

### `morph` — orbit a blend across several prompts

Sweeps a query point around a circle of prompts so the style continuously morphs — Collider
without the GUI (good for a hands-off generative bed).

```bash
python -m mrt2_linux morph --prompts "deep house" "ambient drone" "aggressive techno"
python -m mrt2_linux morph --prompts "jazz trio" "orchestral" --period 20 --seconds 90
```

`--period` = seconds per full orbit (slower = more gradual blends).

### `collider` — the interactive 2D app

```bash
python -m mrt2_linux collider          # native window
python -m mrt2_linux collider --web    # browser build at http://127.0.0.1:62420
```

- **Add prompts** (＋) and drag them onto the surface.
- **Drag the query** between them — the sound morphs toward whatever you're near.
- **▶ / ⏸** play/pause; **Settings** (gear) for Style/Note strength, Temperature, Top-k — all live.
- **Reset** restarts the musical context.

### `jam` — play it like an instrument

```bash
python -m mrt2_linux jam          # native window
python -m mrt2_linux jam --web    # browser build at http://127.0.0.1:62421
```

Starts paused — press ▶ or play a note to start.

- **Play notes** three ways: the on-screen piano, your **computer keyboard** (select
  *Computer Keyboard* in the MIDI dropdown; `A S D F…` = white keys, `W E T Y U` = black,
  `Z`/`X` shift octave — chords supported), or a **MIDI controller** from the dropdown.
- **Presets** — the ◀ ▶ rockers cycle curated styles, or type your own prompt; **Save** stores
  an edited prompt back to the slot.
- **Jam vs Solo** — *Jam* generates a continuous backing your held notes ride on top of; *Solo*
  is strict and instrument-like (only the pitches you hold sound).
- **Chaos** (temperature + top-k), **Volume**, **Notes**/**Style** strength, ▶/⏸, **Reset** — all live.
- **Buffer size** (footer) trades note responsiveness for dropout safety (120 / 200 / 320 ms;
  default 120). Also settable with `--latency-ms`.

### `mrt2` — the full control panel

```bash
python -m mrt2_linux mrt2          # native window
python -m mrt2_linux mrt2 --web    # browser build at http://127.0.0.1:62422
```

A superset of Collider and Jam: prompt blend (list + 2D surface), piano + computer-keyboard
MIDI, and the full parameter panel (temperature, top-k, CFG, volume, mute, bypass, drumless,
solo, buffer size, reset). Some controls that need features not yet available on Linux
(audio-prompt cloning, model management, prefill banks) render but are inert.

### Audio / MIDI I/O panel

Every windowed app has a draggable **🎚 I/O** panel that switches I/O **live**, no relaunch
(drag it anywhere; position persists per app):

- **Audio out** — System default · PulseAudio · PipeWire · any hardware output · **JACK ports**
  (`MRT2:out_L/R`, for routing into other apps).
- **Route to** (shown when *JACK ports* is selected) — the live JACK/PipeWire input clients
  (a DAW, VCV Rack, …), plus *Speakers (monitor)* and *Not routed (silent)*. Picking one wires
  `MRT2:out_*` into that client exclusively. JACK output **starts silent** — you hear it only
  once you route it.
- **MIDI in** — pick a hardware input port. A virtual **`MRT2:in`** port is always available
  (external notes + MIDI-CC → params: CC1 temperature, CC7 volume, CC71 cfg-notes, CC74 cfg-style).

Equivalent CLI flags on every subcommand: `--audio-out <default|pulse|pipewire|NAME|jack>`,
`--midi-in <port>`, `--jack`, `--connect NAME`, `--no-monitor`.

```bash
python -m mrt2_linux mrt2 --audio-out pulse                  # start on a PulseAudio device
python -m mrt2_linux play --jack --prompt "driving techno"   # headless: MRT2:out_L/out_R live
```

> **Routing into another app (DAW / VCV Rack / etc.):** select **Audio out → JACK ports**, then
> **Route to → \<that app\>**. JACK and PulseAudio share one graph under PipeWire, so this works
> even for an app running on the PulseAudio driver. If a target app's own JACK output misbehaves
> under PipeWire (some do), run that app on **PulseAudio** and use **Route to** (or `pw-link`) to
> feed MRT2 into its input.

### Options

| Option | Applies to | Meaning |
|---|---|---|
| `--audio-out ID` | all | initial output: `default` / `pulse` / `pipewire` / device name / `jack` |
| `--midi-in PORT` | collider, jam, mrt2 | open a hardware MIDI input at launch (index or name) |
| `--jack` | all | expose audio as named JACK ports + `MRT2:in` MIDI (auto-runs under `pw-jack`) |
| `--connect NAME` | all | with `--jack`: auto-wire `MRT2:out_*` into a matching JACK client at launch |
| `--no-monitor` | all | with `--jack`: don't also connect to the speakers |
| `--seconds N` | play, morph | run for N seconds (default 60) |
| `--prompt` / `--prompts` | play / morph | the text prompt(s) |
| `--period N` | morph | seconds per orbit |
| `--model mrt2_small\|mrt2_base` | all | base is higher quality but **offline-only** |
| `--volume-db N` | play, morph | output gain in dB (0 = unity) |
| `--device <name\|index>` | play, morph | choose an audio output device |
| `--headless` | play, morph | no audio device (software clock only) |
| `--web` | collider, jam, mrt2 | serve the browser build instead of the native window |
| `--host` / `--port` | collider, jam, mrt2 | bind address (with `--web`) |
| `--latency-ms N` | jam, mrt2 | playback latency / note responsiveness (default 120) |

### Prompting tips

Free-text genre/mood/instrument descriptions work best — e.g. *"deep house, warm analog bass"*,
*"ambient drone, cinematic"*, *"aggressive techno, distorted kick"*. Higher **Style Strength**
locks tighter to the prompt; lower lets the model wander.

### Troubleshooting

- **No sound (but it says streaming, 0 underruns):** the default output is wrong. List devices
  and pass one, or pick it in the I/O panel:
  ```bash
  python -c "import sounddevice as sd; print(sd.query_devices())"
  python -m mrt2_linux play --prompt "deep house" --device 0
  ```
- **`JAX falling back to cpu`:** the CUDA jaxlib isn't active — reinstall `jax[cudaXX]` and check
  `python -c "import jax; print(jax.devices())"` shows a `CudaDevice`.
- **`CUDA_ERROR_OUT_OF_MEMORY`:** another process is holding the GPU; free it first.
- **The UI isn't built:** run the build step above.
- **Port already in use:** pass `--port <n>`.

## Third-party notices

This is a wrapper around Google's Magenta RealTime 2. It bundles / relies on:

- **Magenta RealTime 2** — used via the [upstream repo](https://github.com/magenta/magenta-realtime)
  (code Apache 2.0; not redistributed here). The **model weights** you download are licensed
  **CC-BY 4.0** ([model card](https://huggingface.co/google/magenta-realtime-2)) — their use and
  attribution are governed by that license.
- **Material Symbols / Material Icons** fonts — bundled under `ui/mrt2/fonts/` (© Google, Apache 2.0;
  see [`ui/mrt2/fonts/LICENSE`](ui/mrt2/fonts/LICENSE)).

You are solely responsible for content you generate with the model.
