"""Shared constants and JAX compile-cache setup for MRT2 Live.

The audio format is fixed by the model: SpectroStream emits 1920 stereo samples
per 40 ms frame at 48 kHz (25 frames/s).
"""
import os
import pathlib

SAMPLE_RATE = 48000
FRAME_SAMPLES = 1920       # samples per 40 ms model frame
FPS = 25                   # frames per second (1 / 0.04)
CHANNELS = 2
DEFAULT_MODEL = "mrt2_small"
COMPILE_CACHE_DIR = os.path.expanduser("~/.cache/mrt2-linux/jax")

# Where the upstream `magenta-realtime` checkout lives (its `examples/*/ui/dist`
# hold the built reference UIs we serve). Override with $MAGENTA_REALTIME_DIR if you
# cloned it elsewhere than the default.
MAGENTA_REALTIME_DIR = pathlib.Path(
    os.environ.get("MAGENTA_REALTIME_DIR", "~/repos/magenta-realtime")).expanduser()


def ui_dist(app_subpath: str) -> pathlib.Path:
    """`index.html` of a built reference UI, e.g. ``ui_dist("jam/ui")``.
    Set $MAGENTA_REALTIME_DIR to point at your magenta-realtime checkout."""
    return MAGENTA_REALTIME_DIR / "examples" / app_subpath / "dist" / "index.html"


def enable_compile_cache() -> str:
    """Enable JAX's persistent compilation cache. Call BEFORE the first compile.

    Cuts warm startup from a cold ~10.8 s compile to ~3.7 s (Phase 0 A6), so the
    launch never hits the multi-minute XLA wall the ``.mlxfn`` path avoids.
    Returns the cache directory.
    """
    import jax
    os.makedirs(COMPILE_CACHE_DIR, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", COMPILE_CACHE_DIR)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    return COMPILE_CACHE_DIR
