"""MRT2 Live — a Linux/NVIDIA real-time host for Magenta RealTime 2 (JAX backend)."""
import os as _os

# Set BEFORE jax/XLA import. Allocate GPU memory on demand (no giant upfront probe
# that spams CUDA_ERROR_OUT_OF_MEMORY when other apps share the card) and cap usage
# so a live small model coexists with other GPU work. Quiet TF/TFLite info logs.
_os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# MRT2 model assets live under ~/models (moved out of the default ~/Documents/Magenta).
# magenta_rt.paths reads MAGENTA_HOME and appends /magenta-rt-v2.
_os.environ.setdefault("MAGENTA_HOME", _os.path.expanduser("~/models"))

from .runner import JaxRealtimeRunner

__all__ = ["JaxRealtimeRunner"]
