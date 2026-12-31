"""Create native ONNX Runtime sessions on Cambricon MLUs."""

from pathlib import Path
from threading import Lock

import onnxruntime as ort

from ._session import EP, session_options as _session_options

__all__ = ["InferenceSession", "register", "session_options"]
_library = Path(__file__).resolve().parent / "lib" / "libonnxruntime_ep_cambricon.so"
_lock = Lock()
_registered = False


def register():
    """Register the bundled provider once per process, on first use."""
    global _registered
    with _lock:
        if not _registered:
            ort.register_execution_provider_library(EP, str(_library))
            _registered = True


def session_options(device_id=0, fallback="strict"):
    """Select one CNRT device. Use fallback='allow' to permit CPU nodes."""
    register()
    return _session_options(device_id, fallback)


def InferenceSession(model, device_id=0, fallback="strict"):
    """Load an ONNX path or serialized model and return an ort.InferenceSession."""
    options = session_options(device_id, fallback)
    session = ort.InferenceSession(model, sess_options=options)
    if fallback == "strict":
        # ORT's Python wrapper can also retry the entire run on CPU after an EP failure.
        session.disable_fallback()
    return session
