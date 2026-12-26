"""Scoped ONNX Runtime and InsightFace device-placement helpers."""

import inspect
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from threading import RLock
from typing import Any

_onnx_lock = RLock()


def build_onnx_providers(
    target_device: str, available: list[str] | tuple[str, ...] | None = None
) -> list[Any]:
    """Build an onnxruntime providers list pinned to target_device ('cpu' or 'cuda:N')."""
    target = str(target_device or "cpu").strip().lower()
    if target == "cpu":
        return ["CPUExecutionProvider"]
    if target.startswith("cuda"):
        parts = target.split(":", 1)
        gpu_index = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        if available is None or "CUDAExecutionProvider" in available:
            return [
                ("CUDAExecutionProvider", {"device_id": gpu_index}),
                "CPUExecutionProvider",
            ]
    return ["CPUExecutionProvider"]


@contextmanager
def onnx_device_scope(target_device: str, *, reason: str = "onnx"):
    """Route onnxruntime.InferenceSession and InsightFace FaceAnalysis.prepare to target_device."""
    from .. import cuda_device_guard

    target = str(target_device or "cpu").strip().lower()
    gpu_index = (
        int(target.split(":", 1)[1])
        if target.startswith("cuda:") and target.split(":", 1)[1].isdigit()
        else (0 if target == "cuda" else -1)
    )

    with ExitStack() as stack:
        stack.enter_context(_onnx_lock)
        if gpu_index >= 0:
            stack.enter_context(cuda_device_guard(f"cuda:{gpu_index}", reason=reason))

        ort_mod: Any = sys.modules.get("onnxruntime")
        if ort_mod is None:
            try:
                import onnxruntime as ort_imported

                ort_mod = ort_imported
            except ImportError:
                ort_mod = None

        if ort_mod is not None and callable(getattr(ort_mod, "InferenceSession", None)):
            orig_session = ort_mod.InferenceSession
            get_avail: Callable[..., Any] | None = getattr(ort_mod, "get_available_providers", None)
            avail = list(get_avail()) if get_avail is not None else None
            pinned_providers = build_onnx_providers(target, avail)

            def _placed_session(*args, **kwargs):
                kwargs = dict(kwargs)
                kwargs["providers"] = list(pinned_providers)
                return orig_session(*args, **kwargs)

            stack.callback(setattr, ort_mod, "InferenceSession", orig_session)
            setattr(ort_mod, "InferenceSession", _placed_session)

        insight_app: Any = sys.modules.get("insightface.app")
        face_cls = getattr(insight_app, "FaceAnalysis", None) if insight_app is not None else None
        if face_cls is not None and callable(getattr(face_cls, "prepare", None)):
            orig_prepare = face_cls.prepare
            try:
                params = inspect.signature(orig_prepare).parameters
                supports_ctx = "ctx_id" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                supports_ctx = True

            if supports_ctx:

                def _placed_prepare(self, *args, **kwargs):
                    kwargs = dict(kwargs)
                    kwargs["ctx_id"] = gpu_index
                    return orig_prepare(self, *args, **kwargs)

                stack.callback(setattr, face_cls, "prepare", orig_prepare)
                setattr(face_cls, "prepare", _placed_prepare)

        yield
