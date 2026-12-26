"""MultiGPU placement adapters for ComfyUI-Impact-Pack and ComfyUI-Impact-Subpack."""

import inspect
from contextlib import ExitStack, contextmanager
from functools import wraps
from threading import RLock
from types import MethodType
from typing import Any

import nodes
import torch

from ..distorch.compatibility import plan_socket_input, resolve_plan_role
from ..runtime.devices import get_device_list
from ..runtime.routing import route_output
from ._onnx import onnx_device_scope

_impact_lock = RLock()


class _DeviceMMProxy:
    """Route provider-local comfy.model_management.get_torch_device() without patching core."""

    def __init__(self, base_mm: Any, target_device: torch.device):
        self._base_mm = base_mm
        self._target_device = target_device

    def get_torch_device(self) -> torch.device:
        return self._target_device

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_mm, name)


class _ComfyModuleProxy:
    """Expose a module-local comfy namespace with an overridden model_management."""

    def __init__(self, base_comfy: Any, target_device: torch.device):
        self._base_comfy = base_comfy
        self.model_management = _DeviceMMProxy(base_comfy.model_management, target_device)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_comfy, name)


class _PlacedCallableModel:
    """Pin Ultralytics YOLO inference calls to a chosen target device per detector instance."""

    def __init__(self, model: Any, target_device: str):
        self._model = model
        self._target_device = str(target_device)

    def __call__(self, *args, **kwargs):
        from .. import multigpu_runtime_device_guard

        call_kwargs = dict(kwargs)
        if not call_kwargs.get("device"):
            call_kwargs["device"] = self._target_device
        with multigpu_runtime_device_guard(self._target_device, reason="ultralytics_predict"):
            return self._model(*args, **call_kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _default_device() -> tuple[list[str], str]:
    devices = get_device_list()
    return devices, (devices[1] if len(devices) > 1 else devices[0])


def _with_optional_device(schema: dict[str, Any]) -> dict[str, Any]:
    updated = schema.copy()
    devices, default_dev = _default_device()
    optional = updated.get("optional", {}).copy()
    optional["device"] = (
        devices,
        {
            "default": default_dev,
            "tooltip": "Target device for model loading and detection inference.",
        },
    )
    optional["plan"] = plan_socket_input()
    updated["optional"] = optional
    return updated


def _impact_modules(provider_cls: Any) -> tuple[Any, ...]:
    provider_mod = inspect.getmodule(provider_cls)
    if provider_mod is None:
        return ()
    modules = [provider_mod]
    core_mod = getattr(provider_mod, "core", None)
    if inspect.ismodule(core_mod) and core_mod not in modules:
        modules.append(core_mod)
    return tuple(modules)


@contextmanager
def _impact_device_scope(provider_cls: Any, target_device: str, *, reason: str = "impact"):
    from .. import multigpu_runtime_device_guard

    resolved_torch_device = torch.device(target_device)
    with ExitStack() as stack:
        stack.enter_context(_impact_lock)
        stack.enter_context(multigpu_runtime_device_guard(target_device, reason=reason))
        for mod in _impact_modules(provider_cls):
            mod_comfy = getattr(mod, "comfy", None)
            if mod_comfy is not None and hasattr(mod_comfy, "model_management"):
                stack.callback(setattr, mod, "comfy", mod_comfy)
                setattr(mod, "comfy", _ComfyModuleProxy(mod_comfy, resolved_torch_device))
            mod_mm = getattr(mod, "mm", None)
            if mod_mm is not None and callable(getattr(mod_mm, "get_torch_device", None)):
                stack.callback(setattr, mod, "mm", mod_mm)
                setattr(mod, "mm", _DeviceMMProxy(mod_mm, resolved_torch_device))
        yield resolved_torch_device


def _bind_scoped_methods(obj: Any, method_names: tuple[str, ...], scope_factory):
    for method_name in method_names:
        current_fn = getattr(type(obj), method_name, None)
        if not callable(current_fn):
            continue

        def _make_bound(fn, label):
            @wraps(fn)
            def _wrapped(self, *args, **kwargs):
                with scope_factory(label):
                    return fn(self, *args, **kwargs)

            return _wrapped

        setattr(obj, method_name, MethodType(_make_bound(current_fn, method_name), obj))


class UltralyticsDetectorProviderMultiGPU:
    """Delegate YOLO bbox/segm loading to Impact Subpack and pin inference to selected device."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["UltralyticsDetectorProvider"]

    @classmethod
    def INPUT_TYPES(cls):
        return _with_optional_device(cls._provider().INPUT_TYPES())

    RETURN_TYPES = ("BBOX_DETECTOR", "SEGM_DETECTOR")
    FUNCTION = "doit"
    CATEGORY = "multigpu/ecosystem/impact"
    PLAN_ROLE = "aux"
    TITLE = "UltralyticsDetectorProvider (MultiGPU)"

    def doit(self, *args, device=None, plan=None, **kwargs):
        from .. import cuda_device_guard

        if plan is not None:
            device = resolve_plan_role(plan, "aux", device=device)[0]
        _, default_dev = _default_device()
        target = str(device or default_dev)
        provider_cls = self._provider()
        fn_name = getattr(provider_cls, "FUNCTION", "doit")
        with cuda_device_guard(target, reason="UltralyticsDetectorProvider"):
            outputs = getattr(provider_cls(), fn_name)(*args, **kwargs)

        placed: list[Any] = []
        for det in outputs:
            bbox_model = getattr(det, "bbox_model", None)
            if bbox_model is not None and not isinstance(bbox_model, _PlacedCallableModel):
                det.bbox_model = _PlacedCallableModel(bbox_model, target)
            placed.append(det)
        return tuple(placed)


class SAMLoaderMultiGPU:
    """Delegate SAM / SAM2 / SAM3 / ESAM loading to Impact Pack with explicit GPU/CPU placement."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["SAMLoader"]

    @classmethod
    def INPUT_TYPES(cls):
        return _with_optional_device(cls._provider().INPUT_TYPES())

    RETURN_TYPES = ("SAM_MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "multigpu/ecosystem/impact"
    PLAN_ROLE = "aux"
    TITLE = "SAMLoader (MultiGPU)"

    def load_model(self, model_name, device_mode="AUTO", device=None, plan=None, *args, **kwargs):
        if plan is not None:
            device = resolve_plan_role(plan, "aux", device=device)[0]
        _, default_dev = _default_device()
        target = str(device or default_dev)
        effective_mode = "CPU" if target == "cpu" else device_mode
        provider_cls = self._provider()
        fn_name = getattr(provider_cls, "FUNCTION", "load_model")

        with _impact_device_scope(provider_cls, target, reason="SAMLoader"):
            (sam,) = getattr(provider_cls(), fn_name)(model_name, effective_mode, *args, **kwargs)

        scope_factory = lambda label: _impact_device_scope(
            provider_cls, target, reason=f"SAM.{label}"
        )

        # SAM3 wraps a real ComfyUI ModelPatcher on sam.model.
        inner_patcher = getattr(sam, "model", None)
        if inner_patcher is not None and callable(
            getattr(inner_patcher, "add_callback_with_key", None)
        ):
            sam.model = route_output(inner_patcher, target)
            _bind_scoped_methods(
                sam, ("prepare_device", "predict", "predict_video_segs"), scope_factory
            )
            return (sam,)

        # SAM2Wrapper manages image_predictor / video_predictor directly on sam.
        if hasattr(sam, "prepare_image_device") or hasattr(sam, "predict_video_segs"):
            _bind_scoped_methods(
                sam,
                (
                    "build",
                    "prepare_device",
                    "prepare_image_device",
                    "prepare_video_device",
                    "predict",
                    "predict_video_segs",
                ),
                scope_factory,
            )
            return (sam,)

        # Classic SAM / ESAM attaches a SAMWrapper on sam.sam_wrapper.
        wrapper = getattr(sam, "sam_wrapper", None)
        if wrapper is not None:
            _bind_scoped_methods(wrapper, ("prepare_device", "predict"), scope_factory)
        return (sam,)


class ONNXDetectorProviderMultiGPU:
    """Delegate ONNX bbox detector loading to Impact Pack with GPU device_id placement."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["ONNXDetectorProvider"]

    @classmethod
    def INPUT_TYPES(cls):
        return _with_optional_device(cls._provider().INPUT_TYPES())

    RETURN_TYPES = ("BBOX_DETECTOR",)
    FUNCTION = "load_onnx"
    CATEGORY = "multigpu/ecosystem/impact"
    PLAN_ROLE = "aux"
    TITLE = "ONNXDetectorProvider (MultiGPU)"

    def load_onnx(self, *args, device=None, plan=None, **kwargs):
        if plan is not None:
            device = resolve_plan_role(plan, "aux", device=device)[0]
        _, default_dev = _default_device()
        target = str(device or default_dev)
        provider_cls = self._provider()
        fn_name = getattr(provider_cls, "FUNCTION", "load_onnx")
        (detector,) = getattr(provider_cls(), fn_name)(*args, **kwargs)
        _bind_scoped_methods(
            detector,
            ("detect", "detect_combined"),
            lambda label: onnx_device_scope(target, reason=f"ONNXDetector.{label}"),
        )
        return (detector,)


def load_impact_pack_nodes():
    return {
        "SAMLoaderMultiGPU": SAMLoaderMultiGPU,
        "ONNXDetectorProviderMultiGPU": ONNXDetectorProviderMultiGPU,
    }


def load_impact_subpack_nodes():
    return {
        "UltralyticsDetectorProviderMultiGPU": UltralyticsDetectorProviderMultiGPU,
    }
