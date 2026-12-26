"""Device routing belongs to returned models, never to core classes."""

import weakref
from contextlib import nullcontext
from functools import wraps
from types import MethodType
from typing import Any

import torch

from ..distorch.compatibility import is_pristine_patcher, static_patcher

_CODEC_METHODS = (
    "encode_from_tokens_scheduled",
    "encode_from_tokens",
    "encode",
    "decode",
    "encode_tiled",
    "decode_tiled",
    "decode_tiled_3d",
    "encode_image",
    "encode_audio",
    "generate_abc",
    "resample_latent",
    "infer",
)


def _guard_codec(codec, runtime_guard, allocation_guard=None):
    if getattr(codec, "_mgpu_routed", False):
        return
    use_vae_device = not hasattr(codec, "encode_from_tokens") and (
        hasattr(codec, "first_stage_model") or not hasattr(codec, "patcher")
    )

    def guarded(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            patcher: Any = getattr(self, "patcher", None)
            target = self.device if use_vae_device or patcher is None else patcher.load_device
            scope = (
                allocation_guard(patcher)
                if allocation_guard is not None and patcher is not None
                else nullcontext()
            )
            with runtime_guard(target, reason=method.__name__), scope:
                return method(self, *args, **kwargs)

        return call

    for name in _CODEC_METHODS:
        fn = getattr(type(codec), name, None)
        if callable(fn):
            setattr(codec, name, MethodType(guarded(fn), codec))
    clone = getattr(type(codec), "clone", None)
    if callable(clone):

        def clone_routed(self, *args, **kwargs):
            result = clone(self, *args, **kwargs)
            _guard_codec(result, runtime_guard, allocation_guard)
            return result

        codec.clone = MethodType(clone_routed, codec)
    codec._mgpu_routed = True


def _translate_tensors(data, source: torch.device, dest: torch.device):
    if isinstance(data, torch.Tensor):
        if data.device == source:
            return data.to(dest), True
        return data, False
    if isinstance(data, tuple):
        items = []
        moved = False
        for item in data:
            converted, item_moved = _translate_tensors(item, source, dest)
            items.append(converted)
            moved = moved or item_moved
        return (tuple(items), True) if moved else (data, False)
    if isinstance(data, list):
        items = []
        moved = False
        for item in data:
            converted, item_moved = _translate_tensors(item, source, dest)
            items.append(converted)
            moved = moved or item_moved
        return (items, True) if moved else (data, False)
    if isinstance(data, dict):
        updated = {}
        moved = False
        for key, item in data.items():
            converted, item_moved = _translate_tensors(item, source, dest)
            updated[key] = converted
            moved = moved or item_moved
        return (updated, True) if moved else (data, False)
    return data, False


def _weak_or_direct_ref(obj):
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


def _guard_direct_model(patcher):
    """Route direct-call specialty patchers whose consumers bypass OUTER_SAMPLE."""
    model = getattr(patcher, "model", None)
    if model is None:
        return
    if callable(getattr(model, "run_inference", None)):
        target_obj = model
        method_name = "run_inference"
    elif getattr(model, "diffusion_model", None) is not None and callable(
        getattr(model.diffusion_model, "forward", None)
    ):
        target_obj = model.diffusion_model
        method_name = "forward"
    elif callable(getattr(model, "forward", None)):
        target_obj = model
        method_name = "forward"
    else:
        return

    target_obj._mgpu_active_patcher = _weak_or_direct_ref(patcher)
    add_callback = getattr(patcher, "add_callback_with_key", None)
    if callable(add_callback):
        from comfy.patcher_extension import CallbacksMP

        get_callbacks = getattr(patcher, "get_callbacks", None)
        existing = (
            get_callbacks(CallbacksMP.ON_LOAD, "multigpu.direct_model")
            if callable(get_callbacks)
            else ()
        )
        if not existing:
            target_ref = _weak_or_direct_ref(target_obj)

            def on_load(loaded_patcher, *_args, **_kwargs):
                obj = target_ref()
                if obj is not None:
                    obj._mgpu_active_patcher = _weak_or_direct_ref(loaded_patcher)

            add_callback(CallbacksMP.ON_LOAD, "multigpu.direct_model", on_load)

    if getattr(target_obj, "_mgpu_direct_routed", False):
        return

    original = getattr(type(target_obj), method_name, None)
    if not callable(original):
        return

    @wraps(original)
    def call(self, *args, **kwargs):
        import comfy.model_management as mm

        from .. import multigpu_runtime_device_guard
        from ..distorch.donor_memory import allocation_scope

        active_ref = getattr(self, "_mgpu_active_patcher", None)
        active: Any = active_ref() if callable(active_ref) else None
        if active is None:
            return original(self, *args, **kwargs)

        load_device = torch.device(active.load_device)
        caller_device = torch.device(mm.get_torch_device())
        translated = False
        if caller_device != load_device:
            args, moved_args = _translate_tensors(args, caller_device, load_device)
            kwargs, moved_kwargs = _translate_tensors(kwargs, caller_device, load_device)
            translated = moved_args or moved_kwargs

        with (
            multigpu_runtime_device_guard(load_device, reason=method_name),
            allocation_scope(active),
        ):
            out = original(self, *args, **kwargs)

        if translated:
            out, _ = _translate_tensors(out, load_device, caller_device)
        return out

    setattr(target_obj, method_name, MethodType(call, target_obj))
    target_obj._mgpu_direct_routed = True


def _sample_on_device(executor, *args, **kwargs):
    from .. import multigpu_runtime_device_guard
    from ..distorch.donor_memory import allocation_scope

    patcher = executor.class_obj.model_patcher
    device = patcher.load_device
    with multigpu_runtime_device_guard(device, reason="outer_sample"), allocation_scope(patcher):
        return executor(*args, **kwargs)


def route_output(value, target=None, offload=None, *, direct_model=False):
    from comfy.patcher_extension import WrappersMP

    from .. import _aimdo_device_ready, multigpu_runtime_device_guard
    from .dynamic_traversal import bind_deep_graph

    original = patcher = getattr(value, "patcher", value)
    was_dynamic = bool(callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic())
    pristine = is_pristine_patcher(value, original)
    device = torch.device(target) if target and target != "default" else patcher.load_device
    if was_dynamic and (
        device.type == "cpu" or (device.type == "cuda" and not _aimdo_device_ready(device))
    ):
        patcher = static_patcher(value, patcher)
    if device != patcher.load_device:
        if device.type == "cpu":
            patcher.load_device = device
            patcher.offload_device = device
            inner_model: Any = getattr(patcher, "model", None)
            if (
                inner_model is not None
                and callable(getattr(inner_model, "extract_features", None))
                and callable(getattr(patcher, "model_dtype", None))
                and patcher.model_dtype() == torch.float16
                and callable(getattr(inner_model, "to", None))
            ):
                inner_model.to(torch.float32)
        elif pristine or is_pristine_patcher(value, patcher):
            patcher.load_device = device
            if hasattr(patcher, "register_load_device"):
                patcher.register_load_device(device)
        elif getattr(patcher, "cached_patcher_init", None) is not None and callable(
            getattr(patcher, "deepclone_multigpu", None)
        ):
            patcher = patcher.deepclone_multigpu(new_load_device=device)
            if hasattr(patcher, "register_load_device"):
                patcher.register_load_device(device)
        else:
            if (
                callable(getattr(patcher, "detach", None))
                and callable(getattr(patcher, "loaded_size", None))
                and patcher.loaded_size()
            ):
                patcher.detach(unpatch_all=True)
            patcher.load_device = device
            if hasattr(patcher, "register_load_device"):
                patcher.register_load_device(device)
    if offload is not None:
        patcher.offload_device = torch.device(offload)
    if original is value:
        value = patcher
    else:
        value.patcher = patcher
        if getattr(patcher, "model", None) is not getattr(original, "model", None):
            for attr in ("first_stage_model", "cond_stage_model", "model"):
                if getattr(value, attr, None) is original.model:
                    setattr(value, attr, patcher.model)
        if hasattr(value, "load_device"):
            value.load_device = device
        if (
            device.type == "cpu"
            and isinstance(getattr(value, "dtype", None), torch.dtype)
            and (hasattr(value, "infer") or hasattr(value, "encode_image"))
        ):
            value.dtype = torch.float32
        if hasattr(value, "first_stage_model"):
            prev_vae_device = getattr(value, "device", None)
            value.device = device
            first_stage = getattr(value, "first_stage_model", None)
            current_vae_dtype = getattr(value, "vae_dtype", None)
            vae_dtype_changed = False
            if (
                isinstance(current_vae_dtype, torch.dtype)
                and prev_vae_device is not None
                and torch.device(prev_vae_device) != device
            ):
                import comfy.model_management as mm

                vae_dtype_fn = getattr(mm, "vae_dtype", None)
                if callable(vae_dtype_fn):
                    working = getattr(value, "working_dtypes", [torch.float32])
                    if current_vae_dtype == vae_dtype_fn(torch.device(prev_vae_device), working):
                        new_vae_dtype = vae_dtype_fn(device, working)
                        if (
                            isinstance(new_vae_dtype, torch.dtype)
                            and new_vae_dtype != current_vae_dtype
                        ):
                            value.vae_dtype = new_vae_dtype
                            current_vae_dtype = new_vae_dtype
                            vae_dtype_changed = True
            is_now_dynamic = bool(
                callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic()
            )
            if (
                first_stage is not None
                and isinstance(current_vae_dtype, torch.dtype)
                and not is_now_dynamic
                and (was_dynamic or vae_dtype_changed)
                and callable(getattr(first_stage, "to", None))
            ):
                first_stage.to(current_vae_dtype)

    bind_deep_graph(patcher)
    if direct_model and value is patcher:
        _guard_direct_model(patcher)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        if value is patcher:
            if not patcher.get_wrappers(WrappersMP.OUTER_SAMPLE, "multigpu.device"):
                patcher.add_wrapper_with_key(
                    WrappersMP.OUTER_SAMPLE, "multigpu.device", _sample_on_device
                )
        elif any(hasattr(value, name) for name in _CODEC_METHODS):
            from ..distorch.donor_memory import allocation_scope

            _guard_codec(value, multigpu_runtime_device_guard, allocation_scope)
    return value
