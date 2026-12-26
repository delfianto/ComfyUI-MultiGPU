"""Device routing belongs to returned models, never to core classes."""

from functools import wraps
from types import MethodType

import torch

from .compatibility import static_patcher


def _guard_codec(codec, runtime_guard, allocation_guard=None):
    if getattr(codec, "_mgpu_routed", False):
        return
    is_clip = hasattr(codec, "encode_from_tokens")
    methods = (
        ("encode_from_tokens_scheduled", "encode_from_tokens")
        if is_clip
        else ("encode", "decode", "encode_tiled", "decode_tiled")
    )

    def guarded(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            target = self.patcher.load_device if is_clip else self.device
            from contextlib import nullcontext

            scope = allocation_guard(self.patcher) if allocation_guard else nullcontext()
            with runtime_guard(target, reason=method.__name__), scope:
                return method(self, *args, **kwargs)

        return call

    for name in methods:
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


def _sample_on_device(executor, *args, **kwargs):
    from . import multigpu_runtime_device_guard
    from .distributed_memory import allocation_scope

    patcher = executor.class_obj.model_patcher
    device = patcher.load_device
    with multigpu_runtime_device_guard(device, reason="outer_sample"), allocation_scope(patcher):
        return executor(*args, **kwargs)


def route_output(value, target=None, offload=None):
    from comfy.patcher_extension import WrappersMP

    from . import _aimdo_device_ready, multigpu_runtime_device_guard
    from .clip_dynamic_load_list_guard import bind_deep_graph

    original = patcher = getattr(value, "patcher", value)
    device = torch.device(target) if target and target != "default" else patcher.load_device
    if patcher.is_dynamic() and (
        device.type == "cpu" or (device.type == "cuda" and not _aimdo_device_ready(device))
    ):
        patcher = static_patcher(value, patcher)
    if device != patcher.load_device:
        if device.type == "cpu":
            patcher.load_device = device
            patcher.offload_device = device
        else:
            patcher = patcher.deepclone_multigpu(new_load_device=device)
            if hasattr(patcher, "register_load_device"):
                patcher.register_load_device(device)
    if offload is not None:
        patcher.offload_device = torch.device(offload)
    if original is value:
        value = patcher
    else:
        value.patcher = patcher
        for attr in ("first_stage_model", "cond_stage_model", "model"):
            if getattr(value, attr, None) is original.model:
                setattr(value, attr, patcher.model)
        if hasattr(value, "encode_image") and hasattr(value, "load_device"):
            value.load_device = device
        if hasattr(value, "first_stage_model"):
            value.device = device

    bind_deep_graph(patcher)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        if value is patcher:
            if not patcher.get_wrappers(WrappersMP.OUTER_SAMPLE, "multigpu.device"):
                patcher.add_wrapper_with_key(
                    WrappersMP.OUTER_SAMPLE, "multigpu.device", _sample_on_device
                )
        elif hasattr(value, "encode_from_tokens") or hasattr(value, "first_stage_model"):
            from .distributed_memory import allocation_scope

            _guard_codec(value, multigpu_runtime_device_guard, allocation_scope)
    return value
