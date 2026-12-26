"""MultiGPU and DisTorch2 adapters for ComfyUI-KJNodes model loaders."""

from functools import wraps
from typing import Any

import nodes
import torch

from ..distorch.compatibility import resolve_plan_role
from ..loaders.factories import (
    override_class,
    override_class_with_distorch_safetensor_v2,
)
from ..runtime.devices import get_device_list
from ..runtime.routing import route_output

_SAME_DEVICE = "same as model"


def _call_provider(provider_cls: Any, default_fn: str, *args, **kwargs):
    execute_norm = (
        getattr(provider_cls, "EXECUTE_NORMALIZED", None)
        if isinstance(provider_cls, type)
        else None
    )
    if callable(execute_norm):
        out = execute_norm(*args, **kwargs)
        out_args = getattr(out, "args", None)
        return tuple(out_args) if out_args is not None else out
    fn_name = (
        getattr(provider_cls, "FUNCTION", default_fn)
        if isinstance(provider_cls, type)
        else default_fn
    )
    return getattr(provider_cls(), fn_name)(*args, **kwargs)


class DiffusionModelLoaderKJ:
    """Lazy proxy for DiffusionModelLoaderKJ."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["DiffusionModelLoaderKJ"]

    @classmethod
    def INPUT_TYPES(cls):
        return cls._provider().INPUT_TYPES()

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch_and_load"
    CATEGORY = "KJNodes/model_loaders"
    TITLE = "Diffusion Model Loader KJ"

    def patch_and_load(self, *args, **kwargs):
        return _call_provider(self._provider(), "patch_and_load", *args, **kwargs)


class GGUFLoaderKJ:
    """Lazy proxy for V3 GGUFLoaderKJ."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["GGUFLoaderKJ"]

    @classmethod
    def INPUT_TYPES(cls):
        return cls._provider().INPUT_TYPES()

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_gguf"
    CATEGORY = "KJNodes/model_loaders"
    TITLE = "GGUFLoaderKJ"

    def load_gguf(self, *args, **kwargs):
        return _call_provider(self._provider(), "execute", *args, **kwargs)


class VAELoaderKJ:
    """Lazy proxy for VAELoaderKJ replacing binary ['main_device', 'cpu'] with full device list."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["VAELoaderKJ"]

    @classmethod
    def INPUT_TYPES(cls):
        return cls._provider().INPUT_TYPES()

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "KJNodes/vae"
    TITLE = "VAE Loader KJ"

    def load_vae(self, vae_name, weight_dtype, device=None, *args, **kwargs):
        from .. import get_current_device

        target = str(device or get_current_device())
        resolved_dev: Any = "cpu" if target == "cpu" else torch.device(target)
        return _call_provider(
            self._provider(), "load_vae", vae_name, resolved_dev, weight_dtype, *args, **kwargs
        )


class VAELoaderKJDisTorchBase(VAELoaderKJ):
    """Drop VAELoaderKJ's binary required device field so DisTorch2 exposes only compute_device."""

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES().copy()
        required = {k: v for k, v in base.get("required", {}).items() if k != "device"}
        base["required"] = required
        return base


class CheckpointLoaderKJ:
    """Lazy proxy for CheckpointLoaderKJ."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["CheckpointLoaderKJ"]

    @classmethod
    def INPUT_TYPES(cls):
        return cls._provider().INPUT_TYPES()

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "KJNodes/model_loaders"
    TITLE = "Checkpoint Loader KJ"

    def load(self, *args, **kwargs):
        return _call_provider(self._provider(), "load", *args, **kwargs)


def _with_checkpoint_component_routing(node_cls: Any, *, primary_key: str) -> Any:
    """Route CLIP and VAE outputs from CheckpointLoaderKJ alongside MODEL."""
    orig_inputs = node_cls.INPUT_TYPES
    orig_override = node_cls.override

    @classmethod
    def _extended_inputs(_cls):
        schema = orig_inputs().copy()
        choices = [_SAME_DEVICE, *get_device_list()]
        raw_optional = schema.get("optional", {})
        new_optional: dict[str, Any] = {}
        inserted = False
        for key, val in raw_optional.items():
            new_optional[key] = val
            if key == primary_key:
                new_optional["clip_device"] = (choices, {"default": _SAME_DEVICE})
                new_optional["vae_device"] = (choices, {"default": _SAME_DEVICE})
                inserted = True
        if not inserted:
            new_optional["clip_device"] = (choices, {"default": _SAME_DEVICE})
            new_optional["vae_device"] = (choices, {"default": _SAME_DEVICE})
        schema["optional"] = new_optional
        return schema

    @wraps(orig_override)
    def _routed_override(self, *args, clip_device=_SAME_DEVICE, vae_device=_SAME_DEVICE, **kwargs):
        devices = get_device_list()
        default_dev = devices[1] if len(devices) > 1 else devices[0]
        plan = kwargs.get("plan")
        primary_target = str(kwargs.get(primary_key) or default_dev)
        if plan is not None:
            primary_target = str(resolve_plan_role(plan, "unet", device=primary_target)[0])
        out = orig_override(self, *args, **kwargs)
        if not isinstance(out, (tuple, list)) or len(out) < 3:
            return out
        model, clip, vae, *rest = out
        resolved_clip = primary_target if clip_device in (None, _SAME_DEVICE) else str(clip_device)
        resolved_vae = primary_target if vae_device in (None, _SAME_DEVICE) else str(vae_device)
        if plan is not None:
            resolved_clip = str(resolve_plan_role(plan, "clip", device=resolved_clip)[0])
            resolved_vae = str(resolve_plan_role(plan, "vae", device=resolved_vae)[0])
        if clip is not None and getattr(clip, "patcher", None) is not None:
            clip = route_output(clip, resolved_clip)
        if vae is not None and getattr(vae, "patcher", None) is not None:
            vae = route_output(vae, resolved_vae)
        return (model, clip, vae, *rest)

    node_cls.INPUT_TYPES = _extended_inputs
    node_cls.override = _routed_override
    node_cls.PLAN_ROLE = "checkpoint"
    return node_cls


def load_kjnodes_nodes():
    category = "multigpu/ecosystem/kjnodes"
    return {
        "DiffusionModelLoaderKJMultiGPU": override_class(DiffusionModelLoaderKJ, category=category),
        "DiffusionModelLoaderKJDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(
            DiffusionModelLoaderKJ
        ),
        "GGUFLoaderKJMultiGPU": override_class(GGUFLoaderKJ, category=category),
        "GGUFLoaderKJDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(GGUFLoaderKJ),
        "VAELoaderKJMultiGPU": override_class(
            VAELoaderKJ, supports_lora=False, category=category, plan_role="vae"
        ),
        "VAELoaderKJDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(
            VAELoaderKJDisTorchBase
        ),
        "CheckpointLoaderKJMultiGPU": _with_checkpoint_component_routing(
            override_class(CheckpointLoaderKJ, category=category), primary_key="device"
        ),
        "CheckpointLoaderKJDisTorch2MultiGPU": _with_checkpoint_component_routing(
            override_class_with_distorch_safetensor_v2(CheckpointLoaderKJ),
            primary_key="compute_device",
        ),
    }
