"""MultiGPU and DisTorch2 adapters for ComfyUI-VAE-Utils."""

from functools import wraps
from typing import Any

import nodes

from ..loaders.factories import (
    override_class,
    override_class_with_distorch_safetensor_v2,
)


def _sync_offload_policy(outputs: Any):
    """Keep disable_offload=True aligned with the routed load_device unless DisTorch2 split is active."""
    if not isinstance(outputs, (tuple, list)) or not outputs:
        return outputs
    vae = outputs[0]
    patcher = getattr(vae, "patcher", None)
    if patcher is not None and getattr(vae, "disable_offload", False):
        if not getattr(patcher, "_distorch_v2_meta", None):
            patcher.offload_device = patcher.load_device
    return outputs


def _with_offload_sync(node_cls: Any) -> Any:
    orig_override = node_cls.override

    @wraps(orig_override)
    def _wrapped(self, *args, **kwargs):
        return _sync_offload_policy(orig_override(self, *args, **kwargs))

    node_cls.override = _wrapped
    return node_cls


class VAEUtilsCustomVAELoader:
    """Lazy proxy for VAEUtils_CustomVAELoader."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["VAEUtils_CustomVAELoader"]

    @classmethod
    def INPUT_TYPES(cls):
        return cls._provider().INPUT_TYPES()

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "VAE-Utils"
    TITLE = "Load VAE (VAE Utils)"

    def load_vae(self, *args, **kwargs):
        provider_cls = self._provider()
        fn_name = getattr(provider_cls, "FUNCTION", "load_vae")
        return getattr(provider_cls(), fn_name)(*args, **kwargs)


def load_vae_utils_nodes():
    return {
        "VAEUtils_CustomVAELoaderMultiGPU": _with_offload_sync(
            override_class(
                VAEUtilsCustomVAELoader,
                supports_lora=False,
                category="multigpu/ecosystem/vae_utils",
                plan_role="vae",
            )
        ),
        "VAEUtils_CustomVAELoaderDisTorch2MultiGPU": _with_offload_sync(
            override_class_with_distorch_safetensor_v2(VAEUtilsCustomVAELoader)
        ),
    }
