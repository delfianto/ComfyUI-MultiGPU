"""MultiGPU and DisTorch2 adapters for ComfyUI-Kandinsky-ImageSR2."""

import nodes

from ..loaders.factories import (
    override_class,
    override_class_with_distorch_safetensor_v2,
)


class KandinskyImageSR2Loader:
    """Lazy proxy for KandinskyImageSR2Loader so custom-node load order does not matter."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["KandinskyImageSR2Loader"]

    @classmethod
    def INPUT_TYPES(cls):
        return cls._provider().INPUT_TYPES()

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "loaders"
    TITLE = "Kandinsky ImageSR 2.0 Model"

    def load_model(self, *args, **kwargs):
        provider = self._provider()
        execute_norm = (
            getattr(provider, "EXECUTE_NORMALIZED", None) if isinstance(provider, type) else None
        )
        if callable(execute_norm):
            out = execute_norm(*args, **kwargs)
            out_args = getattr(out, "args", None)
            return tuple(out_args) if out_args is not None else out
        fn_name = (
            getattr(provider, "FUNCTION", "load_model")
            if isinstance(provider, type)
            else "load_model"
        )
        fn = getattr(provider(), fn_name)
        return fn(*args, **kwargs)


def load_kandinsky_sr2_nodes():
    return {
        "KandinskyImageSR2LoaderMultiGPU": override_class(
            KandinskyImageSR2Loader,
            direct_model=True,
            supports_lora=False,
            category="multigpu/ecosystem/kandinsky",
            plan_role="aux",
        ),
        "KandinskyImageSR2LoaderDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(
            KandinskyImageSR2Loader, direct_model=True
        ),
    }
