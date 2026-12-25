"""Small compatibility decisions kept separate from ComfyUI startup patches."""

from contextlib import contextmanager
from functools import cache, wraps


@cache
def automatic_patcher(base, get_key_weight):
    """Use core loading and eviction, skipping CUDA registration of mapped slices."""

    class AutomaticPatcher(base):
        def pin_weight_to_device(self, key):
            weight, _, _ = get_key_weight(self.model, key)
            packed = getattr(weight, "_qdata", weight)
            if hasattr(packed.untyped_storage(), "_comfy_tensor_file_slice"):
                return
            return super().pin_weight_to_device(key)

    return AutomaticPatcher


@contextmanager
def legacy_patcher_for_distorch(model_patcher, enabled: bool, automatic=False):
    if not enabled:
        yield
        return
    target = model_patcher.ModelPatcher
    if automatic and hasattr(target, "pin_weight_to_device"):
        target = automatic_patcher(target, model_patcher.get_key_weight)
    if model_patcher.CoreModelPatcher is target:
        yield
        return
    original = model_patcher.CoreModelPatcher
    model_patcher.CoreModelPatcher = target
    try:
        yield
    finally:
        model_patcher.CoreModelPatcher = original


def preserve_core_model_loading(core_loader, distributed_loader):
    """Use DisTorch's loader only for annotated models.

    Empty-allocation CLIP nodes must keep core's DynamicVRAM eviction, pinning,
    and loading order, even after a DisTorch node has installed its patches.
    """

    @wraps(core_loader)
    def load_models_gpu(models, *args, **kwargs):
        models = list(models)
        pending = list(models)
        seen = set()
        while pending:
            model = pending.pop()
            if id(model) in seen:
                continue
            seen.add(id(model))
            metadata = getattr(getattr(model, "model", None), "_distorch_v2_meta", None)
            if metadata and metadata.get("full_allocation"):
                return distributed_loader(models, *args, **kwargs)
            pending.extend(model.model_patches_models())
        return core_loader(models, *args, **kwargs)

    return load_models_gpu
