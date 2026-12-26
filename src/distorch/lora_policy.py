"""LoRA application for DisTorch2 fixed allocations."""

import torch

MODES = ("merged", "runtime", "auto", "native")


def lora_mode_input():
    return list(MODES), {
        "default": "auto",
        "tooltip": "Fixed splits only. Auto uses runtime patches for packed quantized and FP8 weights and merges FP16/BF16 weights. Merged applies all patches at load. Runtime applies eligible patches per forward pass. Native merges on compute and uses runtime on eligible donor layers.",
    }


def resolve_mode(mode="auto", *, force=False):
    if mode not in MODES:
        raise ValueError(f"Unknown LoRA mode {mode!r}")
    return "merged" if force else mode


def layer_patches(patcher, layer, module_name, mode, *, donor):
    """Resolve the saved strategies to core merge or runtime per parameter."""
    if mode == "native":
        mode = "runtime" if donor else "merged"
    for name in ("weight", "bias"):
        key = f"{module_name}.{name}" if module_name else name
        if key in patcher.patches or key in patcher.weight_wrapper_patches:
            yield name, key, _runtime_patch(patcher, layer, name, key, mode)


def _runtime_patch(patcher, layer, name, key, mode):
    """Build a native patch only when core can apply it without changing shape."""
    if mode == "merged" or key not in patcher.patches:
        return None
    if not hasattr(layer, "comfy_cast_weights") or not hasattr(layer, name + "_function"):
        return None

    from comfy import lora, model_patcher

    weight, setter, convert = model_patcher.get_key_weight(patcher.model, key)
    if weight is None:
        return None
    if mode == "auto" and not (
        isinstance(weight, model_patcher.QuantizedTensor)
        or weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    ):
        return None
    if lora.calculate_shape(patcher.patches[key], weight, key) != weight.shape:
        return None
    return model_patcher.LowVramPatch(key, patcher.patches, convert, setter)


def attach_functions(patcher, layer, name, key, runtime):
    """Use per-instance lists and let core wipe them when unloading or switching."""
    wrappers = patcher.weight_wrapper_patches.get(key, ())
    if runtime is None and not wrappers:
        return
    if not hasattr(layer, "prev_comfy_cast_weights"):
        layer.prev_comfy_cast_weights = layer.comfy_cast_weights
    layer.comfy_cast_weights = True
    functions = list(getattr(layer, name + "_function", ()))
    if runtime is not None:
        functions.append(runtime)
        patcher.model.lowvram_patch_counter += 1
    functions.extend(wrappers)
    setattr(layer, name + "_function", functions)
    patcher.model.model_lowvram = True
