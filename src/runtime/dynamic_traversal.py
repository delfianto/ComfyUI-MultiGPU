"""Non-recursive _load_list guard for deep DynamicVRAM module hierarchies."""

import logging
from typing import Any

import comfy.model_management
import comfy.model_patcher
from comfy.model_patcher import QuantizedTensor, get_key_weight, low_vram_patch_estimate_vram

logger: Any = logging.getLogger("MultiGPU")

_PATCH_MARKER = "_mgpu_issue21_clip_dynamic_load_list_guard"
_DEPTH_THRESHOLD = 200


def _iter_named_modules_nonrecursive(module):
    stack = [("", module)]
    seen = set()
    while stack:
        prefix, current = stack.pop()
        current_id = id(current)
        if current_id in seen:
            continue
        seen.add(current_id)
        yield prefix, current
        children = list(current._modules.items())
        for child_name, child in reversed(children):
            if child is None:
                continue
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            stack.append((child_prefix, child))


def _iter_named_parameters_nonrecursive(module):
    stack = [("", module)]
    seen = set()
    seen_modules = set()
    while stack:
        prefix, current = stack.pop()
        if id(current) in seen_modules:
            continue
        seen_modules.add(id(current))
        for name, param in current._parameters.items():
            if param is None:
                continue
            param_id = id(param)
            if param_id in seen:
                continue
            seen.add(param_id)
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        children = list(current._modules.items())
        for child_name, child in reversed(children):
            if child is None:
                continue
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            stack.append((child_prefix, child))


def _graph_requires_guard(module):
    stack = [(module, 0)]
    seen = set()

    while stack:
        current, depth = stack.pop()
        current_id = id(current)
        if current_id in seen:
            continue
        seen.add(current_id)
        if depth > _DEPTH_THRESHOLD:
            return True
        for child in current._modules.values():
            if child is not None:
                stack.append((child, depth + 1))

    return False


def _safe_dynamic_load_list(self, default_device=None, modules=None):
    loading = []
    for n, m in _iter_named_modules_nonrecursive(self.model):
        if modules is not None and m not in modules:
            continue
        default = False
        params = dict(m.named_parameters(recurse=False))
        for name, _ in _iter_named_parameters_nonrecursive(m):
            if name not in params:
                default = True
                break

        if default and default_device is not None:
            for param_name, param in params.items():
                param.data = param.data.to(
                    device=default_device,
                    dtype=getattr(m, param_name + "_comfy_model_dtype", None),
                )

        if not default and (hasattr(m, "comfy_cast_weights") or len(params) > 0):
            module_mem = comfy.model_management.module_size(m)
            module_offload_mem = module_mem
            if hasattr(m, "comfy_cast_weights"):

                def check_module_offload_mem(key):
                    if key in self.patches:
                        return low_vram_patch_estimate_vram(self.model, key)
                    model_dtype = getattr(self.model, "manual_cast_dtype", None)
                    weight, _, _ = get_key_weight(self.model, key)
                    if model_dtype is None or weight is None:
                        return 0
                    if weight.dtype != model_dtype or isinstance(weight, QuantizedTensor):
                        return weight.numel() * model_dtype.itemsize
                    return 0

                module_offload_mem += check_module_offload_mem(f"{n}.weight")
                module_offload_mem += check_module_offload_mem(f"{n}.bias")

            sort_criteria = (module_offload_mem >= 64 * 1024, -module_offload_mem)
            loading.append(sort_criteria + (module_mem, n, m, params))

    return loading


def bind_deep_graph(patcher):
    """Only a returned deep model needs the iterative traversal fallback."""
    from functools import partial
    from weakref import proxy

    from comfy.patcher_extension import CallbacksMP

    if not hasattr(patcher.model, "_modules"):
        return
    if not patcher.is_dynamic() or not _graph_requires_guard(patcher.model):
        return
    patcher._load_list = partial(_guarded_load_list, proxy(patcher))
    if not patcher.get_callbacks(CallbacksMP.ON_CLONE, _PATCH_MARKER):
        patcher.add_callback_with_key(CallbacksMP.ON_CLONE, _PATCH_MARKER, _bind_clone)


def _bind_clone(_parent, clone):
    bind_deep_graph(clone)


def _guarded_load_list(patcher, for_dynamic=False, default_device=None, modules=None):
    if for_dynamic:
        return _safe_dynamic_load_list(patcher, default_device=default_device, modules=modules)
    return patcher.__class__._load_list(
        patcher, for_dynamic=for_dynamic, default_device=default_device, modules=modules
    )
