"""Physical storage and eviction accounting for models spanning devices."""

from collections import defaultdict
from collections.abc import Callable
from functools import wraps
from typing import Any, cast

import torch


def resident_storage_bytes(model):
    """Count unique backing storage, including packed weights and their metadata."""
    memory = defaultdict(int)
    visited = set()
    storages = set()

    def visit(tensor):
        if id(tensor) in visited:
            return
        visited.add(id(tensor))
        flatten = getattr(tensor, "__tensor_flatten__", None)
        if callable(flatten):
            names, _context = cast(Callable[[], tuple[list[str], Any]], flatten)()
            for name in names:
                visit(getattr(tensor, name))
            return
        storage = tensor.untyped_storage()
        device = torch.device(tensor.device)
        key = (device, storage.data_ptr(), storage.nbytes())
        if key not in storages:
            storages.add(key)
            memory[device] += storage.nbytes()

    for parameter in model.parameters():
        visit(parameter)
    for buffer in model.buffers():
        visit(buffer)
    return dict(memory)


def allocation_memory_required(plan):
    """Reserve only storage that must still move to each assigned device."""
    required = defaultdict(int)
    for device, blocks in plan["device_assignments"].items():
        target = torch.device(device)
        for _name, module, _type, size in blocks:
            resident = resident_storage_bytes(module).get(target, 0)
            required[target] += max(0, size - resident)
    return dict(required)


def offload_compute_layers(patcher, device_to, memory_to_free):
    """Move independent compute layers to CPU, retaining the plan for the next load."""
    plan = getattr(patcher, "_distorch_cached_assignments", None)
    if not plan or memory_to_free <= 0 or torch.device(device_to).type != "cpu":
        return 0
    compute = torch.device(patcher.load_device)
    if compute.type != "cuda":
        return 0

    model = patcher.model
    assignments = plan["device_assignments"]
    if any(blocks and dev not in ("cpu", str(compute)) for dev, blocks in assignments.items()):
        return 0
    blocks = assignments.get(str(compute), ())
    before = resident_storage_bytes(model).get(compute, 0)
    if memory_to_free >= before:
        return 0
    # Avoid breaking tied parameters or moving hooks, CLIP heads or LoRA backups.
    shared = set()
    seen = set()
    for _, parameter in model.named_parameters(remove_duplicate=False):
        if id(parameter) in seen:
            shared.add(id(parameter))
        seen.add(id(parameter))
    moved = 0
    for name, layer, _, _ in reversed(blocks):
        if moved >= memory_to_free:
            break
        prefix = f"{name}." if name else ""
        if (
            not getattr(layer, "comfy_patched_weights", False)
            or not hasattr(layer, "comfy_cast_weights")
            or "bias" not in layer._parameters
            or (
                getattr(patcher, "is_clip", False)
                and any(key in name.lower() for key in ("embed", "wte", "wpe"))
            )
            or next(layer.children(), None) is not None
            or any(id(p) in shared for p in layer.parameters())
            or any(
                prefix + key in patcher.patches or prefix + key in patcher.weight_wrapper_patches
                for key in layer._parameters
            )
        ):
            continue
        size = resident_storage_bytes(layer).get(compute, 0)
        if not size:
            continue
        layer.to(device_to)
        layer._distorch_previous_cast = layer.comfy_cast_weights
        layer.comfy_cast_weights = True
        moved += size

    # Packed scales, tied storage and earlier partial evictions can make a
    # plan's nominal block sizes differ from actual GPU residency.
    after = resident_storage_bytes(model).get(compute, 0)
    model.model_loaded_weight_memory = after
    return max(0, before - after)


def fixed_partial_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
    """Return measured progress so core can detach if it still needs memory."""
    if force_patch_weights or getattr(self, "current_hooks", None) is not None:
        return 0
    return offload_compute_layers(self, device_to, memory_to_free)


def preserve_distributed_eviction(core_free_memory, model_management):
    """Let core evict normal models first, then unused cross-device residents."""

    @wraps(core_free_memory)
    def free_memory(memory_required, device, keep_loaded=(), *args, **kwargs):
        keep_loaded = list(keep_loaded)
        unloaded = core_free_memory(memory_required, device, keep_loaded, *args, **kwargs)
        if device is None or torch.device(device).type != "cuda":
            return unloaded
        target = torch.device(device)
        for loaded in list(reversed(model_management.current_loaded_models)):
            if model_management.get_free_memory(target) >= memory_required:
                break
            if loaded in keep_loaded or torch.device(loaded.device) == target or loaded.is_dead():
                continue
            inner = loaded.model.model
            metadata = getattr(loaded.model, "_distorch_v2_meta", None)
            if not metadata or not metadata.get("full_allocation"):
                continue
            if resident_storage_bytes(inner).get(target, 0) == 0:
                continue
            # Core's per-device index omits weights held on donor GPUs. A full
            # detach is necessary: partial unload accounts only for load_device.
            if loaded.model_unload():
                model_management.current_loaded_models.remove(loaded)
                unloaded.append(loaded)
                model_management.soft_empty_cache()
        return unloaded

    return free_memory


def guard_quantized_empty_like(core_handler, pause_malloc_graph):
    """Keep donor metadata clones outside a compute-device allocation graph."""

    @wraps(core_handler)
    def empty_like(weight, args, kwargs):
        source = torch.device(weight.device)
        device = kwargs.get("device")
        target = torch.device(device) if device is not None else source
        if source.type == target.type == "cuda" and source != target:
            # Kitchen clones scale/rotation metadata on the source GPU before
            # moving it to the target. The recorder belongs to the target GPU.
            with pause_malloc_graph():
                return core_handler(weight, args, kwargs)
        return core_handler(weight, args, kwargs)

    return empty_like


def reserve_devices(patcher, plan, mm):
    # The scheduler has budgeted the compute device. Only donor GPUs and
    # explicit ejection need extra work. Protect active siblings in this batch.
    compute = torch.device(patcher.load_device)
    eject = patcher._distorch_v2_meta.get("eject_models", False)
    if not eject and not any(
        blocks and torch.device(dev).type == "cuda" and torch.device(dev) != compute
        for dev, blocks in plan["device_assignments"].items()
    ):
        return
    protected = [entry for entry in mm.current_loaded_models if entry.currently_used]
    free = preserve_distributed_eviction(mm.free_memory, mm)
    for device, required in allocation_memory_required(plan).items():
        if device.type != "cuda" or not plan["device_assignments"].get(str(device)):
            continue
        if eject:
            requested = mm.get_total_memory(device)
        elif device != compute and required:
            requested = required * 1.1 + mm.minimum_inference_memory()
        else:
            continue
        free(requested, device, keep_loaded=protected)


def allocation_scope(patcher):
    """Limit the packed empty_like workaround to explicit GPU donor executions."""
    from contextlib import nullcontext

    from .distorch_2 import placement_plan

    plan = placement_plan(patcher) if getattr(patcher, "_distorch_v2_meta", None) else None
    if not plan or not any(
        blocks and torch.device(dev).type == "cuda" and torch.device(dev) != patcher.load_device
        for dev, blocks in plan["device_assignments"].items()
    ):
        return nullcontext()

    from comfy.model_prefetch import pause_malloc_graph
    from torch.utils._python_dispatch import TorchDispatchMode

    class DonorAllocations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.empty_like.default and args and hasattr(args[0], "_qdata"):
                guarded = guard_quantized_empty_like(
                    lambda _weight, a, kw: func(*a, **kw), pause_malloc_graph
                )
                return guarded(args[0], args, kwargs or {})
            return func(*args, **(kwargs or {}))

    return DonorAllocations()
