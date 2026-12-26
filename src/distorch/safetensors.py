"""DisTorch2 safetensor layer distribution and patcher hooks."""

import logging
import re
from collections import defaultdict
from functools import partial
from typing import Any
from weakref import proxy

import comfy.float
import comfy.model_management as mm
import comfy.utils
import torch

from ..runtime.devices import get_device_list
from ..runtime.p2p import p2p_registry
from .donor_memory import (
    fixed_partial_unload,
    reserve_devices,
    resident_storage_bytes,
)
from .lora_policy import attach_functions, layer_patches, resolve_mode
from .memory_math import model_parameter_bytes, supports_donor

logger: Any = logging.getLogger("MultiGPU")


def unpack_load_item(item):
    """Extract fields from current core's non-dynamic load-list entry."""
    _offload_size, module_size, name, module, params = item
    return module_size, name, module, params


def _bind_placement(patcher):
    ref = proxy(patcher)
    patcher.model_size = partial(compute_size, ref)
    patcher.partially_load = partial(fixed_partial_load, ref)
    patcher.partially_unload = partial(fixed_partial_unload, ref)


def _clone_placement(parent, clone):
    clone._distorch_v2_meta = parent._distorch_v2_meta.copy()
    if getattr(parent, "is_clip", False):
        clone.is_clip = True
    _bind_placement(clone)


def register_patched_safetensor_modelpatcher(patcher):
    """Enable fixed placement only on the selected patcher and its clones."""
    from comfy.patcher_extension import CallbacksMP

    if patcher.is_dynamic():
        raise ValueError("Fixed DisTorch placement requires a non-dynamic patcher")
    key = "multigpu.distorch2"
    if not patcher.get_callbacks(CallbacksMP.ON_CLONE, key):
        patcher.add_callback_with_key(CallbacksMP.ON_CLONE, key, _clone_placement)
    _bind_placement(patcher)


def placement_plan(patcher):
    allocation = patcher._distorch_v2_meta["full_allocation"]
    key = (allocation, getattr(patcher, "is_clip", False))
    if getattr(patcher, "_distorch_plan_key", None) != key:
        plan = analyze_safetensor_loading(patcher, allocation, is_clip=key[1])
        patcher._distorch_cached_assignments = plan
        patcher._distorch_plan_key = key
    return patcher._distorch_cached_assignments


def compute_size(patcher):
    """Core's LoadedModel budgets only for its load_device."""
    assignments = placement_plan(patcher)["device_assignments"]
    return sum(block[3] for block in assignments.get(str(patcher.load_device), ()))


def fixed_partial_load(self, device_to, extra_memory=0, force_patch_weights=False):
    """Restore the explicit placement independently of the incremental budget."""
    del extra_memory
    metadata = self._distorch_v2_meta
    previously_loaded = self.loaded_size()
    allocations = metadata["full_allocation"]

    if not hasattr(self.model, "current_weight_patches_uuid"):
        self.model.current_weight_patches_uuid = None

    mode = resolve_mode(metadata.get("lora_mode", "merged"), force=force_patch_weights)
    high_precision_loras = metadata.get(
        "high_precision_loras", getattr(self.model, "_distorch_high_precision_loras", True)
    )
    placement = (allocations, torch.device(device_to))
    unpatch_weights = self.model.current_weight_patches_uuid is not None and (
        self.model.current_weight_patches_uuid != self.patches_uuid
        or force_patch_weights
        or getattr(self.model, "_distorch_applied_mode", "merged") != mode
        or getattr(self.model, "_distorch_applied_precision", True) != high_precision_loras
        or (
            (mode == "native" or not high_precision_loras)
            and getattr(self.model, "_distorch_placement", None) != placement
        )
    )

    if unpatch_weights:
        logger.debug("[MultiGPU DisTorch V2] Patches changed or forced. Unpatching model.")
        self.unpatch_model(self.offload_device, unpatch_weights=True)

    self.patch_model(load_weights=False)

    mem_counter = 0

    device_assignments = placement_plan(self)
    reserve_devices(self, device_assignments, mm)

    model_original_dtype = comfy.utils.weight_dtype(self.model.state_dict())
    loading = self._load_list()
    loading.sort(reverse=True)
    for item in loading:
        module_size, module_name, module_object, _params = unpack_load_item(item)
        if hasattr(module_object, "_distorch_previous_cast"):
            module_object.comfy_cast_weights = module_object._distorch_previous_cast
            del module_object._distorch_previous_cast
        if (
            not unpatch_weights
            and hasattr(module_object, "comfy_patched_weights")
            and module_object.comfy_patched_weights is True
        ):
            block_target_device = device_assignments["block_assignments"].get(
                module_name, device_to
            )
            current_module_device = None
            try:
                if any(p.numel() > 0 for p in module_object.parameters(recurse=False)):
                    current_module_device = next(module_object.parameters(recurse=False)).device
            except StopIteration:
                pass

            if current_module_device is not None and str(current_module_device) != str(
                block_target_device
            ):
                logger.debug(
                    f"[MultiGPU DisTorch V2] Moving already patched {module_name} to {block_target_device}"
                )
                module_object.to(block_target_device)

            mem_counter += module_size
            continue

        block_target_device = device_assignments["block_assignments"].get(module_name, device_to)
        donor = torch.device(block_target_device) != placement[1]
        patches = list(layer_patches(self, module_object, module_name, mode, donor=donor))

        merge = any(key in self.patches and fn is None for _, key, fn in patches)
        module_object.to(device_to if merge else block_target_device)
        for name, key, runtime in patches:
            if runtime is None and key in self.patches:
                self.patch_weight_to_device(key, device_to=device_to)
            attach_functions(self, module_object, name, key, runtime)

        if (
            not high_precision_loras
            and block_target_device == "cpu"
            and merge
            and all(fn is None for _, _, fn in patches)
            and model_original_dtype in [torch.float8_e4m3fn, torch.float8_e5m2]
        ):
            for param_name, param in module_object.named_parameters():
                if param.dtype.is_floating_point:
                    cast_data = comfy.float.stochastic_rounding(param.data, torch.float8_e4m3fn)
                    new_param = torch.nn.Parameter(cast_data.to(torch.float8_e4m3fn))
                    new_param.requires_grad = param.requires_grad
                    setattr(module_object, param_name, new_param)
                    logger.debug(
                        f"[MultiGPU DisTorch V2] Cast {module_name}.{param_name} to FP8 for CPU storage"
                    )

        if donor:
            if merge:
                module_object.to(block_target_device)
            module_object.comfy_cast_weights = True

        module_object.comfy_patched_weights = True
        mem_counter += module_size

    self.model._distorch_applied_precision = high_precision_loras
    self.model._distorch_applied_mode = mode
    self.model._distorch_placement = placement
    self.model.current_weight_patches_uuid = self.patches_uuid
    logger.info(
        "[MultiGPU DisTorch V2] LoRA policy %s, runtime patch count %d",
        mode,
        getattr(self.model, "lowvram_patch_counter", 0),
    )

    self.model.device = device_to
    resident = resident_storage_bytes(self.model).get(torch.device(device_to), 0)
    self.model.model_loaded_weight_memory = resident

    logger.info("[MultiGPU DisTorch V2] DisTorch loading completed.")
    logger.info(f"[MultiGPU DisTorch V2] Total memory: {mem_counter / (1024 * 1024):.2f}MB")

    return resident - previously_loaded


def _extract_clip_head_blocks(raw_block_list, compute_device):
    """Identify and pre-assign CLIP head blocks to compute device."""
    head_keywords = ["embed", "wte", "wpe", "token_embedding", "position_embedding"]
    head_blocks = []
    distributable_blocks = []
    head_memory = 0
    block_assignments = {}

    for item in raw_block_list:
        module_size, module_name, _, _ = unpack_load_item(item)
        if any(kw in module_name.lower() for kw in head_keywords):
            head_blocks.append(item)
            block_assignments[module_name] = compute_device
            head_memory += module_size
        else:
            distributable_blocks.append(item)

    return head_blocks, distributable_blocks, block_assignments, head_memory


def analyze_safetensor_loading(model_patcher, allocations_string, is_clip=False):
    """Analyze and distribute safetensor model blocks across devices."""
    device_ratios_distorch = {}
    device_table = {}
    distorch_alloc = ""
    virtual_vram_str = ""
    if "#" in allocations_string:
        distorch_alloc, virtual_vram_str = allocations_string.split("#", 1)
    else:
        distorch_alloc = allocations_string

    compute_device = virtual_vram_str.split(";")[0] if virtual_vram_str else "cuda:0"
    logger.debug(f"[MultiGPU DisTorch V2] Compute Device: {compute_device}")

    raw_block_list = model_patcher._load_list()
    exact_byte_quotas: dict[str, float] | None = None

    if not distorch_alloc:
        distorch_alloc, exact_byte_quotas = _vvram_allocation_with_quotas(
            model_patcher, virtual_vram_str
        )
    elif any(c in distorch_alloc.lower() for c in ["g", "m", "k", "b"]):
        distorch_alloc, exact_byte_quotas = _byte_allocation_with_quotas(
            model_patcher, distorch_alloc, raw_block_list=raw_block_list
        )
    elif "%" in distorch_alloc:
        distorch_alloc, exact_byte_quotas = _ratio_allocation_with_quotas(
            model_patcher, distorch_alloc, raw_block_list=raw_block_list
        )

    all_devices = get_device_list()
    present_devices = {item.split(",")[0] for item in distorch_alloc.split(";") if "," in item}
    for device in all_devices:
        if device not in present_devices:
            distorch_alloc += f";{device},0.0"

    eq_line = "=" * 50
    dash_line = "-" * 50
    fmt_assign = "{:<18}{:>7}{:>14}{:>10}"

    logger.info(eq_line)
    logger.info(f"[MultiGPU DisTorch V2] Final Allocation String:\n{distorch_alloc}")

    for allocation in distorch_alloc.split(";"):
        if "," not in allocation:
            continue
        dev_name, fraction = allocation.split(",")
        fraction = float(fraction)
        total_mem_bytes = mm.get_total_memory(torch.device(dev_name))
        alloc_bytes = (
            exact_byte_quotas[dev_name]
            if exact_byte_quotas is not None and dev_name in exact_byte_quotas
            else float(total_mem_bytes) * fraction
        )
        alloc_gb = alloc_bytes / (1024**3)
        device_ratios_distorch[dev_name] = alloc_gb
        device_table[dev_name] = {
            "fraction": fraction,
            "total_gb": total_mem_bytes / (1024**3),
            "alloc_gb": alloc_gb,
            "alloc_bytes": alloc_bytes,
        }

    if compute_device.startswith("cuda:"):
        src_idx = int(compute_device.split(":", 1)[1])
        for dev_name, meta in device_table.items():
            if (
                dev_name != compute_device
                and dev_name.startswith("cuda:")
                and meta["alloc_bytes"] > 0
            ):
                dst_idx = int(dev_name.split(":", 1)[1])
                has_p2p = p2p_registry.can_access_peer(src_idx, dst_idx)
                p2p_note = (
                    "direct peer access"
                    if has_p2p
                    else "no peer access (transfers staged via host memory)"
                )
                logger.info(
                    f"[MultiGPU DisTorch V2] CUDA P2P {compute_device} <-> {dev_name}: {p2p_note}"
                )

    logger.info(eq_line)
    logger.info("    DisTorch2 Model Device Allocations")
    logger.info(eq_line)

    fmt_rosetta = "{:<8}{:>9}{:>9}{:>11}{:>10}"
    logger.info(fmt_rosetta.format("Device", "VRAM GB", "Dev %", "Model GB", "Dist %"))
    logger.info(dash_line)

    sorted_devices = sorted(device_table.keys(), key=lambda d: (d == "cpu", d))
    total_allocated_model_bytes = sum(d["alloc_gb"] * (1024**3) for d in device_table.values())

    for dev in sorted_devices:
        total_dev_gb = device_table[dev]["total_gb"]
        alloc_fraction = device_table[dev]["fraction"]
        alloc_gb = device_table[dev]["alloc_gb"]
        dist_ratio_percent = (
            (alloc_gb * (1024**3) / total_allocated_model_bytes) * 100
            if total_allocated_model_bytes > 0
            else 0
        )
        logger.info(
            fmt_rosetta.format(
                dev,
                f"{total_dev_gb:.2f}",
                f"{alloc_fraction * 100:.1f}%",
                f"{alloc_gb:.2f}",
                f"{dist_ratio_percent:.1f}%",
            )
        )

    logger.info(dash_line)

    block_summary = {}
    memory_by_type = defaultdict(int)
    total_memory = sum(unpack_load_item(x)[0] for x in raw_block_list)
    min_block_threshold = total_memory * 0.0001
    logger.debug(f"[MultiGPU DisTorch V2] Total model memory: {total_memory} bytes")
    logger.debug(
        f"[MultiGPU DisTorch V2] Tiny block threshold (0.01%): {min_block_threshold} bytes"
    )

    head_memory = 0
    block_assignments = {}
    if is_clip:
        head_blocks, distributable_raw, block_assignments, head_memory = _extract_clip_head_blocks(
            raw_block_list, compute_device
        )
        logger.info(
            f"[MultiGPU DisTorch V2 CLIP] Preserving {len(head_blocks)} head layer(s) ({head_memory / (1024**2):.2f} MB) on compute device: {compute_device}"
        )
    else:
        distributable_raw = raw_block_list

    all_blocks = []
    for item in raw_block_list:
        module_size, module_name, module_object, _params = unpack_load_item(item)
        block_type = type(module_object).__name__
        block_summary[block_type] = block_summary.get(block_type, 0) + 1
        memory_by_type[block_type] += module_size
        all_blocks.append((module_name, module_object, block_type, module_size))

    distributable_all_blocks = []
    for item in distributable_raw:
        module_size, module_name, module_object, _params = unpack_load_item(item)
        distributable_all_blocks.append(
            (module_name, module_object, type(module_object).__name__, module_size)
        )

    block_list = []
    for block in distributable_all_blocks:
        name, module, _, size = block
        if size >= min_block_threshold and supports_donor(module):
            block_list.append(block)
        else:
            block_assignments[name] = compute_device

    logger.info("    DisTorch2 Model Layer Distribution")
    logger.info(dash_line)
    fmt_layer = "{:<18}{:>7}{:>14}{:>10}"
    logger.info(fmt_layer.format("Layer Type", "Layers", "Memory (MB)", "% Total"))
    logger.info(dash_line)

    for layer_type, count in block_summary.items():
        mem_mb = memory_by_type[layer_type] / (1024 * 1024)
        mem_percent = (memory_by_type[layer_type] / total_memory) * 100 if total_memory > 0 else 0
        logger.info(
            fmt_layer.format(layer_type[:18], str(count), f"{mem_mb:.2f}", f"{mem_percent:.1f}%")
        )

    logger.info(dash_line)

    device_assignments = {device: [] for device in device_ratios_distorch}
    donor_devices = list(sorted_devices)
    donor_quotas = {dev: float(device_table[dev]["alloc_bytes"]) for dev in donor_devices}

    if is_clip and compute_device in donor_quotas and head_memory > 0:
        donor_quotas[compute_device] = max(0, donor_quotas[compute_device] - head_memory)
        logger.debug(
            f"[MultiGPU DisTorch V2 CLIP] Adjusted {compute_device} quota by -{head_memory / (1024**2):.2f} MB for head preservation"
        )

    for block_name, _module, _block_type, block_memory in reversed(block_list):
        assigned_to_donor = False
        for donor in donor_devices:
            if donor_quotas[donor] >= block_memory:
                block_assignments[block_name] = donor
                donor_quotas[donor] -= block_memory
                assigned_to_donor = True
                break

        if not assigned_to_donor:
            block_assignments[block_name] = compute_device

    for block in all_blocks:
        device_assignments[block_assignments[block[0]]].append(block)

    logger.info("DisTorch2 Model Final Device/Layer Assignments")
    logger.info(dash_line)
    logger.info(fmt_assign.format("Device", "Layers", "Memory (MB)", "% Total"))
    logger.info(dash_line)
    for device in sorted_devices:
        blocks = device_assignments[device]
        if not blocks:
            continue
        size = sum(block[3] for block in blocks)
        percent = size / total_memory * 100 if total_memory else 0
        logger.info(
            fmt_assign.format(device, str(len(blocks)), f"{size / 2**20:.2f}", f"{percent:.1f}%")
        )
    logger.info(dash_line)

    return {"device_assignments": device_assignments, "block_assignments": block_assignments}


def parse_memory_string(mem_str):
    """Parse a memory string (e.g., '4.0g', '512M') and return bytes."""
    mem_str = mem_str.strip().lower()
    match = re.match(r"(\d+\.?\d*)\s*([gmkb]?)", mem_str)
    if not match:
        raise ValueError(f"Invalid memory string format: {mem_str}")

    val, unit = match.groups()
    num = float(val)

    if unit == "g":
        return num * (1024**3)
    if unit == "m":
        return num * (1024**2)
    if unit == "k":
        return num * 1024
    return num


def _byte_allocation_with_quotas(model_patcher, byte_str, *, raw_block_list=None):
    """Convert byte allocation string (e.g. 'cuda:1,4gb;cpu,*') into exact byte quotas and fractional representation."""
    blocks = model_patcher._load_list() if raw_block_list is None else raw_block_list
    total_model_memory = sum(unpack_load_item(x)[0] for x in blocks)
    remaining_model_bytes = float(total_model_memory)

    parsed_allocations = []
    wildcard_device = "cpu"

    for allocation in byte_str.split(";"):
        if "," not in allocation:
            continue
        dev_name, val_str = allocation.split(",", 1)
        if "*" in val_str:
            wildcard_device = dev_name
        else:
            byte_val = parse_memory_string(val_str)
            parsed_allocations.append({"device": dev_name, "bytes": float(byte_val)})

    final_byte_allocations: dict[str, float] = defaultdict(float)

    for alloc in parsed_allocations:
        dev = alloc["device"]
        requested_bytes = alloc["bytes"]
        bytes_to_assign = min(requested_bytes, remaining_model_bytes)

        if bytes_to_assign > 0:
            final_byte_allocations[dev] += bytes_to_assign
            remaining_model_bytes -= bytes_to_assign
            logger.info(
                f"[MultiGPU DisTorch V2] Assigning {bytes_to_assign / (1024**2):.2f}MB of model to {dev} (requested {requested_bytes / (1024**2):.2f}MB)."
            )

        if remaining_model_bytes <= 0:
            logger.info(
                "[MultiGPU DisTorch V2] All model blocks have been allocated. Subsequent devices in the string will receive no assignment."
            )
            break

    if remaining_model_bytes > 0:
        final_byte_allocations[wildcard_device] += remaining_model_bytes
        logger.info(
            f"[MultiGPU DisTorch V2] Assigning remaining {remaining_model_bytes / (1024**2):.2f}MB of model to wildcard device '{wildcard_device}'."
        )

    allocation_parts = []
    for dev, bytes_alloc in final_byte_allocations.items():
        total_device_vram = mm.get_total_memory(torch.device(dev))
        if total_device_vram > 0:
            fraction = bytes_alloc / total_device_vram
            allocation_parts.append(f"{dev},{fraction:.10f}")

    return ";".join(allocation_parts), dict(final_byte_allocations)


def calculate_fraction_from_byte_expert_string(model_patcher, byte_str):
    """Convert byte allocation string (e.g. 'cuda:1,4gb;cpu,*') to fractional VRAM allocation string."""
    return _byte_allocation_with_quotas(model_patcher, byte_str)[0]


def _ratio_allocation_with_quotas(model_patcher, ratio_str, *, raw_block_list=None):
    """Convert ratio allocation string (e.g. 'cuda:0,25%;cpu,75%') into exact byte quotas and fractional representation."""
    blocks = model_patcher._load_list() if raw_block_list is None else raw_block_list
    total_model_memory = sum(unpack_load_item(x)[0] for x in blocks)

    raw_ratios = {}
    for allocation in ratio_str.split(";"):
        if "," not in allocation:
            continue
        dev_name, val_str = allocation.split(",", 1)
        value = float(val_str.replace("%", "").strip())
        raw_ratios[dev_name] = value

    total_ratio_parts = sum(raw_ratios.values())
    if total_ratio_parts <= 0:
        raise ValueError(f"Ratio allocation string must have positive sum: {ratio_str!r}")
    allocation_parts = []
    quotas: dict[str, float] = {}

    for dev, ratio_val in raw_ratios.items():
        bytes_of_model_for_device = (ratio_val / total_ratio_parts) * total_model_memory
        quotas[dev] = bytes_of_model_for_device
        total_vram_of_device = mm.get_total_memory(torch.device(dev))
        if total_vram_of_device > 0:
            required_fraction = bytes_of_model_for_device / total_vram_of_device
            allocation_parts.append(f"{dev},{required_fraction:.10f}")

    ratio_values = [str(v) for v in raw_ratios.values()]
    ratio_string = ":".join(ratio_values)
    normalized_pcts = [(v / total_ratio_parts) * 100 for v in raw_ratios.values()]

    put_parts = [
        f"{int(normalized_pcts[i])}% on {dev_name}" for i, dev_name in enumerate(raw_ratios)
    ]
    if len(put_parts) == 1:
        put_part = put_parts[0]
    elif len(put_parts) == 2:
        put_part = f"{put_parts[0]} and {put_parts[1]}"
    else:
        put_part = ", ".join(put_parts[:-1]) + f", and {put_parts[-1]}"

    logger.info(
        f"[MultiGPU DisTorch V2] Ratio(%) Mode - {ratio_str} -> {ratio_string} ratio, put {put_part}"
    )

    return ";".join(allocation_parts), quotas


def calculate_fraction_from_ratio_expert_string(model_patcher, ratio_str):
    """Convert ratio allocation string (e.g. 'cuda:0,25%;cpu,75%') to fractional VRAM allocation string."""
    return _ratio_allocation_with_quotas(model_patcher, ratio_str)[0]


def _vvram_allocation_with_quotas(model_patcher, virtual_vram_str):
    """Calculate virtual VRAM fractional string and exact byte quotas."""
    recipient_device, vram_amount, donors = virtual_vram_str.split(";")
    virtual_vram_gb = float(vram_amount)

    eq_line = "=" * 47
    dash_line = "-" * 47
    fmt_assign = "{:<8} {:<6} {:>11} {:>9} {:>9}"

    logger.info(eq_line)
    logger.info("    DisTorch2 Model Virtual VRAM Analysis")
    logger.info(eq_line)
    logger.info(fmt_assign.format("Object", "Role", "Original(GB)", "Total(GB)", "Virt(GB)"))
    logger.info(dash_line)

    recipient_total_bytes = mm.get_total_memory(torch.device(recipient_device))
    recipient_vram = recipient_total_bytes / (1024**3)
    recipient_virtual = recipient_vram + virtual_vram_gb

    logger.info(
        fmt_assign.format(
            recipient_device,
            "recip",
            f"{recipient_vram:.2f}GB",
            f"{recipient_virtual:.2f}GB",
            f"+{virtual_vram_gb:.2f}GB",
        )
    )

    ram_donors = list(donors.split(","))
    remaining_vram_needed_bytes = virtual_vram_gb * (1024**3)

    donor_total_bytes_map: dict[str, int] = {}
    donor_byte_allocations: dict[str, float] = {}

    for donor in ram_donors:
        d_total_bytes = mm.get_total_memory(torch.device(donor))
        donor_vram = d_total_bytes / (1024**3)
        donation_bytes = min(remaining_vram_needed_bytes, float(d_total_bytes))
        donation_gb = donation_bytes / (1024**3)
        donor_virtual = donor_vram - donation_gb
        remaining_vram_needed_bytes -= donation_bytes
        donor_byte_allocations[donor] = donation_bytes
        donor_total_bytes_map[donor] = d_total_bytes
        logger.info(
            fmt_assign.format(
                donor,
                "donor",
                f"{donor_vram:.2f}GB",
                f"{donor_virtual:.2f}GB",
                f"-{donation_gb:.2f}GB",
            )
        )

    logger.info(dash_line)

    model = model_patcher.model if hasattr(model_patcher, "model") else model_patcher
    total_memory = float(model_parameter_bytes(model))
    virtual_vram_bytes = virtual_vram_gb * (1024**3)

    model_size_gb = total_memory / (1024**3)
    new_on_recipient_bytes = max(0.0, total_memory - virtual_vram_bytes)
    new_model_size_gb = new_on_recipient_bytes / (1024**3)

    logger.info(
        fmt_assign.format(
            "model",
            "model",
            f"{model_size_gb:.2f}GB",
            f"{new_model_size_gb:.2f}GB",
            f"-{virtual_vram_gb:.2f}GB",
        )
    )

    if model_size_gb > (recipient_vram * 0.9):
        required_offload_gb = model_size_gb - (recipient_vram * 0.9)
        logger.warning(
            f"\n\n[MultiGPU DisTorch V2] Model size ({model_size_gb:.2f}GB) is larger than 90% of available VRAM on: {recipient_device} ({recipient_vram * 0.9:.2f}GB)."
        )
        logger.warning(
            f"[MultiGPU DisTorch V2] To prevent an OOM error, set 'virtual_vram_gb' to at least {required_offload_gb:.2f}.\n\n"
        )

    quotas: dict[str, float] = {recipient_device: new_on_recipient_bytes}
    allocation_parts = []
    recipient_percent = (
        new_on_recipient_bytes / recipient_total_bytes if recipient_total_bytes > 0 else 0.0
    )
    allocation_parts.append(f"{recipient_device},{recipient_percent:.10f}")

    for donor in ram_donors:
        d_total = donor_total_bytes_map[donor]
        d_bytes = donor_byte_allocations[donor]
        quotas[donor] = d_bytes
        donor_percent = d_bytes / d_total if d_total > 0 else 0.0
        allocation_parts.append(f"{donor},{donor_percent:.10f}")

    return ";".join(allocation_parts), quotas


def calculate_safetensor_vvram_allocation(model_patcher, virtual_vram_str):
    """Calculate virtual VRAM allocation string for distributed safetensor loading."""
    return _vvram_allocation_with_quotas(model_patcher, virtual_vram_str)[0]
