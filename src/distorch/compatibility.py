"""Resolve fixed placement without changing core loader classes."""

OFFLOAD_MODES = ("auto", "virtual_vram", "expert")
PLAN_ROLES = ("unet", "clip", "vae", "aux")


def plan_socket_input():
    return (
        "MULTIGPU_PLAN",
        {
            "tooltip": (
                "Optional MultiGPU Hardware Settings plan override. "
                "Leave disconnected to use this node's local device and offload widgets."
            ),
        },
    )


def resolve_plan_role(
    plan,
    role: str,
    *,
    device=None,
    offload_mode=None,
    virtual_vram_gb=0.0,
    donor_device="cpu",
    expert_mode_allocations="",
    eject_models=False,
    lora_mode="auto",
):
    """Apply role settings from a connected MULTIGPU_PLAN when provided."""
    if not isinstance(plan, dict):
        return (
            device,
            offload_mode,
            virtual_vram_gb,
            donor_device,
            expert_mode_allocations,
            eject_models,
            lora_mode,
        )
    roles = plan.get("roles")
    entry = roles.get(role) if isinstance(roles, dict) else None
    if not isinstance(entry, dict):
        return (
            device,
            offload_mode,
            virtual_vram_gb,
            donor_device,
            expert_mode_allocations,
            eject_models,
            lora_mode,
        )
    return (
        entry.get("device", device),
        entry.get("offload_mode", offload_mode),
        entry.get("virtual_vram_gb", virtual_vram_gb),
        entry.get("donor_device", donor_device),
        entry.get("expert_mode_allocations", expert_mode_allocations),
        plan.get("eject_models", eject_models),
        plan.get("lora_mode", lora_mode),
    )


def offload_mode_input(*, default: str = "auto"):
    return (
        list(OFFLOAD_MODES),
        {
            "default": default,
            "tooltip": (
                "auto uses native ComfyUI placement (DynamicVRAM when supported); "
                "virtual_vram offloads a GB budget onto donor_device; "
                "expert applies an explicit DisTorch2 byte or percentage split."
            ),
        },
    )


def fixed_allocation(device, budget, donor, expert):
    """An empty allocation leaves the loader and core patcher untouched."""
    expert = (expert or "").strip()
    if expert.lower() == "auto":
        if donor != "cpu":
            raise ValueError("Automatic offload requires a CPU donor")
        return ""
    if budget > 0:
        return f"{expert}#{device};{budget};{donor}"
    return f"{expert}#{device}" if expert else ""


def resolve_offload_allocation(
    device,
    *,
    offload_mode=None,
    virtual_vram_gb=0.0,
    donor_device="cpu",
    expert_mode_allocations="",
):
    """Resolve DisTorch2 allocation for unified MultiGPU loaders and direct API callers."""
    if offload_mode is not None:
        if offload_mode not in OFFLOAD_MODES:
            raise ValueError(
                f"Unknown offload_mode {offload_mode!r}; expected one of {OFFLOAD_MODES}"
            )
        if offload_mode == "auto":
            return ""
        if offload_mode == "virtual_vram":
            return fixed_allocation(device, virtual_vram_gb, donor_device, "")
        return fixed_allocation(device, 0.0, donor_device, expert_mode_allocations)
    return fixed_allocation(device, virtual_vram_gb, donor_device, expert_mode_allocations)


def is_pristine_patcher(owner, patcher):
    """True when a fresh loader output has no reload factory, patches or loaded weights."""
    model = getattr(patcher, "model", None)
    owns_model = (
        owner is patcher
        or getattr(owner, "patcher", None) is patcher
        or (
            model is not None
            and any(
                getattr(owner, attr, None) is model
                for attr in ("model", "first_stage_model", "cond_stage_model")
            )
        )
    )
    return (
        owns_model
        and getattr(patcher, "cached_patcher_init", None) is None
        and not getattr(patcher, "patches", None)
        and callable(getattr(patcher, "clone", None))
        and callable(getattr(patcher, "get_clone_model_override", None))
        and callable(getattr(patcher, "loaded_size", None))
        and not patcher.loaded_size()
    )


def static_patcher(owner, patcher):
    """Core loaders without a reload factory can reuse only pristine weights."""
    if is_pristine_patcher(owner, patcher):
        return patcher.clone(
            disable_dynamic=True, model_override=patcher.get_clone_model_override()
        )
    return patcher.get_non_dynamic_delegate()


def static_output(outputs):
    """Use core's reload factory for providers without a disable_dynamic option."""
    owner = outputs[0]
    patcher = getattr(owner, "patcher", owner)
    if not callable(getattr(patcher, "is_dynamic", None)) or not patcher.is_dynamic():
        return outputs
    delegate = static_patcher(owner, patcher)
    if owner is patcher:
        return (delegate, *outputs[1:])
    owner.patcher = delegate
    if delegate.model is not patcher.model:
        for attr in ("cond_stage_model", "first_stage_model", "model"):
            if getattr(owner, attr, None) is patcher.model:
                setattr(owner, attr, delegate.model)
    first_stage = getattr(owner, "first_stage_model", None)
    vae_dtype = getattr(owner, "vae_dtype", None)
    if (
        first_stage is not None
        and vae_dtype is not None
        and callable(getattr(first_stage, "to", None))
    ):
        first_stage.to(vae_dtype)
    return outputs
