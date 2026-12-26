"""Resolve fixed placement without changing core loader classes."""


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


def static_patcher(owner, patcher):
    """Core vision encoders have no reload factory. Reuse only pristine weights."""
    if (
        callable(getattr(owner, "encode_image", None))
        and getattr(owner, "model", None) is patcher.model
        and patcher.cached_patcher_init is None
        and not patcher.patches
        and not patcher.loaded_size()
    ):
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
    for attr in ("cond_stage_model", "first_stage_model", "model"):
        if getattr(owner, attr, None) is patcher.model:
            setattr(owner, attr, delegate.model)
    return outputs
