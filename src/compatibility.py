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


def static_output(outputs):
    """Use core's reload factory for providers without a disable_dynamic option."""
    owner = outputs[0]
    patcher = getattr(owner, "patcher", owner)
    if not callable(getattr(patcher, "is_dynamic", None)) or not patcher.is_dynamic():
        return outputs
    delegate = patcher.get_non_dynamic_delegate()
    if owner is patcher:
        return (delegate, *outputs[1:])
    owner.patcher = delegate
    for attr in ("cond_stage_model", "first_stage_model", "model"):
        if getattr(owner, attr, None) is patcher.model:
            setattr(owner, attr, delegate.model)
    return outputs
