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
