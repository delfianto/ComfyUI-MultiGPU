"""Consolidated V1/V3 node override and MultiGPU/DisTorch2 wrapper factories."""

import hashlib
import inspect
from contextlib import contextmanager, nullcontext
from typing import Any

from ..distorch.compatibility import (
    fixed_allocation,
    offload_mode_input,
    plan_socket_input,
    resolve_offload_allocation,
    resolve_plan_role,
    static_output,
)
from ..distorch.lora_policy import lora_mode_input, resolve_mode
from ..runtime.devices import get_device_list
from .execution import adapt_loader_execution


def _unpack_v3_output(result):
    args = getattr(result, "args", None)
    return tuple(args) if args is not None else result


def _normalize_provider(cls: Any) -> Any:
    """Adapt ComfyUI V3 io.ComfyNode providers to a V1 base class so custom inputs register."""
    if not (
        callable(getattr(cls, "EXECUTE_NORMALIZED", None))
        or callable(getattr(cls, "EXECUTE_NORMALIZED_ASYNC", None))
    ):
        return cls

    schema = cls.GET_SCHEMA() if callable(getattr(cls, "GET_SCHEMA", None)) else None
    is_async = getattr(cls, "FUNCTION", "") == "EXECUTE_NORMALIZED_ASYNC" or (
        inspect.iscoroutinefunction(getattr(cls, "execute", None))
    )
    if is_async:

        async def _execute_v3_async(self, *args, **kwargs):
            _ = self
            return _unpack_v3_output(await cls.EXECUTE_NORMALIZED_ASYNC(*args, **kwargs))

        execute_fn: Any = _execute_v3_async
    else:

        def _execute_v3_sync(self, *args, **kwargs):
            _ = self
            return _unpack_v3_output(cls.EXECUTE_NORMALIZED(*args, **kwargs))

        execute_fn = _execute_v3_sync

    execute_method = getattr(cls, "execute", None)
    if callable(execute_method):
        try:
            sig = inspect.signature(execute_method)
            execute_fn.__signature__ = sig.replace(
                parameters=[
                    inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                    *sig.parameters.values(),
                ]
            )
        except (TypeError, ValueError):
            pass

    attrs: dict[str, object] = {
        "__module__": cls.__module__,
        "INPUT_TYPES": classmethod(lambda _node_cls: cls.INPUT_TYPES()),
        "RETURN_TYPES": tuple(getattr(cls, "RETURN_TYPES", ())),
        "FUNCTION": "_execute_v3",
        "_execute_v3": execute_fn,
        "TITLE": (getattr(schema, "display_name", None) if schema is not None else None)
        or getattr(cls, "TITLE", cls.__name__),
    }
    return_names = getattr(cls, "RETURN_NAMES", None)
    if return_names:
        attrs["RETURN_NAMES"] = tuple(return_names)
    output_is_list = getattr(cls, "OUTPUT_IS_LIST", None)
    if output_is_list:
        attrs["OUTPUT_IS_LIST"] = tuple(output_is_list)
    output_tooltips = getattr(cls, "OUTPUT_TOOLTIPS", None)
    if output_tooltips and any(t is not None for t in output_tooltips):
        attrs["OUTPUT_TOOLTIPS"] = tuple(t or "" for t in output_tooltips)
    description = getattr(cls, "DESCRIPTION", None)
    if description:
        attrs["DESCRIPTION"] = description
    for flag in ("EXPERIMENTAL", "DEPRECATED", "DEV_ONLY", "INPUT_IS_LIST", "NOT_IDEMPOTENT"):
        if getattr(cls, flag, False):
            attrs[flag] = True
    search_aliases = getattr(schema, "search_aliases", None) if schema is not None else None
    if search_aliases:
        attrs["SEARCH_ALIASES"] = list(search_aliases)
    return type(f"{cls.__name__}V1Provider", (), attrs)


def _device_inputs(cls, name="device"):
    """Copy only the maps we modify. Provider metadata can be noncopyable."""
    inputs = cls.INPUT_TYPES().copy()
    devices = get_device_list()
    spec = (
        devices,
        {"default": devices[1] if len(devices) > 1 else devices[0]},
    )
    if name in inputs.get("required", {}):
        inputs["required"] = inputs["required"].copy()
        inputs["required"][name] = spec
    else:
        inputs["optional"] = inputs.get("optional", {}).copy()
        inputs["optional"][name] = spec
    return inputs, devices


def _device_scope(*, encoder=False):
    """Bind provider selectors once, then restore the caller on every exit."""
    if encoder:
        from .. import get_current_text_encoder_device as current
        from .. import set_current_text_encoder_device as select
    else:
        from .. import get_current_device as current
        from .. import set_current_device as select

    @contextmanager
    def selected(device):
        previous = current()
        try:
            if device is not None:
                select(device)
            yield previous if device is None else device
        finally:
            select(previous)

    return selected


def _register_split(outputs, allocation, *, legacy=False, encoder=False, **settings):
    from ..distorch.safetensors import register_patched_safetensor_modelpatcher

    if allocation:
        patcher = outputs[0]
        if not legacy or not hasattr(patcher, "model"):
            patcher = getattr(patcher, "patcher", patcher)
        if hasattr(patcher, "model"):
            if encoder:
                patcher.is_clip = True
            patcher._distorch_v2_meta = {"full_allocation": allocation, **settings}
            register_patched_safetensor_modelpatcher(patcher)
    return outputs


def _split_inputs(cls, *, legacy=False, device_name="compute_device"):
    inputs, devices = _device_inputs(cls, device_name)
    inputs["optional"] = inputs.get("optional", {}).copy()
    optional = inputs["optional"]
    optional["virtual_vram_gb"] = (
        "FLOAT",
        {
            "default": 0.0,
            "min": 0.0,
            "max": 24.0 if legacy else 128.0,
            "step": 0.1,
            "tooltip": "0.0 uses ComfyUI automatic placement (DynamicVRAM when supported). Set above 0.0 to offload layers onto donor_device.",
        },
    )
    if legacy:
        optional["use_other_vram"] = ("BOOLEAN", {"default": False})
    else:
        optional["donor_device"] = (devices, {"default": "cpu"})
    optional["expert_mode_allocations"] = ("STRING", {"multiline": False, "default": ""})
    return inputs


def _append_unified_sharding_inputs(inputs, devices, *, supports_lora=True):
    inputs["optional"] = inputs.get("optional", {}).copy()
    optional = inputs["optional"]
    optional["offload_mode"] = offload_mode_input()
    optional["virtual_vram_gb"] = (
        "FLOAT",
        {
            "default": 0.0,
            "min": 0.0,
            "max": 128.0,
            "step": 0.1,
            "tooltip": "Model memory (GB) to offload onto donor_device when offload_mode is virtual_vram.",
        },
    )
    optional["donor_device"] = (
        devices,
        {
            "default": "cpu",
            "tooltip": "Secondary GPU or CPU RAM hosting offloaded DisTorch2 layers.",
        },
    )
    optional["expert_mode_allocations"] = (
        "STRING",
        {
            "multiline": False,
            "default": "",
            "tooltip": "Explicit byte/ratio split (e.g. 'cuda:0,8gb;cuda:1,4gb;cpu,*' or 'cuda:0,60%;cpu,40%') when offload_mode is expert.",
        },
    )
    optional["eject_models"] = (
        "BOOLEAN",
        {
            "default": False,
            "tooltip": "Evict unrelated resident models on target and donor GPUs before loading this split.",
        },
    )
    if supports_lora:
        optional["lora_mode"] = lora_mode_input()
    optional["plan"] = plan_socket_input()
    return inputs


def _supports_disable_dynamic(cls) -> bool:
    fn = getattr(cls, getattr(cls, "FUNCTION", ""), None)
    if fn is None:
        return False
    try:
        option = inspect.signature(fn).parameters.get("disable_dynamic")
    except (TypeError, ValueError):
        option = None
    return option is not None and option.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _create_distorch_safetensor_v2_override(
    cls, *, encoder=False, default_device_kwarg=False, direct_model=False
):
    cls = _normalize_provider(cls)
    device_param_name = "device" if encoder else "compute_device"
    eject_models_default = False
    native_switch = _supports_disable_dynamic(cls)

    selected = _device_scope(encoder=encoder)

    class NodeOverrideDisTorchSafetensorV2(cls):
        @classmethod
        def INPUT_TYPES(node_cls):
            inputs = _split_inputs(cls, device_name=device_param_name)
            inputs["optional"]["expert_mode_allocations"][1]["tooltip"] = (
                "Optional byte/ratio split (e.g. 'cuda:0,6gb;cpu,*') or 'auto' with a CPU donor for native ComfyUI DynamicVRAM."
            )
            inputs["optional"]["eject_models"] = ("BOOLEAN", {"default": eject_models_default})
            inputs["optional"]["lora_mode"] = lora_mode_input()
            return inputs

        CATEGORY = "multigpu/legacy"
        DEPRECATED = True
        FUNCTION = "override"
        TITLE = f"{cls.TITLE if hasattr(cls, 'TITLE') else cls.__name__} (DisTorch2)"

        @classmethod
        def IS_CHANGED(
            node_cls,
            *_args,
            virtual_vram_gb=0.0,
            donor_device="cpu",
            expert_mode_allocations="",
            eject_models=eject_models_default,
            lora_mode="auto",
            **kwargs,
        ):
            device_value = kwargs.get(device_param_name)
            settings = (
                device_value,
                virtual_vram_gb,
                donor_device,
                expert_mode_allocations,
                eject_models,
                lora_mode,
            )
            return hashlib.sha256(repr(settings).encode()).hexdigest()

        def override(
            self,
            *args,
            virtual_vram_gb=0.0,
            donor_device="cpu",
            expert_mode_allocations="",
            eject_models=eject_models_default,
            lora_mode="auto",
            **kwargs,
        ):
            device = kwargs.pop(device_param_name, None)
            with selected(device) as target:
                if default_device_kwarg:
                    kwargs["device"] = "default"
                mode = resolve_mode(lora_mode)
                allocation = fixed_allocation(
                    target, virtual_vram_gb, donor_device, expert_mode_allocations
                )
                fn = getattr(super(), cls.FUNCTION)
                if not allocation:
                    return (yield fn, args, kwargs)
                if native_switch:
                    kwargs["disable_dynamic"] = True
                out = static_output((yield fn, args, kwargs))
                return _register_split(
                    out,
                    allocation,
                    encoder=encoder,
                    eject_models=eject_models,
                    lora_mode=mode,
                )

    NodeOverrideDisTorchSafetensorV2.override = adapt_loader_execution(
        cls, NodeOverrideDisTorchSafetensorV2.override, direct_model=direct_model
    )
    return NodeOverrideDisTorchSafetensorV2


def override_class_with_distorch_safetensor_v2(cls, *, direct_model=False):
    return _create_distorch_safetensor_v2_override(cls, direct_model=direct_model)


def override_class_with_distorch_safetensor_v2_clip(cls):
    return _create_distorch_safetensor_v2_override(cls, encoder=True, default_device_kwarg=True)


def override_class_with_distorch_safetensor_v2_clip_no_device(cls):
    return _create_distorch_safetensor_v2_override(cls, encoder=True)


def _legacy_split(cls, *, encoder=False):
    """Keep the original widgets and expert allocation syntax for saved graphs."""
    cls = _normalize_provider(cls)
    selected = _device_scope(encoder=encoder)

    class LegacySplit(cls):
        @classmethod
        def INPUT_TYPES(node_cls):
            return _split_inputs(cls, legacy=True, device_name="device")

        CATEGORY = "multigpu/legacy"
        DEPRECATED = True
        FUNCTION = "override"
        TITLE = f"{getattr(cls, 'TITLE', cls.__name__)} ({'DisTorch' if encoder else 'Legacy'})"

        def override(
            self,
            *args,
            device=None,
            expert_mode_allocations="",
            use_other_vram=False,
            virtual_vram_gb=0.0,
            **kwargs,
        ):
            with selected(device) as target:
                budget = ""
                if virtual_vram_gb > 0:
                    donors = []
                    if use_other_vram:
                        donors = [d for d in get_device_list() if d not in ("cpu", target)]
                        donors.sort(key=lambda d: int(d.partition(":")[2] or 0))
                    budget = f"{target};{virtual_vram_gb};{','.join([*donors, 'cpu'])}"
                allocation = (
                    f"{expert_mode_allocations}#{budget}"
                    if expert_mode_allocations or budget
                    else ""
                )
                out = yield getattr(super(), cls.FUNCTION), args, kwargs
                return _register_split(out, allocation, legacy=True, encoder=encoder)

    LegacySplit.override = adapt_loader_execution(cls, LegacySplit.override)
    return LegacySplit


def override_class_with_distorch_gguf(cls):
    return _legacy_split(cls)


def override_class_with_distorch_clip(cls):
    return _legacy_split(cls, encoder=True)


override_class_with_distorch_clip_no_device = override_class_with_distorch_clip
override_class_with_distorch = override_class_with_distorch_gguf


def _standard_loader(
    cls,
    *,
    encoder=False,
    default_device_kwarg=False,
    direct_model=False,
    sharding=True,
    supports_lora=True,
    category="multigpu/core",
    plan_role="unet",
):
    from .. import cuda_device_guard

    cls = _normalize_provider(cls)
    selected = _device_scope(encoder=encoder)
    native_switch = _supports_disable_dynamic(cls) if sharding else False

    if not sharding:

        class SimpleNodeOverride(cls):
            @classmethod
            def INPUT_TYPES(node_cls):
                inputs, _ = _device_inputs(cls)
                inputs["optional"]["plan"] = plan_socket_input()
                return inputs

            CATEGORY = category
            PLAN_ROLE = plan_role
            FUNCTION = "override"

            @classmethod
            def IS_CHANGED(node_cls, *_args, device=None, plan=None, **_kwargs):
                return hashlib.sha256(repr((device, plan)).encode()).hexdigest()

            def override(self, *args, device=None, plan=None, **kwargs):
                if plan is not None:
                    device = resolve_plan_role(plan, plan_role, device=device)[0]
                with selected(device) as target:
                    if default_device_kwarg:
                        kwargs["device"] = "default"
                    guard = (
                        cuda_device_guard(target, reason=cls.FUNCTION)
                        if device is None and not encoder
                        else nullcontext()
                    )
                    with guard:
                        return (yield getattr(super(), cls.FUNCTION), args, kwargs)

        SimpleNodeOverride.override = adapt_loader_execution(
            cls, SimpleNodeOverride.override, direct_model=direct_model
        )
        return SimpleNodeOverride

    class UnifiedNodeOverride(cls):
        @classmethod
        def INPUT_TYPES(node_cls):
            inputs, devices = _device_inputs(cls)
            return _append_unified_sharding_inputs(inputs, devices, supports_lora=supports_lora)

        CATEGORY = category
        PLAN_ROLE = plan_role
        FUNCTION = "override"

        @classmethod
        def IS_CHANGED(
            node_cls,
            *_args,
            device=None,
            offload_mode="auto",
            virtual_vram_gb=0.0,
            donor_device="cpu",
            expert_mode_allocations="",
            eject_models=False,
            lora_mode="auto",
            plan=None,
            **_kwargs,
        ):
            settings = (
                device,
                offload_mode,
                virtual_vram_gb,
                donor_device,
                expert_mode_allocations,
                eject_models,
                lora_mode if supports_lora else "merged",
                plan,
            )
            return hashlib.sha256(repr(settings).encode()).hexdigest()

        def override(
            self,
            *args,
            device=None,
            offload_mode=None,
            virtual_vram_gb=0.0,
            donor_device="cpu",
            expert_mode_allocations="",
            eject_models=False,
            lora_mode="auto",
            plan=None,
            **kwargs,
        ):
            if plan is not None:
                (
                    device,
                    offload_mode,
                    virtual_vram_gb,
                    donor_device,
                    expert_mode_allocations,
                    eject_models,
                    lora_mode,
                ) = resolve_plan_role(
                    plan,
                    plan_role,
                    device=device,
                    offload_mode=offload_mode,
                    virtual_vram_gb=virtual_vram_gb,
                    donor_device=donor_device,
                    expert_mode_allocations=expert_mode_allocations,
                    eject_models=eject_models,
                    lora_mode=lora_mode,
                )
            with selected(device) as target:
                if default_device_kwarg:
                    kwargs["device"] = "default"
                mode = resolve_mode(lora_mode) if supports_lora else "merged"
                allocation = resolve_offload_allocation(
                    target,
                    offload_mode=offload_mode,
                    virtual_vram_gb=virtual_vram_gb,
                    donor_device=donor_device,
                    expert_mode_allocations=expert_mode_allocations,
                )
                fn = getattr(super(), cls.FUNCTION)
                if not allocation:
                    guard = (
                        cuda_device_guard(target, reason=cls.FUNCTION)
                        if device is None and not encoder
                        else nullcontext()
                    )
                    with guard:
                        return (yield fn, args, kwargs)
                if native_switch:
                    kwargs["disable_dynamic"] = True
                out = static_output((yield fn, args, kwargs))
                return _register_split(
                    out,
                    allocation,
                    encoder=encoder,
                    eject_models=eject_models,
                    lora_mode=mode,
                )

    UnifiedNodeOverride.override = adapt_loader_execution(
        cls, UnifiedNodeOverride.override, direct_model=direct_model
    )
    return UnifiedNodeOverride


def override_class(
    cls,
    *,
    direct_model=False,
    sharding=True,
    supports_lora=True,
    category="multigpu/core",
    plan_role="unet",
):
    return _standard_loader(
        cls,
        direct_model=direct_model,
        sharding=sharding,
        supports_lora=supports_lora,
        category=category,
        plan_role=plan_role,
    )


def override_class_clip(
    cls,
    *,
    sharding=True,
    supports_lora=True,
    category="multigpu/core",
    plan_role="clip",
):
    return _standard_loader(
        cls,
        encoder=True,
        default_device_kwarg=True,
        sharding=sharding,
        supports_lora=supports_lora,
        category=category,
        plan_role=plan_role,
    )


def override_class_clip_no_device(
    cls,
    *,
    sharding=True,
    supports_lora=True,
    category="multigpu/core",
    plan_role="clip",
):
    return _standard_loader(
        cls,
        encoder=True,
        sharding=sharding,
        supports_lora=supports_lora,
        category=category,
        plan_role=plan_role,
    )


def override_class_offload(
    cls,
    *,
    text_encoder=False,
    category="multigpu/core",
    plan_role: str | None = None,
):
    """Also select the text encoder for providers loading both components."""
    from .. import (
        cuda_device_guard,
        get_current_unet_offload_device,
        set_current_unet_offload_device,
    )

    cls = _normalize_provider(cls)
    selected = _device_scope()
    select_encoder = _device_scope(encoder=True) if text_encoder else None
    resolved_role = plan_role or ("clip" if text_encoder else "aux")

    class NodeOverride(cls):
        @classmethod
        def INPUT_TYPES(node_cls):
            inputs, devices = _device_inputs(cls)
            inputs["optional"]["offload_device"] = (devices, {"default": "cpu"})
            inputs["optional"]["plan"] = plan_socket_input()
            return inputs

        CATEGORY = category
        PLAN_ROLE = resolved_role
        FUNCTION = "override"

        def override(self, *args, device=None, offload_device=None, plan=None, **kwargs):
            if plan is not None:
                device = resolve_plan_role(plan, resolved_role, device=device)[0]
            previous = get_current_unet_offload_device()
            encoder_scope = select_encoder(device) if select_encoder else nullcontext()
            with selected(device) as target, encoder_scope:
                try:
                    if offload_device is not None:
                        set_current_unet_offload_device(offload_device)
                    guard = (
                        cuda_device_guard(target, reason=cls.FUNCTION)
                        if device is None
                        else nullcontext()
                    )
                    with guard:
                        return (yield getattr(super(), cls.FUNCTION), args, kwargs)
                finally:
                    set_current_unet_offload_device(previous)

    NodeOverride.override = adapt_loader_execution(cls, NodeOverride.override)
    return NodeOverride
