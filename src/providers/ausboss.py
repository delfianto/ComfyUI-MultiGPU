"""MultiGPU and DisTorch2 adapters for ausboss-nodes (FlashVSR 1.3B and LaMa Inpaint)."""

import hashlib
import inspect
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from threading import RLock
from typing import Any

import nodes
import torch

from ..distorch.compatibility import (
    fixed_allocation,
    offload_mode_input,
    plan_socket_input,
    resolve_offload_allocation,
    resolve_plan_role,
    static_output,
)
from ..distorch.donor_memory import allocation_scope
from ..distorch.safetensors import register_patched_safetensor_modelpatcher
from ..runtime.devices import get_device_list
from ..runtime.routing import route_output

_ausboss_lock = RLock()


def _default_device() -> tuple[list[str], str]:
    devices = get_device_list()
    return devices, (devices[1] if len(devices) > 1 else devices[0])


def _resolve_helper_module(
    provider_cls: Any, helper_fn_name: str, fallback_submodule: str, marker_attr: str
) -> Any:
    provider_mod = inspect.getmodule(provider_cls)
    if provider_mod is None:
        return None
    helper_fn = getattr(provider_mod, helper_fn_name, None)
    fn_mod = inspect.getmodule(helper_fn) if helper_fn is not None else None
    if fn_mod is not None and hasattr(fn_mod, marker_attr):
        return fn_mod
    pkg = getattr(provider_mod, "__package__", None)
    if pkg:
        candidate = sys.modules.get(f"{pkg}.{fallback_submodule}")
        if candidate is not None and hasattr(candidate, marker_attr):
            return candidate
    return fn_mod


@contextmanager
def _flashvsr_placement_scope(
    provider_cls: Any,
    target_device: str,
    *,
    allocation: str = "",
    eject_models: bool = True,
):
    from .. import multigpu_runtime_device_guard

    helpers_mod = _resolve_helper_module(
        provider_cls, "run_flashvsr", "_flashvsr_helpers", "load_flashvsr"
    )
    resolved_dev = torch.device(target_device)

    with ExitStack() as stack:
        stack.enter_context(_ausboss_lock)
        stack.enter_context(multigpu_runtime_device_guard(target_device, reason="FlashVSR"))

        if helpers_mod is not None:
            loaded_cache = getattr(helpers_mod, "_loaded", None)
            if isinstance(loaded_cache, dict):
                cached_patcher = loaded_cache.get("patcher")
                cached_alloc = loaded_cache.get("_mgpu_alloc", "")
                if cached_patcher is not None and (
                    torch.device(cached_patcher.load_device) != resolved_dev
                    or cached_alloc != allocation
                ):
                    loaded_cache.clear()

            orig_load: Callable[..., Any] | None = getattr(helpers_mod, "load_flashvsr", None)
            orig_upscale: Callable[..., Any] | None = getattr(helpers_mod, "upscale_frames", None)
            active_holder: dict[str, Any] = {"patcher": None}

            if orig_load is not None:

                def _placed_load_flashvsr(path: str, dtype: torch.dtype | None = None):
                    req_dtype = (
                        torch.float32 if (resolved_dev.type == "cpu" and dtype is None) else dtype
                    )
                    patcher, out_dtype = orig_load(path, dtype=req_dtype)
                    if allocation:
                        patcher = static_output((patcher,))[0]
                    patcher = route_output(patcher, str(resolved_dev))
                    if allocation:
                        patcher._distorch_v2_meta = {
                            "full_allocation": allocation,
                            "eject_models": eject_models,
                            "lora_mode": "merged",
                        }
                        register_patched_safetensor_modelpatcher(patcher)
                    if isinstance(loaded_cache, dict):
                        loaded_cache["patcher"] = patcher
                        loaded_cache["dtype"] = out_dtype
                        loaded_cache["_mgpu_alloc"] = allocation
                    active_holder["patcher"] = patcher
                    return patcher, out_dtype

                stack.callback(setattr, helpers_mod, "load_flashvsr", orig_load)
                setattr(helpers_mod, "load_flashvsr", _placed_load_flashvsr)

            if callable(orig_upscale):

                def _placed_upscale_frames(*u_args, **u_kwargs):
                    patcher = active_holder["patcher"]
                    if patcher is None and isinstance(loaded_cache, dict):
                        patcher = loaded_cache.get("patcher")
                    if patcher is not None:
                        with allocation_scope(patcher):
                            return orig_upscale(*u_args, **u_kwargs)
                    return orig_upscale(*u_args, **u_kwargs)

                stack.callback(setattr, helpers_mod, "upscale_frames", orig_upscale)
                setattr(helpers_mod, "upscale_frames", _placed_upscale_frames)

        yield


class AusBossFlashVSRUpscaleMultiGPU:
    """Delegate FlashVSR 1.3B video super-resolution to ausboss-nodes with GPU/CPU placement and sharding."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["AUSBOSS_NODES_FlashVSRUpscale"]

    @classmethod
    def INPUT_TYPES(cls):
        base = cls._provider().INPUT_TYPES().copy()
        devices, default_dev = _default_device()
        optional = base.get("optional", {}).copy()
        optional["device"] = (
            devices,
            {"default": default_dev, "tooltip": "Target device for FlashVSR 1.3B inference."},
        )
        optional["offload_mode"] = offload_mode_input()
        optional["virtual_vram_gb"] = (
            "FLOAT",
            {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
        )
        optional["donor_device"] = (devices, {"default": "cpu"})
        optional["expert_mode_allocations"] = (
            "STRING",
            {
                "multiline": False,
                "default": "",
                "tooltip": "Optional expert DisTorch2 allocation string for FlashVSR 1.3B.",
            },
        )
        optional["eject_models"] = ("BOOLEAN", {"default": False})
        optional["plan"] = plan_socket_input()
        base["optional"] = optional
        return base

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "upscale"
    CATEGORY = "multigpu/ecosystem/ausboss"
    PLAN_ROLE = "aux"
    TITLE = "FlashVSR 1.3B Upscale (MultiGPU)"

    @classmethod
    def IS_CHANGED(
        cls,
        *_args,
        device=None,
        offload_mode="auto",
        virtual_vram_gb=0.0,
        donor_device="cpu",
        expert_mode_allocations="",
        eject_models=False,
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
            plan,
        )
        return hashlib.sha256(repr(settings).encode()).hexdigest()

    def upscale(
        self,
        *args,
        device=None,
        offload_mode=None,
        virtual_vram_gb=0.0,
        donor_device="cpu",
        expert_mode_allocations="",
        eject_models=False,
        plan=None,
        **kwargs,
    ):
        if plan is not None:
            device = resolve_plan_role(plan, "aux", device=device)[0]
        _, default_dev = _default_device()
        target = str(device or default_dev)
        allocation = resolve_offload_allocation(
            target,
            offload_mode=offload_mode,
            virtual_vram_gb=virtual_vram_gb,
            donor_device=donor_device,
            expert_mode_allocations=expert_mode_allocations,
        )
        provider_cls = self._provider()
        fn_name = getattr(provider_cls, "FUNCTION", "upscale")
        with _flashvsr_placement_scope(
            provider_cls,
            target,
            allocation=allocation,
            eject_models=eject_models,
        ):
            return getattr(provider_cls(), fn_name)(*args, **kwargs)


class AusBossFlashVSRUpscaleDisTorch2MultiGPU(AusBossFlashVSRUpscaleMultiGPU):
    """Legacy DisTorch2 alias for FlashVSR 1.3B video super-resolution."""

    @classmethod
    def INPUT_TYPES(cls):
        base = cls._provider().INPUT_TYPES().copy()
        devices, default_dev = _default_device()
        optional = base.get("optional", {}).copy()
        optional["compute_device"] = (devices, {"default": default_dev})
        optional["virtual_vram_gb"] = (
            "FLOAT",
            {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
        )
        optional["donor_device"] = (devices, {"default": "cpu"})
        optional["expert_mode_allocations"] = (
            "STRING",
            {
                "multiline": False,
                "default": "",
                "tooltip": "Optional expert DisTorch2 allocation string for FlashVSR 1.3B.",
            },
        )
        optional["eject_models"] = ("BOOLEAN", {"default": False})
        base["optional"] = optional
        return base

    CATEGORY = "multigpu/legacy"
    DEPRECATED = True
    TITLE = "FlashVSR Upscale (DisTorch2)"

    @classmethod
    def IS_CHANGED(
        cls,
        *_args,
        compute_device=None,
        virtual_vram_gb=0.0,
        donor_device="cpu",
        expert_mode_allocations="",
        eject_models=False,
        **_kwargs,
    ):
        settings = (
            compute_device,
            virtual_vram_gb,
            donor_device,
            expert_mode_allocations,
            eject_models,
        )
        return hashlib.sha256(repr(settings).encode()).hexdigest()

    def upscale(
        self,
        *args,
        compute_device=None,
        virtual_vram_gb=0.0,
        donor_device="cpu",
        expert_mode_allocations="",
        eject_models=False,
        **kwargs,
    ):
        _, default_dev = _default_device()
        target = str(compute_device or default_dev)
        allocation = fixed_allocation(
            target, virtual_vram_gb, donor_device, expert_mode_allocations
        )
        provider_cls = self._provider()
        fn_name = getattr(provider_cls, "FUNCTION", "upscale")
        with _flashvsr_placement_scope(
            provider_cls,
            target,
            allocation=allocation,
            eject_models=eject_models,
        ):
            return getattr(provider_cls(), fn_name)(*args, **kwargs)


class AusBossLaMaInpaintMultiGPU:
    """Delegate LaMa object/watermark inpainting to ausboss-nodes with GPU/CPU placement."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["AUSBOSS_NODES_LaMaInpaint"]

    @classmethod
    def INPUT_TYPES(cls):
        base = cls._provider().INPUT_TYPES().copy()
        devices, default_dev = _default_device()
        optional = base.get("optional", {}).copy()
        optional["device"] = (
            devices,
            {"default": default_dev, "tooltip": "Target device for LaMa batch inpainting."},
        )
        optional["plan"] = plan_socket_input()
        base["optional"] = optional
        return base

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "inpaint"
    CATEGORY = "multigpu/ecosystem/ausboss"
    PLAN_ROLE = "aux"
    TITLE = "LaMa Inpaint (MultiGPU)"

    @classmethod
    def VALIDATE_INPUTS(cls, model, **_kwargs):
        validator = getattr(cls._provider(), "VALIDATE_INPUTS", None)
        if callable(validator):
            return validator(model=model)
        return True

    def __init__(self):
        self._delegate = None

    def inpaint(self, *args, device=None, plan=None, **kwargs):
        from .. import multigpu_runtime_device_guard

        if plan is not None:
            device = resolve_plan_role(plan, "aux", device=device)[0]
        _, default_dev = _default_device()
        target = str(device or default_dev)
        resolved_dev = torch.device(target)
        provider_cls = self._provider()
        if self._delegate is None:
            self._delegate = provider_cls()
        helpers_mod = _resolve_helper_module(
            provider_cls, "run_lama_inpaint", "_lama_helpers", "comfy_torch_device"
        )
        fn_name = getattr(provider_cls, "FUNCTION", "inpaint")

        with ExitStack() as stack:
            stack.enter_context(_ausboss_lock)
            stack.enter_context(multigpu_runtime_device_guard(target, reason="LaMaInpaint"))
            if helpers_mod is not None and callable(
                getattr(helpers_mod, "comfy_torch_device", None)
            ):
                orig_dev_fn = helpers_mod.comfy_torch_device
                stack.callback(setattr, helpers_mod, "comfy_torch_device", orig_dev_fn)
                setattr(helpers_mod, "comfy_torch_device", lambda: resolved_dev)
            return getattr(self._delegate, fn_name)(*args, **kwargs)


def load_ausboss_nodes():
    return {
        "AUSBOSS_NODES_FlashVSRUpscaleMultiGPU": AusBossFlashVSRUpscaleMultiGPU,
        "AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU": AusBossFlashVSRUpscaleDisTorch2MultiGPU,
        "AUSBOSS_NODES_LaMaInpaintMultiGPU": AusBossLaMaInpaintMultiGPU,
    }
