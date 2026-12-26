"""MultiGPU placement adapter for ComfyUI-llama-cpp_vllm."""

import inspect
from contextlib import ExitStack
from contextvars import ContextVar
from threading import RLock
from typing import Any

import nodes

from ..distorch.compatibility import plan_socket_input, resolve_plan_role
from ..runtime.devices import get_device_list

_SPLIT_MODES: dict[str, int] = {
    "none": 0,
    "layer": 1,
    "row": 2,
    "tensor": 3,
}
_SPLIT_OPTIONS = ["auto", "none", "layer", "row", "tensor"]
_llama_lock = RLock()
_active_placement: ContextVar[dict[str, Any] | None] = ContextVar(
    "multigpu.llama_cpp_placement", default=None
)


def _parse_tensor_split(raw: str) -> list[float]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return []
    weights = [float(part.strip()) for part in cleaned.split(",") if part.strip()]
    if not weights or any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError(
            f"tensor_split expects comma-separated nonnegative numbers with positive sum, got {raw!r}"
        )
    return weights


def _normalize_placement(
    device: str | None, split_mode: str, tensor_split: str, n_cpu_moe: int
) -> dict[str, Any]:
    devices = get_device_list()
    default_dev = devices[1] if len(devices) > 1 else devices[0]
    resolved_device = str(device or default_dev)
    if split_mode not in _SPLIT_OPTIONS:
        raise ValueError(f"Unknown llama.cpp split_mode {split_mode!r}")
    weights = _parse_tensor_split(tensor_split)
    if n_cpu_moe < 0:
        raise ValueError(f"n_cpu_moe must be nonnegative, got {n_cpu_moe}")
    return {
        "device": resolved_device,
        "split_mode": split_mode,
        "tensor_split": weights,
        "n_cpu_moe": int(n_cpu_moe),
    }


def _apply_llama_kwargs(
    llama_cls: Any, kwargs: dict[str, Any], placement: dict[str, Any]
) -> dict[str, Any]:
    updated = dict(kwargs)
    target = placement["device"]
    weights: list[float] = placement["tensor_split"]
    mode_name: str = placement["split_mode"]
    n_cpu_moe: int = placement["n_cpu_moe"]

    try:
        params = inspect.signature(llama_cls.__init__).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = True

    def supports(param_name: str) -> bool:
        return accepts_var_kw or param_name in params

    if target == "cpu":
        updated["n_gpu_layers"] = 0
        if supports("split_mode"):
            updated["split_mode"] = 0
    elif target.startswith("cuda:"):
        gpu_index = int(target.split(":", 1)[1])
        if supports("main_gpu"):
            updated["main_gpu"] = gpu_index
        resolved_mode = (1 if weights else 0) if mode_name == "auto" else _SPLIT_MODES[mode_name]
        if supports("split_mode"):
            updated["split_mode"] = resolved_mode
        if weights and supports("tensor_split"):
            updated["tensor_split"] = list(weights)

    if n_cpu_moe > 0:
        if supports("n_cpu_moe"):
            updated["n_cpu_moe"] = n_cpu_moe
        if supports("cpu_moe"):
            updated["cpu_moe"] = True
    return updated


def _ensure_storage_hook(provider_module: Any) -> Any:
    storage_cls = getattr(provider_module, "LLAMA_CPP_STORAGE", None)
    if storage_cls is None or getattr(storage_cls, "_mgpu_hooked", False):
        return storage_cls

    original_load_model = storage_cls.load_model

    def placed_load_model(config: dict[str, Any]):
        inline_placement = config.get("_mgpu_placement")
        placement = inline_placement or _active_placement.get()
        clean_config = (
            {k: v for k, v in config.items() if k != "_mgpu_placement"}
            if inline_placement is not None
            else config
        )
        if placement is None:
            storage_cls._mgpu_current_placement = None
            return original_load_model(clean_config)

        from .. import cuda_device_guard

        target_device = placement["device"]
        with ExitStack() as stack:
            stack.enter_context(_llama_lock)
            stack.enter_context(cuda_device_guard(target_device, reason="llama_cpp"))
            original_llama = getattr(provider_module, "Llama", None)
            if callable(original_llama):

                def _placed_llama(*args, **kwargs):
                    return original_llama(
                        *args, **_apply_llama_kwargs(original_llama, kwargs, placement)
                    )

                stack.callback(setattr, provider_module, "Llama", original_llama)
                setattr(provider_module, "Llama", _placed_llama)

            if target_device == "cpu":
                for attr_name in dir(provider_module):
                    if not attr_name.endswith("ChatHandler"):
                        continue
                    handler_cls = getattr(provider_module, attr_name, None)
                    if not inspect.isclass(handler_cls):
                        continue
                    try:
                        h_params = inspect.signature(handler_cls.__init__).parameters
                        supports_use_gpu = "use_gpu" in h_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in h_params.values()
                        )
                    except (TypeError, ValueError):
                        supports_use_gpu = False
                    if not supports_use_gpu:
                        continue

                    def _cpu_handler(*h_args, _cls=handler_cls, **h_kwargs):
                        h_kwargs.setdefault("use_gpu", False)
                        return _cls(*h_args, **h_kwargs)

                    stack.callback(setattr, provider_module, attr_name, handler_cls)
                    setattr(provider_module, attr_name, _cpu_handler)

            result = original_load_model(clean_config)
            storage_cls._mgpu_current_placement = placement
            return result

    storage_cls.load_model = staticmethod(placed_load_model)
    storage_cls._mgpu_hooked = True
    return storage_cls


class LlamaCppModelLoaderMultiGPU:
    """Delegate schema and model lifecycle to ComfyUI-llama-cpp_vllm with GPU placement controls."""

    @classmethod
    def _provider(cls):
        return nodes.NODE_CLASS_MAPPINGS["llama_cpp_model_loader"]

    @classmethod
    def INPUT_TYPES(cls):
        base = cls._provider().INPUT_TYPES().copy()
        devices = get_device_list()
        default_dev = devices[1] if len(devices) > 1 else devices[0]
        optional = base.get("optional", {}).copy()
        optional["device"] = (
            devices,
            {
                "default": default_dev,
                "tooltip": "Target device for llama.cpp GGUF layers and multimodal projector.",
            },
        )
        optional["split_mode"] = (
            list(_SPLIT_OPTIONS),
            {
                "default": "auto",
                "tooltip": "auto pins to the selected GPU unless tensor_split is set; layer/row/tensor enable multi-GPU splitting.",
            },
        )
        optional["tensor_split"] = (
            "STRING",
            {
                "default": "",
                "multiline": False,
                "tooltip": "Comma-separated GPU weights across visible CUDA devices (e.g. '0,1' or '30,70'). Empty keeps layers on the selected GPU.",
            },
        )
        optional["n_cpu_moe"] = (
            "INT",
            {
                "default": 0,
                "min": 0,
                "max": 256,
                "step": 1,
                "tooltip": "Number of MoE expert layers to keep on CPU RAM (0 keeps native behavior).",
            },
        )
        optional["plan"] = plan_socket_input()
        base["optional"] = optional
        return base

    RETURN_TYPES = ("LLAMACPPMODEL",)
    RETURN_NAMES = ("llama_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "multigpu/ecosystem/llama_cpp"
    PLAN_ROLE = "clip"
    TITLE = "Llama-cpp Model Loader (MultiGPU)"

    def loadmodel(
        self,
        *args,
        device=None,
        split_mode="auto",
        tensor_split="",
        n_cpu_moe=0,
        plan=None,
        **kwargs,
    ):
        if plan is not None:
            device = resolve_plan_role(plan, "clip", device=device)[0]
        placement = _normalize_placement(device, split_mode, tensor_split, n_cpu_moe)
        provider_cls = self._provider()
        provider_module = inspect.getmodule(provider_cls)
        storage_cls = _ensure_storage_hook(provider_module) if provider_module is not None else None

        with _llama_lock:
            if (
                storage_cls is not None
                and getattr(storage_cls, "llm", None) is not None
                and getattr(storage_cls, "_mgpu_current_placement", None) != placement
            ):
                storage_cls.current_config = None

            token = _active_placement.set(placement)
            try:
                fn = getattr(provider_cls(), getattr(provider_cls, "FUNCTION", "loadmodel"))
                out = fn(*args, **kwargs)
            finally:
                _active_placement.reset(token)

        config_out = out[0]
        if isinstance(config_out, dict):
            return ({**config_out, "_mgpu_placement": placement}, *out[1:])
        return out


def load_llama_cpp_nodes():
    return {
        "llama_cpp_model_loaderMultiGPU": LlamaCppModelLoaderMultiGPU,
    }
