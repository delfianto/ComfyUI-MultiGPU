"""Unified all-in-one Pipeline Loader (UNet/GGUF + 1-4 CLIP/GGUF + VAE + Hardware Sync)."""

import hashlib
from typing import Any

import folder_paths
import nodes

from ..distorch.compatibility import (
    offload_mode_input,
    plan_socket_input,
    resolve_offload_allocation,
    resolve_plan_role,
)
from ..distorch.lora_policy import lora_mode_input, resolve_mode
from ..runtime.devices import get_device_list
from .factories import (
    override_class,
    override_class_clip,
    override_class_clip_no_device,
)

_ENCODER_COUNTS = ["1", "2", "3", "4", "none"]
_DEFAULT_WEIGHT_DTYPES = ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]
_FALLBACK_CLIP_TYPES = [
    "stable_diffusion",
    "stable_cascade",
    "sd3",
    "stable_audio",
    "mochi",
    "ltxv",
    "pixart",
    "cosmos",
    "lumina2",
    "wan",
    "hidream",
    "chroma",
    "ace",
    "omnigen2",
    "qwen_image",
    "hunyuan_image",
    "flux",
    "flux2",
    "ovis",
    "krea2",
    "sdxl",
]

_STD_CLIP_LOADERS = {
    1: ("CLIPLoader", True, True),
    2: ("DualCLIPLoader", True, True),
    3: ("TripleCLIPLoader", False, False),
    4: ("QuadrupleCLIPLoader", False, False),
}
_GGUF_CLIP_LOADERS = {
    1: ("CLIPLoaderGGUF", True),
    2: ("DualCLIPLoaderGGUF", True),
    3: ("TripleCLIPLoaderGGUF", False),
    4: ("QuadrupleCLIPLoaderGGUF", False),
}


def _safe_filenames(*categories: str) -> list[str]:
    seen: set[str] = set()
    items: list[str] = []
    for category in categories:
        try:
            names = folder_paths.get_filename_list(category)
        except Exception:
            names = []
        for name in names or ():
            text = str(name)
            if text not in seen:
                seen.add(text)
                items.append(text)
    return items


def _unet_choices() -> list[str]:
    categories = ["diffusion_models", "unet"]
    if "UnetLoaderGGUF" in nodes.NODE_CLASS_MAPPINGS:
        categories.append("unet_gguf")
    choices = _safe_filenames(*categories)
    return choices or ["none"]


def _weight_dtype_choices() -> list[str]:
    unet_cls = nodes.NODE_CLASS_MAPPINGS.get("UNETLoader")
    if unet_cls is not None and callable(getattr(unet_cls, "INPUT_TYPES", None)):
        raw = unet_cls.INPUT_TYPES().get("required", {}).get("weight_dtype")
        if isinstance(raw, tuple) and raw and isinstance(raw[0], (list, tuple)) and raw[0]:
            return [str(item) for item in raw[0]]
    return list(_DEFAULT_WEIGHT_DTYPES)


def _clip_choices() -> list[str]:
    categories = ["text_encoders", "clip"]
    if any(name in nodes.NODE_CLASS_MAPPINGS for name, _ in _GGUF_CLIP_LOADERS.values()):
        categories.append("clip_gguf")
    choices = _safe_filenames(*categories)
    return choices or ["none"]


def _clip_type_choices() -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for loader_name in ("CLIPLoader", "DualCLIPLoader"):
        cls = nodes.NODE_CLASS_MAPPINGS.get(loader_name)
        if cls is None or not callable(getattr(cls, "INPUT_TYPES", None)):
            continue
        raw = cls.INPUT_TYPES().get("required", {}).get("type")
        if isinstance(raw, tuple) and raw and isinstance(raw[0], (list, tuple)):
            for item in raw[0]:
                label = str(item)
                if label not in seen:
                    seen.add(label)
                    ordered.append(label)
    return ordered or list(_FALLBACK_CLIP_TYPES)


def _vae_choices() -> list[str]:
    choices = _safe_filenames("vae")
    if "none" not in choices:
        choices.append("none")
    return choices


def _clone_if_possible(value: Any) -> Any:
    if value is None:
        return None
    clone_fn = getattr(value, "clone", None)
    return clone_fn() if callable(clone_fn) else value


class UNETLoaderPipelineMultiGPU:
    """Unified sectioned loader for diffusion weights, 1-4 text encoders, VAE, and MultiGPU hardware sync."""

    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        primary_gpu = devices[1] if len(devices) > 1 else devices[0]
        secondary_gpu = devices[2] if len(devices) > 2 else primary_gpu
        clip_files = _clip_choices()
        default_clip = clip_files[0]
        clip_types = _clip_type_choices()

        return {
            "required": {
                # --- Section 1: Weight (Diffusion / UNet) ---
                "unet_name": (
                    _unet_choices(),
                    {
                        "tooltip": "Diffusion model (.safetensors or .gguf when ComfyUI-GGUF is installed)."
                    },
                ),
                "weight_dtype": (
                    _weight_dtype_choices(),
                    {
                        "default": "default",
                        "tooltip": "Inference weight dtype for safetensors UNets.",
                    },
                ),
                "unet_device": (
                    devices,
                    {"default": primary_gpu, "tooltip": "Compute device for the diffusion model."},
                ),
                "unet_offload_mode": offload_mode_input(default="auto"),
                "unet_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "unet_donor_device": (devices, {"default": "cpu"}),
                "unet_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                # --- Section 2: Text Encoder (1-4 CLIP / VLM / GGUF) ---
                "encoder_count": (
                    list(_ENCODER_COUNTS),
                    {
                        "default": "1",
                        "tooltip": "Number of text encoders to load (1=CLIPLoader, 2=DualCLIP, 3=TripleCLIP, 4=QuadrupleCLIP, none=skip).",
                    },
                ),
                "clip_name": (
                    clip_files,
                    {
                        "default": default_clip,
                        "tooltip": "Primary text encoder (.safetensors or .gguf).",
                    },
                ),
                "clip_name2": (clip_files, {"default": default_clip}),
                "clip_name3": (clip_files, {"default": default_clip}),
                "clip_name4": (clip_files, {"default": default_clip}),
                "type": (
                    clip_types,
                    {"default": clip_types[0], "tooltip": "Text encoder architecture type."},
                ),
                "clip_device": (
                    devices,
                    {"default": secondary_gpu, "tooltip": "Target device for text encoder(s)."},
                ),
                "clip_offload_mode": offload_mode_input(default="auto"),
                "clip_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "clip_donor_device": (devices, {"default": "cpu"}),
                "clip_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                # --- Section 3: VAE (Decoder / Encoder) ---
                "vae_name": (
                    _vae_choices(),
                    {"tooltip": "Image or video VAE ('none' skips VAE loading)."},
                ),
                "vae_device": (
                    devices,
                    {"default": secondary_gpu, "tooltip": "Target device for VAE encode/decode."},
                ),
                "vae_offload_mode": offload_mode_input(default="auto"),
                "vae_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "vae_donor_device": (devices, {"default": "cpu"}),
                "vae_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                # --- Section 4: Sync & Auxiliary ---
                "auto_sync_canvas": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically sync aux_device (and extra loaders) across unpinned MultiGPU nodes on this canvas.",
                    },
                ),
                "aux_device": (
                    devices,
                    {
                        "default": secondary_gpu,
                        "tooltip": "Default device for auxiliary MultiGPU nodes (FaceDetailer YOLO/SAM, CLIP Vision, ControlNet, upscalers).",
                    },
                ),
                "eject_models": ("BOOLEAN", {"default": False}),
                "lora_mode": lora_mode_input(),
            },
            "optional": {
                "plan": plan_socket_input(),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "MULTIGPU_PLAN")
    RETURN_NAMES = ("MODEL", "CLIP", "VAE", "plan")
    FUNCTION = "load_pipeline"
    CATEGORY = "multigpu/core"
    PLAN_ROLE = "checkpoint"
    TITLE = "Load Pipeline (MultiGPU)"
    SEARCH_ALIASES = [
        "pipeline loader",
        "unified loader",
        "all in one loader",
        "load stack",
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
    ]

    def __init__(self):
        self._component_cache: dict[str, tuple[tuple[Any, ...], Any]] = {}

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return hashlib.sha256(repr((args, sorted(kwargs.items()))).encode()).hexdigest()

    def _cached_or_load(self, role: str, key: tuple[Any, ...], loader_fn):
        cached = self._component_cache.get(role)
        if cached is not None and cached[0] == key:
            return _clone_if_possible(cached[1])
        loaded = loader_fn()
        self._component_cache[role] = (key, loaded)
        return _clone_if_possible(loaded)

    @staticmethod
    def _load_unet_component(
        unet_name: str,
        weight_dtype: str,
        device: str,
        offload_mode: str,
        virtual_vram_gb: float,
        donor_device: str,
        expert_mode_allocations: str,
        eject_models: bool,
        lora_mode: str,
    ):
        if unet_name == "none":
            return None
        is_gguf = unet_name.lower().endswith(".gguf")
        if is_gguf:
            gguf_cls = nodes.NODE_CLASS_MAPPINGS.get("UnetLoaderGGUF")
            if gguf_cls is None:
                raise RuntimeError(
                    f"Cannot load GGUF diffusion model {unet_name!r}: ComfyUI-GGUF is not installed."
                )
            wrapped = override_class(gguf_cls)
            (model,) = wrapped().override(
                unet_name,
                device=device,
                offload_mode=offload_mode,
                virtual_vram_gb=virtual_vram_gb,
                donor_device=donor_device,
                expert_mode_allocations=expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            return model

        unet_cls = nodes.NODE_CLASS_MAPPINGS["UNETLoader"]
        wrapped = override_class(unet_cls)
        (model,) = wrapped().override(
            unet_name,
            weight_dtype,
            device=device,
            offload_mode=offload_mode,
            virtual_vram_gb=virtual_vram_gb,
            donor_device=donor_device,
            expert_mode_allocations=expert_mode_allocations,
            eject_models=eject_models,
            lora_mode=lora_mode,
        )
        return model

    @staticmethod
    def _load_clip_component(
        encoder_count: str,
        names: tuple[str, ...],
        clip_type: str,
        device: str,
        offload_mode: str,
        virtual_vram_gb: float,
        donor_device: str,
        expert_mode_allocations: str,
        eject_models: bool,
        lora_mode: str,
    ):
        if encoder_count == "none":
            return None
        count = int(encoder_count)
        selected_names = names[:count]
        if any(not item or item == "none" for item in selected_names):
            raise ValueError(
                f"encoder_count={encoder_count!r} requires {count} non-'none' clip_name selections; got {selected_names!r}"
            )

        use_gguf = any(item.lower().endswith(".gguf") for item in selected_names)
        if use_gguf:
            gguf_name, takes_type = _GGUF_CLIP_LOADERS[count]
            gguf_cls = nodes.NODE_CLASS_MAPPINGS.get(gguf_name)
            if gguf_cls is None:
                raise RuntimeError(
                    f"Cannot load GGUF text encoder {selected_names!r}: {gguf_name} is not installed."
                )
            wrapped = override_class_clip_no_device(gguf_cls)
            pos_args = (*selected_names, clip_type) if takes_type else selected_names
        else:
            std_name, takes_type, has_device_kw = _STD_CLIP_LOADERS[count]
            std_cls = nodes.NODE_CLASS_MAPPINGS[std_name]
            factory = override_class_clip if has_device_kw else override_class_clip_no_device
            wrapped = factory(std_cls)
            pos_args = (*selected_names, clip_type) if takes_type else selected_names

        (clip,) = wrapped().override(
            *pos_args,
            device=device,
            offload_mode=offload_mode,
            virtual_vram_gb=virtual_vram_gb,
            donor_device=donor_device,
            expert_mode_allocations=expert_mode_allocations,
            eject_models=eject_models,
            lora_mode=lora_mode,
        )
        return clip

    @staticmethod
    def _load_vae_component(
        vae_name: str,
        device: str,
        offload_mode: str,
        virtual_vram_gb: float,
        donor_device: str,
        expert_mode_allocations: str,
        eject_models: bool,
    ):
        if not vae_name or vae_name == "none":
            return None
        vae_cls = nodes.NODE_CLASS_MAPPINGS["VAELoader"]
        wrapped = override_class(vae_cls, supports_lora=False, plan_role="vae")
        (vae,) = wrapped().override(
            vae_name,
            device=device,
            offload_mode=offload_mode,
            virtual_vram_gb=virtual_vram_gb,
            donor_device=donor_device,
            expert_mode_allocations=expert_mode_allocations,
            eject_models=eject_models,
        )
        return vae

    def load_pipeline(
        self,
        unet_name,
        weight_dtype="default",
        unet_device="cpu",
        unet_offload_mode="auto",
        unet_virtual_vram_gb=0.0,
        unet_donor_device="cpu",
        unet_expert_mode_allocations="",
        encoder_count="1",
        clip_name="none",
        clip_name2="none",
        clip_name3="none",
        clip_name4="none",
        type="stable_diffusion",
        clip_device="cpu",
        clip_offload_mode="auto",
        clip_virtual_vram_gb=0.0,
        clip_donor_device="cpu",
        clip_expert_mode_allocations="",
        vae_name="none",
        vae_device="cpu",
        vae_offload_mode="auto",
        vae_virtual_vram_gb=0.0,
        vae_donor_device="cpu",
        vae_expert_mode_allocations="",
        auto_sync_canvas=True,
        aux_device="cpu",
        eject_models=False,
        lora_mode="auto",
        plan=None,
    ):
        _ = auto_sync_canvas
        if plan is not None:
            (
                unet_device,
                unet_offload_mode,
                unet_virtual_vram_gb,
                unet_donor_device,
                unet_expert_mode_allocations,
                eject_models,
                lora_mode,
            ) = resolve_plan_role(
                plan,
                "unet",
                device=unet_device,
                offload_mode=unet_offload_mode,
                virtual_vram_gb=unet_virtual_vram_gb,
                donor_device=unet_donor_device,
                expert_mode_allocations=unet_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            (
                clip_device,
                clip_offload_mode,
                clip_virtual_vram_gb,
                clip_donor_device,
                clip_expert_mode_allocations,
                _,
                _,
            ) = resolve_plan_role(
                plan,
                "clip",
                device=clip_device,
                offload_mode=clip_offload_mode,
                virtual_vram_gb=clip_virtual_vram_gb,
                donor_device=clip_donor_device,
                expert_mode_allocations=clip_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            (
                vae_device,
                vae_offload_mode,
                vae_virtual_vram_gb,
                vae_donor_device,
                vae_expert_mode_allocations,
                _,
                _,
            ) = resolve_plan_role(
                plan,
                "vae",
                device=vae_device,
                offload_mode=vae_offload_mode,
                virtual_vram_gb=vae_virtual_vram_gb,
                donor_device=vae_donor_device,
                expert_mode_allocations=vae_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            aux_device = resolve_plan_role(plan, "aux", device=aux_device)[0]

        mode = resolve_mode(lora_mode)
        for r_dev, r_mode, r_vvram, r_donor, r_expert in (
            (
                unet_device,
                unet_offload_mode,
                unet_virtual_vram_gb,
                unet_donor_device,
                unet_expert_mode_allocations,
            ),
            (
                clip_device,
                clip_offload_mode,
                clip_virtual_vram_gb,
                clip_donor_device,
                clip_expert_mode_allocations,
            ),
            (
                vae_device,
                vae_offload_mode,
                vae_virtual_vram_gb,
                vae_donor_device,
                vae_expert_mode_allocations,
            ),
        ):
            resolve_offload_allocation(
                r_dev,
                offload_mode=r_mode,
                virtual_vram_gb=r_vvram,
                donor_device=r_donor,
                expert_mode_allocations=r_expert,
            )

        unet_key = (
            unet_name,
            weight_dtype,
            str(unet_device),
            str(unet_offload_mode),
            float(unet_virtual_vram_gb),
            str(unet_donor_device),
            str(unet_expert_mode_allocations),
            bool(eject_models),
            mode,
        )
        model = self._cached_or_load(
            "unet",
            unet_key,
            lambda: self._load_unet_component(
                str(unet_name),
                str(weight_dtype),
                str(unet_device),
                str(unet_offload_mode),
                float(unet_virtual_vram_gb),
                str(unet_donor_device),
                str(unet_expert_mode_allocations),
                bool(eject_models),
                mode,
            ),
        )

        clip_names = (str(clip_name), str(clip_name2), str(clip_name3), str(clip_name4))
        clip_key = (
            str(encoder_count),
            clip_names,
            str(type),
            str(clip_device),
            str(clip_offload_mode),
            float(clip_virtual_vram_gb),
            str(clip_donor_device),
            str(clip_expert_mode_allocations),
            bool(eject_models),
            mode,
        )
        clip = self._cached_or_load(
            "clip",
            clip_key,
            lambda: self._load_clip_component(
                str(encoder_count),
                clip_names,
                str(type),
                str(clip_device),
                str(clip_offload_mode),
                float(clip_virtual_vram_gb),
                str(clip_donor_device),
                str(clip_expert_mode_allocations),
                bool(eject_models),
                mode,
            ),
        )

        vae_key = (
            str(vae_name),
            str(vae_device),
            str(vae_offload_mode),
            float(vae_virtual_vram_gb),
            str(vae_donor_device),
            str(vae_expert_mode_allocations),
            bool(eject_models),
        )
        vae = self._cached_or_load(
            "vae",
            vae_key,
            lambda: self._load_vae_component(
                str(vae_name),
                str(vae_device),
                str(vae_offload_mode),
                float(vae_virtual_vram_gb),
                str(vae_donor_device),
                str(vae_expert_mode_allocations),
                bool(eject_models),
            ),
        )

        exported_plan = {
            "version": 1,
            "eject_models": bool(eject_models),
            "lora_mode": mode,
            "roles": {
                "unet": {
                    "device": str(unet_device),
                    "offload_mode": str(unet_offload_mode),
                    "virtual_vram_gb": float(unet_virtual_vram_gb),
                    "donor_device": str(unet_donor_device),
                    "expert_mode_allocations": str(unet_expert_mode_allocations),
                },
                "clip": {
                    "device": str(clip_device),
                    "offload_mode": str(clip_offload_mode),
                    "virtual_vram_gb": float(clip_virtual_vram_gb),
                    "donor_device": str(clip_donor_device),
                    "expert_mode_allocations": str(clip_expert_mode_allocations),
                },
                "vae": {
                    "device": str(vae_device),
                    "offload_mode": str(vae_offload_mode),
                    "virtual_vram_gb": float(vae_virtual_vram_gb),
                    "donor_device": str(vae_donor_device),
                    "expert_mode_allocations": str(vae_expert_mode_allocations),
                },
                "aux": {
                    "device": str(aux_device),
                    "offload_mode": "auto",
                    "virtual_vram_gb": 0.0,
                    "donor_device": "cpu",
                    "expert_mode_allocations": "",
                },
            },
        }
        return (model, clip, vae, exported_plan)
