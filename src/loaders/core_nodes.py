"""Core and comfy_extras MultiGPU loader registrations and utility nodes."""

import hashlib

import folder_paths
import nodes
import torch

from ..distorch.compatibility import (
    offload_mode_input,
    plan_socket_input,
    resolve_offload_allocation,
    resolve_plan_role,
    static_output,
)
from ..distorch.lora_policy import lora_mode_input, resolve_mode
from ..distorch.safetensors import register_patched_safetensor_modelpatcher
from ..runtime.devices import get_device_list
from ..runtime.routing import route_output
from .checkpoints import (
    CheckpointLoaderAdvancedDisTorch2MultiGPU,
    CheckpointLoaderAdvancedMultiGPU,
)
from .factories import (
    override_class,
    override_class_clip,
    override_class_clip_no_device,
    override_class_with_distorch_safetensor_v2,
    override_class_with_distorch_safetensor_v2_clip,
    override_class_with_distorch_safetensor_v2_clip_no_device,
)
from .pipeline import UNETLoaderPipelineMultiGPU


class DeviceSelectorMultiGPU:
    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        return {"required": {"device": (devices,)}}

    RETURN_TYPES = ("MULTIGPUDEVICE",)
    RETURN_NAMES = ("device",)
    FUNCTION = "select_device"
    CATEGORY = "multigpu/utilities"
    TITLE = "Device Selector (MultiGPU)"

    def select_device(self, device):
        """Return the selected device label without side effects."""
        return (device,)


_SAME_DEVICE = "same as model"


class MultiGPUDevicePlan:
    """Centralized hardware assignment and DisTorch2 offload plan for an entire workflow."""

    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        primary_gpu = devices[1] if len(devices) > 1 else devices[0]
        secondary_gpu = devices[2] if len(devices) > 2 else primary_gpu
        return {
            "required": {
                "auto_sync_canvas": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Automatically sync unpinned MultiGPU loaders on this canvas. "
                            "Editing a loader directly pins its local override."
                        ),
                    },
                ),
                "unet_device": (
                    devices,
                    {
                        "default": primary_gpu,
                        "tooltip": "Default compute device for diffusion / UNet models.",
                    },
                ),
                "unet_offload_mode": offload_mode_input(default="auto"),
                "clip_device": (
                    devices,
                    {
                        "default": secondary_gpu,
                        "tooltip": "Default device for CLIP and VLM text encoders.",
                    },
                ),
                "clip_offload_mode": offload_mode_input(default="auto"),
                "vae_device": (
                    devices,
                    {
                        "default": secondary_gpu,
                        "tooltip": "Default device for image, video, and audio VAEs.",
                    },
                ),
                "vae_offload_mode": offload_mode_input(default="auto"),
                "aux_device": (
                    devices,
                    {
                        "default": secondary_gpu,
                        "tooltip": "Default device for auxiliary models (CLIP Vision, FaceDetailer YOLO/SAM, ControlNet, upscalers).",
                    },
                ),
            },
            "optional": {
                "unet_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "unet_donor_device": (devices, {"default": "cpu"}),
                "unet_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "clip_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "clip_donor_device": (devices, {"default": "cpu"}),
                "clip_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "vae_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "vae_donor_device": (devices, {"default": "cpu"}),
                "vae_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "eject_models": ("BOOLEAN", {"default": False}),
                "lora_mode": lora_mode_input(),
            },
        }

    RETURN_TYPES = ("MULTIGPU_PLAN",)
    RETURN_NAMES = ("plan",)
    FUNCTION = "build_plan"
    CATEGORY = "multigpu/utilities"
    TITLE = "MultiGPU Hardware Settings"
    SEARCH_ALIASES = [
        "hardware settings",
        "device plan",
        "gpu config",
        "master device",
        "placement plan",
    ]

    def build_plan(
        self,
        auto_sync_canvas=True,
        unet_device="cpu",
        unet_offload_mode="auto",
        clip_device="cpu",
        clip_offload_mode="auto",
        vae_device="cpu",
        vae_offload_mode="auto",
        aux_device="cpu",
        unet_virtual_vram_gb=0.0,
        unet_donor_device="cpu",
        unet_expert_mode_allocations="",
        clip_virtual_vram_gb=0.0,
        clip_donor_device="cpu",
        clip_expert_mode_allocations="",
        vae_virtual_vram_gb=0.0,
        vae_donor_device="cpu",
        vae_expert_mode_allocations="",
        eject_models=False,
        lora_mode="auto",
    ):
        _ = auto_sync_canvas
        mode = resolve_mode(lora_mode)
        for role_dev, role_mode, role_vvram, role_donor, role_expert in (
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
                role_dev,
                offload_mode=role_mode,
                virtual_vram_gb=role_vvram,
                donor_device=role_donor,
                expert_mode_allocations=role_expert,
            )

        return (
            {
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
            },
        )


class DistributeModelDisTorch2:
    """Composable post-loader device placement and DisTorch2 layer sharding for MODEL, CLIP, and VAE."""

    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        default_device = devices[1] if len(devices) > 1 else devices[0]
        shared_choices = [_SAME_DEVICE, *devices]
        return {
            "required": {
                "device": (
                    devices,
                    {
                        "default": default_device,
                        "tooltip": "Target compute device for MODEL (and default for CLIP/VAE when set to 'same as model').",
                    },
                ),
                "unet_offload_mode": offload_mode_input(default="auto"),
                "clip_device": (
                    shared_choices,
                    {
                        "default": _SAME_DEVICE,
                        "tooltip": "Target device for CLIP ('same as model' reuses device).",
                    },
                ),
                "clip_offload_mode": offload_mode_input(default="auto"),
                "vae_device": (
                    shared_choices,
                    {
                        "default": _SAME_DEVICE,
                        "tooltip": "Target device for VAE ('same as model' reuses device).",
                    },
                ),
                "vae_offload_mode": offload_mode_input(default="auto"),
            },
            "optional": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "plan": plan_socket_input(),
                "unet_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "unet_donor_device": (devices, {"default": "cpu"}),
                "unet_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "clip_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "clip_donor_device": (devices, {"default": "cpu"}),
                "clip_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "vae_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "vae_donor_device": (devices, {"default": "cpu"}),
                "vae_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "eject_models": ("BOOLEAN", {"default": False}),
                "lora_mode": lora_mode_input(),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("model", "clip", "vae")
    FUNCTION = "distribute"
    CATEGORY = "multigpu/utilities"
    PLAN_ROLE = "checkpoint"
    TITLE = "Distribute Model / CLIP / VAE (DisTorch2)"
    SEARCH_ALIASES = ["distorch2", "shard model", "offload model", "split vram", "distribute"]

    @classmethod
    def IS_CHANGED(
        node_cls,
        device=None,
        unet_offload_mode="auto",
        clip_device=_SAME_DEVICE,
        clip_offload_mode="auto",
        vae_device=_SAME_DEVICE,
        vae_offload_mode="auto",
        unet_virtual_vram_gb=0.0,
        unet_donor_device="cpu",
        unet_expert_mode_allocations="",
        clip_virtual_vram_gb=0.0,
        clip_donor_device="cpu",
        clip_expert_mode_allocations="",
        vae_virtual_vram_gb=0.0,
        vae_donor_device="cpu",
        vae_expert_mode_allocations="",
        eject_models=False,
        lora_mode="auto",
        plan=None,
        offload_mode=None,
        virtual_vram_gb=None,
        donor_device=None,
        expert_mode_allocations=None,
        **_kwargs,
    ):
        settings = (
            device,
            unet_offload_mode,
            clip_device,
            clip_offload_mode,
            vae_device,
            vae_offload_mode,
            unet_virtual_vram_gb,
            unet_donor_device,
            unet_expert_mode_allocations,
            clip_virtual_vram_gb,
            clip_donor_device,
            clip_expert_mode_allocations,
            vae_virtual_vram_gb,
            vae_donor_device,
            vae_expert_mode_allocations,
            eject_models,
            lora_mode,
            plan,
            offload_mode,
            virtual_vram_gb,
            donor_device,
            expert_mode_allocations,
        )
        return hashlib.sha256(repr(settings).encode()).hexdigest()

    @staticmethod
    def _route_component(
        value, target, allocation, *, encoder=False, eject_models=False, mode="auto"
    ):
        if value is None:
            return None
        clone_fn = getattr(value, "clone", None)
        working = clone_fn() if callable(clone_fn) else value
        if allocation:
            before_patcher = getattr(working, "patcher", working)
            working = static_output((working,))[0]
            after_patcher = getattr(working, "patcher", working)
            if after_patcher is not before_patcher and target and target != "default":
                after_patcher.load_device = torch.device(target)
        working = route_output(working, target)
        if allocation:
            patcher = getattr(working, "patcher", working)
            if hasattr(patcher, "model"):
                if encoder:
                    patcher.is_clip = True
                patcher._distorch_v2_meta = {
                    "full_allocation": allocation,
                    "eject_models": False if encoder else eject_models,
                    "lora_mode": mode,
                }
                register_patched_safetensor_modelpatcher(patcher)
        return working

    def distribute(
        self,
        device,
        unet_offload_mode="auto",
        clip_device=_SAME_DEVICE,
        clip_offload_mode="auto",
        vae_device=_SAME_DEVICE,
        vae_offload_mode="auto",
        model=None,
        clip=None,
        vae=None,
        plan=None,
        unet_virtual_vram_gb=0.0,
        unet_donor_device="cpu",
        unet_expert_mode_allocations="",
        clip_virtual_vram_gb=0.0,
        clip_donor_device="cpu",
        clip_expert_mode_allocations="",
        vae_virtual_vram_gb=0.0,
        vae_donor_device="cpu",
        vae_expert_mode_allocations="",
        eject_models=False,
        lora_mode="auto",
        *,
        offload_mode=None,
        virtual_vram_gb=None,
        donor_device=None,
        expert_mode_allocations=None,
    ):
        if offload_mode is not None:
            unet_offload_mode = clip_offload_mode = vae_offload_mode = offload_mode
        if virtual_vram_gb is not None:
            unet_virtual_vram_gb = clip_virtual_vram_gb = vae_virtual_vram_gb = virtual_vram_gb
        if donor_device is not None:
            unet_donor_device = clip_donor_device = vae_donor_device = donor_device
        if expert_mode_allocations is not None:
            unet_expert_mode_allocations = clip_expert_mode_allocations = (
                vae_expert_mode_allocations
            ) = expert_mode_allocations

        resolved_unet_dev = str(device)
        resolved_clip_dev = (
            resolved_unet_dev if clip_device in (None, _SAME_DEVICE) else str(clip_device)
        )
        resolved_vae_dev = (
            resolved_unet_dev if vae_device in (None, _SAME_DEVICE) else str(vae_device)
        )

        if plan is not None:
            (
                resolved_unet_dev,
                unet_offload_mode,
                unet_virtual_vram_gb,
                unet_donor_device,
                unet_expert_mode_allocations,
                eject_models,
                lora_mode,
            ) = resolve_plan_role(
                plan,
                "unet",
                device=resolved_unet_dev,
                offload_mode=unet_offload_mode,
                virtual_vram_gb=unet_virtual_vram_gb,
                donor_device=unet_donor_device,
                expert_mode_allocations=unet_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            (
                resolved_clip_dev,
                clip_offload_mode,
                clip_virtual_vram_gb,
                clip_donor_device,
                clip_expert_mode_allocations,
                _,
                _,
            ) = resolve_plan_role(
                plan,
                "clip",
                device=resolved_clip_dev,
                offload_mode=clip_offload_mode,
                virtual_vram_gb=clip_virtual_vram_gb,
                donor_device=clip_donor_device,
                expert_mode_allocations=clip_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            (
                resolved_vae_dev,
                vae_offload_mode,
                vae_virtual_vram_gb,
                vae_donor_device,
                vae_expert_mode_allocations,
                _,
                _,
            ) = resolve_plan_role(
                plan,
                "vae",
                device=resolved_vae_dev,
                offload_mode=vae_offload_mode,
                virtual_vram_gb=vae_virtual_vram_gb,
                donor_device=vae_donor_device,
                expert_mode_allocations=vae_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )

        mode = resolve_mode(lora_mode)
        unet_alloc = resolve_offload_allocation(
            resolved_unet_dev,
            offload_mode=unet_offload_mode,
            virtual_vram_gb=unet_virtual_vram_gb,
            donor_device=unet_donor_device,
            expert_mode_allocations=unet_expert_mode_allocations,
        )
        clip_alloc = resolve_offload_allocation(
            resolved_clip_dev,
            offload_mode=clip_offload_mode,
            virtual_vram_gb=clip_virtual_vram_gb,
            donor_device=clip_donor_device,
            expert_mode_allocations=clip_expert_mode_allocations,
        )
        vae_alloc = resolve_offload_allocation(
            resolved_vae_dev,
            offload_mode=vae_offload_mode,
            virtual_vram_gb=vae_virtual_vram_gb,
            donor_device=vae_donor_device,
            expert_mode_allocations=vae_expert_mode_allocations,
        )
        return (
            self._route_component(
                model,
                resolved_unet_dev,
                unet_alloc,
                encoder=False,
                eject_models=eject_models,
                mode=mode,
            ),
            self._route_component(
                clip,
                resolved_clip_dev,
                clip_alloc,
                encoder=True,
                eject_models=False,
                mode=mode,
            ),
            self._route_component(
                vae,
                resolved_vae_dev,
                vae_alloc,
                encoder=False,
                eject_models=eject_models,
                mode="merged",
            ),
        )


class UNetLoaderLP:
    """UNet Loader (Low Precision) - legacy node setting LoRA precision to False for CPU storage."""

    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("unet"),),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "multigpu/legacy"
    DEPRECATED = True
    TITLE = "UNet Loader (LP)"

    def load_unet(self, unet_name):
        """Load UNet with low-precision LoRA flag for CPU storage optimization."""
        original_loader = nodes.NODE_CLASS_MAPPINGS["UNETLoader"]()
        out = original_loader.load_unet(unet_name, "default")

        if hasattr(out[0], "model"):
            out[0].model._distorch_high_precision_loras = False
        else:
            patcher = getattr(out[0], "patcher", None)
            if patcher is not None and hasattr(patcher, "model"):
                patcher.model._distorch_high_precision_loras = False

        return out


def build_core_node_mappings(global_mappings):
    """Build unified MultiGPU mappings and deprecated DisTorch2 aliases for core loaders."""
    mappings = {
        "UNETLoaderPipelineMultiGPU": UNETLoaderPipelineMultiGPU,
        "CheckpointLoaderAdvancedMultiGPU": CheckpointLoaderAdvancedMultiGPU,
        "CheckpointLoaderAdvancedDisTorch2MultiGPU": CheckpointLoaderAdvancedDisTorch2MultiGPU,
        "MultiGPUDevicePlan": MultiGPUDevicePlan,
        "DeviceSelectorMultiGPU": DeviceSelectorMultiGPU,
        "DistributeModelDisTorch2": DistributeModelDisTorch2,
        "UNetLoaderLP": UNetLoaderLP,
    }

    for checkpoint_id in ("ImageOnlyCheckpointLoader", "unCLIPCheckpointLoader"):
        checkpoint_loader = global_mappings.get(checkpoint_id)
        if checkpoint_loader is not None:
            mappings[checkpoint_id + "MultiGPU"] = override_class(
                checkpoint_loader, category="multigpu/core"
            )
            mappings[checkpoint_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2(checkpoint_loader)
            )

    mappings["UNETLoaderMultiGPU"] = override_class(
        global_mappings["UNETLoader"], category="multigpu/core"
    )
    mappings["VAELoaderMultiGPU"] = override_class(
        global_mappings["VAELoader"],
        supports_lora=False,
        category="multigpu/core",
        plan_role="vae",
    )
    mappings["CLIPLoaderMultiGPU"] = override_class_clip(
        global_mappings["CLIPLoader"], category="multigpu/core"
    )
    mappings["DualCLIPLoaderMultiGPU"] = override_class_clip(
        global_mappings["DualCLIPLoader"], category="multigpu/core"
    )
    mappings["TripleCLIPLoaderMultiGPU"] = override_class_clip_no_device(
        global_mappings["TripleCLIPLoader"], category="multigpu/core"
    )
    mappings["QuadrupleCLIPLoaderMultiGPU"] = override_class_clip_no_device(
        global_mappings["QuadrupleCLIPLoader"], category="multigpu/core"
    )
    mappings["CLIPVisionLoaderMultiGPU"] = override_class_clip_no_device(
        global_mappings["CLIPVisionLoader"],
        supports_lora=False,
        category="multigpu/specialty",
        plan_role="aux",
    )
    mappings["CheckpointLoaderSimpleMultiGPU"] = override_class(
        global_mappings["CheckpointLoaderSimple"], category="multigpu/core"
    )
    mappings["ControlNetLoaderMultiGPU"] = override_class(
        global_mappings["ControlNetLoader"],
        supports_lora=False,
        category="multigpu/core",
        plan_role="aux",
    )
    mappings["DiffusersLoaderMultiGPU"] = override_class(
        global_mappings["DiffusersLoader"], category="multigpu/core"
    )
    mappings["DiffControlNetLoaderMultiGPU"] = override_class(
        global_mappings["DiffControlNetLoader"],
        supports_lora=False,
        category="multigpu/core",
        plan_role="aux",
    )

    mappings["UNETLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
        global_mappings["UNETLoader"]
    )
    mappings["VAELoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
        global_mappings["VAELoader"]
    )
    mappings["CLIPLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2_clip(
        global_mappings["CLIPLoader"]
    )
    mappings["DualCLIPLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2_clip(
        global_mappings["DualCLIPLoader"]
    )
    mappings["TripleCLIPLoaderDisTorch2MultiGPU"] = (
        override_class_with_distorch_safetensor_v2_clip_no_device(
            global_mappings["TripleCLIPLoader"]
        )
    )
    mappings["QuadrupleCLIPLoaderDisTorch2MultiGPU"] = (
        override_class_with_distorch_safetensor_v2_clip_no_device(
            global_mappings["QuadrupleCLIPLoader"]
        )
    )
    mappings["CLIPVisionLoaderDisTorch2MultiGPU"] = (
        override_class_with_distorch_safetensor_v2_clip_no_device(
            global_mappings["CLIPVisionLoader"]
        )
    )
    mappings["CheckpointLoaderSimpleDisTorch2MultiGPU"] = (
        override_class_with_distorch_safetensor_v2(global_mappings["CheckpointLoaderSimple"])
    )
    mappings["ControlNetLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
        global_mappings["ControlNetLoader"]
    )
    mappings["DiffusersLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
        global_mappings["DiffusersLoader"]
    )
    mappings["DiffControlNetLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
        global_mappings["DiffControlNetLoader"]
    )

    ltx_av_encoder = global_mappings.get("LTXAVTextEncoderLoader")
    if ltx_av_encoder is not None:
        mappings["LTXAVTextEncoderLoaderMultiGPU"] = override_class_clip(
            ltx_av_encoder, category="multigpu/specialty"
        )
        mappings["LTXAVTextEncoderLoaderDisTorch2MultiGPU"] = (
            override_class_with_distorch_safetensor_v2_clip(ltx_av_encoder)
        )

    for loader_id in ("AudioEncoderLoader", "LoadMoGeModel", "LoadBackgroundRemovalModel"):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class_clip_no_device(
                loader,
                supports_lora=False,
                category="multigpu/specialty",
                plan_role="aux",
            )
            mappings[loader_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2_clip_no_device(loader)
            )

    for loader_id, direct_model, category, role in (
        ("LTXVAudioVAELoader", False, "multigpu/specialty", "vae"),
        ("ModelPatchLoader", False, "multigpu/core", "aux"),
        ("LatentUpscaleModelLoader", True, "multigpu/specialty", "aux"),
        ("OpticalFlowLoader", True, "multigpu/specialty", "aux"),
        ("LoadDA3Model", True, "multigpu/specialty", "aux"),
        ("SAM3DBody_Loader", True, "multigpu/specialty", "aux"),
    ):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class(
                loader,
                direct_model=direct_model,
                supports_lora=False,
                category=category,
                plan_role=role,
            )
            mappings[loader_id + "DisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
                loader, direct_model=direct_model
            )

    # Pure torch.nn descriptors have no cast-capable layers to split across donors.
    for loader_id in ("UpscaleModelLoader", "FrameInterpolationModelLoader"):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class(
                loader,
                sharding=False,
                category="multigpu/specialty",
                plan_role="aux",
            )

    return mappings
