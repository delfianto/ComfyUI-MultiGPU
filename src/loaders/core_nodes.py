"""Core and comfy_extras MultiGPU loader registrations and utility nodes."""

import hashlib

import folder_paths
import nodes
import torch

from ..distorch.compatibility import (
    offload_mode_input,
    resolve_offload_allocation,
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


class DistributeModelDisTorch2:
    """Composable post-loader device placement and DisTorch2 layer sharding for MODEL, CLIP, and VAE."""

    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        default_device = devices[1] if len(devices) > 1 else devices[0]
        return {
            "required": {
                "device": (
                    devices,
                    {
                        "default": default_device,
                        "tooltip": "Target compute device for connected MODEL, CLIP, and VAE.",
                    },
                ),
                "offload_mode": offload_mode_input(default="virtual_vram"),
                "virtual_vram_gb": (
                    "FLOAT",
                    {
                        "default": 4.0,
                        "min": 0.0,
                        "max": 128.0,
                        "step": 0.1,
                        "tooltip": "Amount of model memory (GB) to offload onto donor_device.",
                    },
                ),
                "donor_device": (
                    devices,
                    {
                        "default": "cpu",
                        "tooltip": "Secondary GPU or CPU RAM hosting offloaded DisTorch2 layers.",
                    },
                ),
            },
            "optional": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "expert_mode_allocations": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "Explicit byte/ratio split across devices when offload_mode is expert.",
                    },
                ),
                "eject_models": ("BOOLEAN", {"default": False}),
                "lora_mode": lora_mode_input(),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("model", "clip", "vae")
    FUNCTION = "distribute"
    CATEGORY = "multigpu/utilities"
    TITLE = "Distribute Model / CLIP / VAE (DisTorch2)"
    SEARCH_ALIASES = ["distorch2", "shard model", "offload model", "split vram", "distribute"]

    @classmethod
    def IS_CHANGED(
        node_cls,
        device=None,
        offload_mode="virtual_vram",
        virtual_vram_gb=4.0,
        donor_device="cpu",
        expert_mode_allocations="",
        eject_models=False,
        lora_mode="auto",
        **_kwargs,
    ):
        settings = (
            device,
            offload_mode,
            virtual_vram_gb,
            donor_device,
            expert_mode_allocations,
            eject_models,
            lora_mode,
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
        offload_mode="virtual_vram",
        virtual_vram_gb=4.0,
        donor_device="cpu",
        model=None,
        clip=None,
        vae=None,
        expert_mode_allocations="",
        eject_models=False,
        lora_mode="auto",
    ):
        mode = resolve_mode(lora_mode)
        allocation = resolve_offload_allocation(
            device,
            offload_mode=offload_mode,
            virtual_vram_gb=virtual_vram_gb,
            donor_device=donor_device,
            expert_mode_allocations=expert_mode_allocations,
        )
        return (
            self._route_component(
                model, device, allocation, encoder=False, eject_models=eject_models, mode=mode
            ),
            self._route_component(
                clip, device, allocation, encoder=True, eject_models=False, mode=mode
            ),
            self._route_component(
                vae, device, allocation, encoder=False, eject_models=eject_models, mode="merged"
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
        "CheckpointLoaderAdvancedMultiGPU": CheckpointLoaderAdvancedMultiGPU,
        "CheckpointLoaderAdvancedDisTorch2MultiGPU": CheckpointLoaderAdvancedDisTorch2MultiGPU,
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
        global_mappings["VAELoader"], supports_lora=False, category="multigpu/core"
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
    )
    mappings["CheckpointLoaderSimpleMultiGPU"] = override_class(
        global_mappings["CheckpointLoaderSimple"], category="multigpu/core"
    )
    mappings["ControlNetLoaderMultiGPU"] = override_class(
        global_mappings["ControlNetLoader"], supports_lora=False, category="multigpu/core"
    )
    mappings["DiffusersLoaderMultiGPU"] = override_class(
        global_mappings["DiffusersLoader"], category="multigpu/core"
    )
    mappings["DiffControlNetLoaderMultiGPU"] = override_class(
        global_mappings["DiffControlNetLoader"], supports_lora=False, category="multigpu/core"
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
                loader, supports_lora=False, category="multigpu/specialty"
            )
            mappings[loader_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2_clip_no_device(loader)
            )

    for loader_id, direct_model, category in (
        ("LTXVAudioVAELoader", False, "multigpu/specialty"),
        ("ModelPatchLoader", False, "multigpu/core"),
        ("LatentUpscaleModelLoader", True, "multigpu/specialty"),
        ("OpticalFlowLoader", True, "multigpu/specialty"),
        ("LoadDA3Model", True, "multigpu/specialty"),
        ("SAM3DBody_Loader", True, "multigpu/specialty"),
    ):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class(
                loader,
                direct_model=direct_model,
                supports_lora=False,
                category=category,
            )
            mappings[loader_id + "DisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
                loader, direct_model=direct_model
            )

    # Pure torch.nn descriptors have no cast-capable layers to split across donors.
    for loader_id in ("UpscaleModelLoader", "FrameInterpolationModelLoader"):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class(
                loader, sharding=False, category="multigpu/specialty"
            )

    return mappings
