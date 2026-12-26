"""Core and comfy_extras MultiGPU loader registrations and utility nodes."""

import folder_paths
import nodes

from ..runtime.devices import get_device_list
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
    CATEGORY = "multigpu"
    TITLE = "Device Selector (MultiGPU)"

    def select_device(self, device):
        """Return the selected device label without side effects."""
        return (device,)


class UNetLoaderLP:
    """UNet Loader (Low Precision) - sets LoRA precision to False for CPU storage optimization."""

    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("unet"),),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "loaders"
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
    """Build MultiGPU and DisTorch2 mappings for core and builtin comfy_extras loaders."""
    mappings = {
        "CheckpointLoaderAdvancedMultiGPU": CheckpointLoaderAdvancedMultiGPU,
        "CheckpointLoaderAdvancedDisTorch2MultiGPU": CheckpointLoaderAdvancedDisTorch2MultiGPU,
        "DeviceSelectorMultiGPU": DeviceSelectorMultiGPU,
        "UNetLoaderLP": UNetLoaderLP,
    }

    for checkpoint_id in ("ImageOnlyCheckpointLoader", "unCLIPCheckpointLoader"):
        checkpoint_loader = global_mappings.get(checkpoint_id)
        if checkpoint_loader is not None:
            mappings[checkpoint_id + "MultiGPU"] = override_class(checkpoint_loader)
            mappings[checkpoint_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2(checkpoint_loader)
            )

    mappings["UNETLoaderMultiGPU"] = override_class(global_mappings["UNETLoader"])
    mappings["VAELoaderMultiGPU"] = override_class(global_mappings["VAELoader"])
    mappings["CLIPLoaderMultiGPU"] = override_class_clip(global_mappings["CLIPLoader"])
    mappings["DualCLIPLoaderMultiGPU"] = override_class_clip(global_mappings["DualCLIPLoader"])
    mappings["TripleCLIPLoaderMultiGPU"] = override_class_clip_no_device(
        global_mappings["TripleCLIPLoader"]
    )
    mappings["QuadrupleCLIPLoaderMultiGPU"] = override_class_clip_no_device(
        global_mappings["QuadrupleCLIPLoader"]
    )
    mappings["CLIPVisionLoaderMultiGPU"] = override_class_clip_no_device(
        global_mappings["CLIPVisionLoader"]
    )
    mappings["CheckpointLoaderSimpleMultiGPU"] = override_class(
        global_mappings["CheckpointLoaderSimple"]
    )
    mappings["ControlNetLoaderMultiGPU"] = override_class(global_mappings["ControlNetLoader"])
    mappings["DiffusersLoaderMultiGPU"] = override_class(global_mappings["DiffusersLoader"])
    mappings["DiffControlNetLoaderMultiGPU"] = override_class(
        global_mappings["DiffControlNetLoader"]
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
        mappings["LTXAVTextEncoderLoaderMultiGPU"] = override_class_clip(ltx_av_encoder)
        mappings["LTXAVTextEncoderLoaderDisTorch2MultiGPU"] = (
            override_class_with_distorch_safetensor_v2_clip(ltx_av_encoder)
        )

    for loader_id in ("AudioEncoderLoader", "LoadMoGeModel", "LoadBackgroundRemovalModel"):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class_clip_no_device(loader)
            mappings[loader_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2_clip_no_device(loader)
            )

    for loader_id, direct_model in (
        ("LTXVAudioVAELoader", False),
        ("ModelPatchLoader", False),
        ("LatentUpscaleModelLoader", True),
        ("OpticalFlowLoader", True),
        ("LoadDA3Model", True),
        ("SAM3DBody_Loader", True),
    ):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class(loader, direct_model=direct_model)
            mappings[loader_id + "DisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
                loader, direct_model=direct_model
            )

    # Pure torch.nn descriptors have no cast-capable layers to split across donors.
    for loader_id in ("UpscaleModelLoader", "FrameInterpolationModelLoader"):
        loader = global_mappings.get(loader_id)
        if loader is not None:
            mappings[loader_id + "MultiGPU"] = override_class(loader)

    return mappings
