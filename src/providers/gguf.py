"""ComfyUI-GGUF and ComfyUI-GGUF-Loader adapters."""

import folder_paths
import nodes

from ..loaders.factories import (
    override_class,
    override_class_clip,
    override_class_clip_no_device,
    override_class_with_distorch_clip,
    override_class_with_distorch_clip_no_device,
    override_class_with_distorch_gguf,
    override_class_with_distorch_safetensor_v2,
    override_class_with_distorch_safetensor_v2_clip,
    override_class_with_distorch_safetensor_v2_clip_no_device,
)


class UnetLoaderGGUF:
    @classmethod
    def INPUT_TYPES(node_cls):
        unet_names = list(folder_paths.get_filename_list("unet_gguf"))
        return {
            "required": {
                "unet_name": (unet_names,),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg"
    TITLE = "Unet Loader (GGUF)"

    def load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
        original_loader = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]()
        return original_loader.load_unet(unet_name, dequant_dtype, patch_dtype, patch_on_device)


class UnetLoaderGGUFAdvanced(UnetLoaderGGUF):
    @classmethod
    def INPUT_TYPES(node_cls):
        unet_names = list(folder_paths.get_filename_list("unet_gguf"))
        return {
            "required": {
                "unet_name": (unet_names,),
                "dequant_dtype": (
                    ["default", "target", "float16", "bfloat16", "float32"],
                    {"default": "default"},
                ),
                "patch_dtype": (
                    ["default", "target", "float16", "bfloat16", "float32"],
                    {"default": "default"},
                ),
                "patch_on_device": ("BOOLEAN", {"default": False}),
            }
        }

    TITLE = "Unet Loader (GGUF/Advanced)"


class CLIPLoaderGGUF:
    @classmethod
    def INPUT_TYPES(node_cls):
        base = nodes.CLIPLoader.INPUT_TYPES()
        return {
            "required": {
                "clip_name": (node_cls.get_filename_list(),),
                "type": base["required"]["type"],
            }
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "bootleg"
    TITLE = "CLIPLoader (GGUF)"

    @classmethod
    def get_filename_list(node_cls):
        files = []
        files += folder_paths.get_filename_list("clip")
        files += folder_paths.get_filename_list("clip_gguf")
        return sorted(files)

    def load_data(self, ckpt_paths):
        original_loader = nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]()
        return original_loader.load_data(ckpt_paths)

    def load_patcher(self, clip_paths, clip_type, clip_data):
        original_loader = nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]()
        return original_loader.load_patcher(clip_paths, clip_type, clip_data)

    def load_clip(self, clip_name, type="stable_diffusion", device=None):
        _ = device
        original_loader = nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]()
        return original_loader.load_clip(clip_name, type)


class DualCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(node_cls):
        base = nodes.DualCLIPLoader.INPUT_TYPES()
        file_options = (node_cls.get_filename_list(),)
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "type": base["required"]["type"],
            }
        }

    TITLE = "DualCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, type, device=None):
        _ = device
        original_loader = nodes.NODE_CLASS_MAPPINGS["DualCLIPLoaderGGUF"]()
        clip = original_loader.load_clip(clip_name1, clip_name2, type)
        clip[0].patcher.load(force_patch_weights=True)
        return clip


class TripleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(node_cls):
        file_options = (node_cls.get_filename_list(),)
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "clip_name3": file_options,
            }
        }

    TITLE = "TripleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, type="sd3"):
        original_loader = nodes.NODE_CLASS_MAPPINGS["TripleCLIPLoaderGGUF"]()
        return original_loader.load_clip(clip_name1, clip_name2, clip_name3, type)


class QuadrupleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(node_cls):
        file_options = (node_cls.get_filename_list(),)
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "clip_name3": file_options,
                "clip_name4": file_options,
            }
        }

    TITLE = "QuadrupleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, clip_name4, type="stable_diffusion"):
        original_loader = nodes.NODE_CLASS_MAPPINGS["QuadrupleCLIPLoaderGGUF"]()
        return original_loader.load_clip(clip_name1, clip_name2, clip_name3, clip_name4, type)


def load_gguf_nodes():
    return {
        "UnetLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_gguf(UnetLoaderGGUF),
        "UnetLoaderGGUFAdvancedDisTorchMultiGPU": override_class_with_distorch_gguf(
            UnetLoaderGGUFAdvanced
        ),
        "CLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip(CLIPLoaderGGUF),
        "DualCLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip(DualCLIPLoaderGGUF),
        "TripleCLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip_no_device(
            TripleCLIPLoaderGGUF
        ),
        "QuadrupleCLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip_no_device(
            QuadrupleCLIPLoaderGGUF
        ),
        "UnetLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(
            UnetLoaderGGUF
        ),
        "UnetLoaderGGUFAdvancedDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(
            UnetLoaderGGUFAdvanced
        ),
        "CLIPLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2_clip(
            CLIPLoaderGGUF
        ),
        "DualCLIPLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2_clip(
            DualCLIPLoaderGGUF
        ),
        "TripleCLIPLoaderGGUFDisTorch2MultiGPU": (
            override_class_with_distorch_safetensor_v2_clip_no_device(TripleCLIPLoaderGGUF)
        ),
        "QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU": (
            override_class_with_distorch_safetensor_v2_clip_no_device(QuadrupleCLIPLoaderGGUF)
        ),
        "UnetLoaderGGUFMultiGPU": override_class(UnetLoaderGGUF),
        "UnetLoaderGGUFAdvancedMultiGPU": override_class(UnetLoaderGGUFAdvanced),
        "CLIPLoaderGGUFMultiGPU": override_class_clip(CLIPLoaderGGUF),
        "DualCLIPLoaderGGUFMultiGPU": override_class_clip(DualCLIPLoaderGGUF),
        "TripleCLIPLoaderGGUFMultiGPU": override_class_clip_no_device(TripleCLIPLoaderGGUF),
        "QuadrupleCLIPLoaderGGUFMultiGPU": override_class_clip_no_device(QuadrupleCLIPLoaderGGUF),
    }
