"""ComfyUI-GGUF and ComfyUI-GGUF-Loader adapters with dynamic schema delegation."""

import inspect
from typing import Any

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


def _delegate_inputs(provider_name: str, fallback) -> dict[str, Any]:
    provider = nodes.NODE_CLASS_MAPPINGS.get(provider_name)
    if provider is not None and callable(getattr(provider, "INPUT_TYPES", None)):
        return provider.INPUT_TYPES()
    return fallback()


def _forward_call(fn, args, kwargs):
    """Strip synthetic device='default' when the upstream GGUF method lacks a device arg."""
    if "device" in kwargs:
        try:
            params = inspect.signature(fn).parameters
            accepts_device = "device" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_device = True
        if not accepts_device:
            kwargs = {k: v for k, v in kwargs.items() if k != "device"}
    return fn(*args, **kwargs)


class UnetLoaderGGUF:
    _PROVIDER_NAME = "UnetLoaderGGUF"

    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            node_cls._PROVIDER_NAME,
            lambda: {
                "required": {"unet_name": (list(folder_paths.get_filename_list("unet_gguf")),)}
            },
        )

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg"
    TITLE = "Unet Loader (GGUF)"

    def load_unet(self, *args, **kwargs):
        original_loader = nodes.NODE_CLASS_MAPPINGS[self._PROVIDER_NAME]()
        return _forward_call(original_loader.load_unet, args, kwargs)


class UnetLoaderGGUFAdvanced(UnetLoaderGGUF):
    _PROVIDER_NAME = "UnetLoaderGGUFAdvanced"

    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            node_cls._PROVIDER_NAME,
            lambda: {
                "required": {
                    "unet_name": (list(folder_paths.get_filename_list("unet_gguf")),),
                    "dequant_dtype": (
                        ["default", "target", "float32", "float16", "bfloat16"],
                        {"default": "default"},
                    ),
                    "patch_dtype": (
                        ["default", "target", "float32", "float16", "bfloat16"],
                        {"default": "default"},
                    ),
                    "patch_on_device": ("BOOLEAN", {"default": False}),
                }
            },
        )

    TITLE = "Unet Loader (GGUF/Advanced)"


class CLIPLoaderGGUF:
    _PROVIDER_NAME = "CLIPLoaderGGUF"

    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            node_cls._PROVIDER_NAME,
            lambda: {
                "required": {
                    "clip_name": (node_cls.get_filename_list(),),
                    "type": nodes.CLIPLoader.INPUT_TYPES()["required"]["type"],
                }
            },
        )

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
        original_loader = nodes.NODE_CLASS_MAPPINGS[self._PROVIDER_NAME]()
        return original_loader.load_data(ckpt_paths)

    def load_patcher(self, clip_paths, clip_type, clip_data):
        original_loader = nodes.NODE_CLASS_MAPPINGS[self._PROVIDER_NAME]()
        return original_loader.load_patcher(clip_paths, clip_type, clip_data)

    def load_clip(self, *args, **kwargs):
        original_loader = nodes.NODE_CLASS_MAPPINGS[self._PROVIDER_NAME]()
        return _forward_call(original_loader.load_clip, args, kwargs)


class DualCLIPLoaderGGUF(CLIPLoaderGGUF):
    _PROVIDER_NAME = "DualCLIPLoaderGGUF"

    @classmethod
    def INPUT_TYPES(node_cls):
        def _fallback():
            file_options = (node_cls.get_filename_list(),)
            return {
                "required": {
                    "clip_name1": file_options,
                    "clip_name2": file_options,
                    "type": nodes.DualCLIPLoader.INPUT_TYPES()["required"]["type"],
                }
            }

        return _delegate_inputs(node_cls._PROVIDER_NAME, _fallback)

    TITLE = "DualCLIPLoader (GGUF)"

    def load_clip(self, *args, **kwargs):
        original_loader = nodes.NODE_CLASS_MAPPINGS[self._PROVIDER_NAME]()
        clip = _forward_call(original_loader.load_clip, args, kwargs)
        patcher = getattr(clip[0], "patcher", None) if clip else None
        if patcher is not None and callable(getattr(patcher, "load", None)):
            patcher.load(force_patch_weights=True)
        return clip


class TripleCLIPLoaderGGUF(CLIPLoaderGGUF):
    _PROVIDER_NAME = "TripleCLIPLoaderGGUF"

    @classmethod
    def INPUT_TYPES(node_cls):
        def _fallback():
            file_options = (node_cls.get_filename_list(),)
            return {
                "required": {
                    "clip_name1": file_options,
                    "clip_name2": file_options,
                    "clip_name3": file_options,
                }
            }

        return _delegate_inputs(node_cls._PROVIDER_NAME, _fallback)

    TITLE = "TripleCLIPLoader (GGUF)"


class QuadrupleCLIPLoaderGGUF(CLIPLoaderGGUF):
    _PROVIDER_NAME = "QuadrupleCLIPLoaderGGUF"

    @classmethod
    def INPUT_TYPES(node_cls):
        def _fallback():
            file_options = (node_cls.get_filename_list(),)
            return {
                "required": {
                    "clip_name1": file_options,
                    "clip_name2": file_options,
                    "clip_name3": file_options,
                    "clip_name4": file_options,
                }
            }

        return _delegate_inputs(node_cls._PROVIDER_NAME, _fallback)

    TITLE = "QuadrupleCLIPLoader (GGUF)"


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
        "UnetLoaderGGUFMultiGPU": override_class(
            UnetLoaderGGUF, category="multigpu/ecosystem/gguf"
        ),
        "UnetLoaderGGUFAdvancedMultiGPU": override_class(
            UnetLoaderGGUFAdvanced, category="multigpu/ecosystem/gguf"
        ),
        "CLIPLoaderGGUFMultiGPU": override_class_clip(
            CLIPLoaderGGUF, category="multigpu/ecosystem/gguf"
        ),
        "DualCLIPLoaderGGUFMultiGPU": override_class_clip(
            DualCLIPLoaderGGUF, category="multigpu/ecosystem/gguf"
        ),
        "TripleCLIPLoaderGGUFMultiGPU": override_class_clip_no_device(
            TripleCLIPLoaderGGUF, category="multigpu/ecosystem/gguf"
        ),
        "QuadrupleCLIPLoaderGGUFMultiGPU": override_class_clip_no_device(
            QuadrupleCLIPLoaderGGUF, category="multigpu/ecosystem/gguf"
        ),
    }
