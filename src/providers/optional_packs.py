"""Optional third-party custom-node adapters (Florence2, LTXVideo, MMAudio, PuLID, NF4, XLabs)."""

from collections.abc import Callable
from typing import Any

import folder_paths
import nodes

from ..distorch.compatibility import plan_socket_input, resolve_plan_role
from ..loaders.factories import override_class, override_class_offload
from ..runtime.devices import get_device_list
from ._onnx import onnx_device_scope


def _delegate_inputs(
    provider_name: str, fallback: Callable[[], dict[str, Any]] | None = None
) -> dict[str, Any]:
    provider = nodes.NODE_CLASS_MAPPINGS.get(provider_name)
    if provider is not None and callable(getattr(provider, "INPUT_TYPES", None)):
        return provider.INPUT_TYPES()
    if fallback is not None:
        return fallback()
    raise KeyError(provider_name)


def _call_provider(provider_name: str, default_fn: str, *args, **kwargs):
    provider_cls = nodes.NODE_CLASS_MAPPINGS[provider_name]
    execute_norm = (
        getattr(provider_cls, "EXECUTE_NORMALIZED", None)
        if isinstance(provider_cls, type)
        else None
    )
    if callable(execute_norm):
        out = execute_norm(*args, **kwargs)
        out_args = getattr(out, "args", None)
        return tuple(out_args) if out_args is not None else out
    fn_name = (
        getattr(provider_cls, "FUNCTION", default_fn)
        if isinstance(provider_cls, type)
        else default_fn
    )
    return getattr(provider_cls(), fn_name)(*args, **kwargs)


class LTXVLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "LTXVLoader",
            lambda: {
                "required": {
                    "ckpt_name": (
                        folder_paths.get_filename_list("checkpoints"),
                        {"tooltip": "The name of the checkpoint (model) to load."},
                    ),
                    "dtype": (["bfloat16", "float32"], {"default": "bfloat16"}),
                }
            },
        )

    RETURN_TYPES = ("MODEL", "VAE")
    RETURN_NAMES = ("model", "vae")
    FUNCTION = "load"
    CATEGORY = "lightricks/LTXV"
    TITLE = "LTXV Loader"
    OUTPUT_NODE = False

    def load(self, *args, **kwargs):
        return _call_provider("LTXVLoader", "load", *args, **kwargs)

    def _load_unet(
        self, load_device, offload_device, weights, num_latent_channels, dtype, config=None
    ):
        original_loader = nodes.NODE_CLASS_MAPPINGS["LTXVLoader"]()
        return original_loader._load_unet(
            load_device, offload_device, weights, num_latent_channels, dtype, config=config
        )

    def _load_vae(self, weights, config=None):
        original_loader = nodes.NODE_CLASS_MAPPINGS["LTXVLoader"]()
        return original_loader._load_vae(weights, config=config)


class Florence2ModelLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs("Florence2ModelLoader")

    RETURN_TYPES = ("FL2MODEL",)
    RETURN_NAMES = ("florence2_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "Florence2"

    def loadmodel(self, *args, **kwargs):
        return _call_provider("Florence2ModelLoader", "loadmodel", *args, **kwargs)


class DownloadAndLoadFlorence2Model:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs("DownloadAndLoadFlorence2Model")

    RETURN_TYPES = ("FL2MODEL",)
    RETURN_NAMES = ("florence2_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "Florence2"

    def loadmodel(self, *args, **kwargs):
        return _call_provider("DownloadAndLoadFlorence2Model", "loadmodel", *args, **kwargs)


class CheckpointLoaderNF4:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "CheckpointLoaderNF4",
            lambda: {"required": {"ckpt_name": (folder_paths.get_filename_list("checkpoints"),)}},
        )

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load_checkpoint"
    CATEGORY = "loaders"

    def load_checkpoint(self, *args, **kwargs):
        return _call_provider("CheckpointLoaderNF4", "load_checkpoint", *args, **kwargs)


class LoadFluxControlNet:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "LoadFluxControlNet",
            lambda: {
                "required": {
                    "model_name": (["flux-dev", "flux-dev-fp8", "flux-schnell"],),
                    "controlnet_path": (folder_paths.get_filename_list("xlabs_controlnets"),),
                }
            },
        )

    RETURN_TYPES = ("FluxControlNet",)
    RETURN_NAMES = ("ControlNet",)
    FUNCTION = "loadmodel"
    CATEGORY = "XLabsNodes"

    def loadmodel(self, *args, **kwargs):
        return _call_provider("LoadFluxControlNet", "loadmodel", *args, **kwargs)


class MMAudioModelLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "MMAudioModelLoader",
            lambda: {
                "required": {
                    "mmaudio_model": (
                        folder_paths.get_filename_list("mmaudio"),
                        {
                            "tooltip": "These models are loaded from the 'ComfyUI/models/mmaudio' -folder"
                        },
                    ),
                    "base_precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
                }
            },
        )

    RETURN_TYPES = ("MMAUDIO_MODEL",)
    RETURN_NAMES = ("mmaudio_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "MMAudio"

    def loadmodel(self, *args, **kwargs):
        return _call_provider("MMAudioModelLoader", "loadmodel", *args, **kwargs)


class MMAudioFeatureUtilsLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "MMAudioFeatureUtilsLoader",
            lambda: {
                "required": {
                    "vae_model": (folder_paths.get_filename_list("mmaudio"),),
                    "synchformer_model": (folder_paths.get_filename_list("mmaudio"),),
                    "clip_model": (folder_paths.get_filename_list("mmaudio"),),
                },
                "optional": {
                    "bigvgan_vocoder_model": ("VOCODER_MODEL",),
                    "mode": (["16k", "44k"], {"default": "44k"}),
                    "precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
                },
            },
        )

    RETURN_TYPES = ("MMAUDIO_FEATUREUTILS",)
    RETURN_NAMES = ("mmaudio_featureutils",)
    FUNCTION = "loadmodel"
    CATEGORY = "MMAudio"

    def loadmodel(self, *args, **kwargs):
        return _call_provider("MMAudioFeatureUtilsLoader", "loadmodel", *args, **kwargs)


class MMAudioSampler:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "MMAudioSampler",
            lambda: {
                "required": {
                    "mmaudio_model": ("MMAUDIO_MODEL",),
                    "feature_utils": ("MMAUDIO_FEATUREUTILS",),
                    "duration": ("FLOAT", {"default": 8, "step": 0.01}),
                    "steps": ("INT", {"default": 25, "step": 1}),
                    "cfg": ("FLOAT", {"default": 4.5, "step": 0.1}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                    "prompt": ("STRING", {"default": "", "multiline": True}),
                    "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                    "mask_away_clip": ("BOOLEAN", {"default": False}),
                    "force_offload": ("BOOLEAN", {"default": True}),
                },
                "optional": {"images": ("IMAGE",)},
            },
        )

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "sample"
    CATEGORY = "MMAudio"

    def sample(self, *args, **kwargs):
        return _call_provider("MMAudioSampler", "sample", *args, **kwargs)


class PulidModelLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs(
            "PulidModelLoader",
            lambda: {"required": {"pulid_file": (folder_paths.get_filename_list("pulid"),)}},
        )

    RETURN_TYPES = ("PULID",)
    FUNCTION = "load_model"
    CATEGORY = "pulid"

    def load_model(self, *args, **kwargs):
        return _call_provider("PulidModelLoader", "load_model", *args, **kwargs)


class PulidInsightFaceLoaderMultiGPU:
    """Delegate InsightFace loading to PuLID while pinning ONNX CUDAExecutionProvider device_id."""

    @classmethod
    def INPUT_TYPES(node_cls):
        base = _delegate_inputs(
            "PulidInsightFaceLoader",
            lambda: {"required": {"provider": (["CPU", "CUDA", "ROCM", "CoreML"],)}},
        ).copy()
        devices = get_device_list()
        default_dev = devices[1] if len(devices) > 1 else devices[0]
        optional = base.get("optional", {}).copy()
        optional["device"] = (devices, {"default": default_dev})
        optional["plan"] = plan_socket_input()
        base["optional"] = optional
        return base

    RETURN_TYPES = ("FACEANALYSIS",)
    FUNCTION = "load_insightface"
    CATEGORY = "multigpu/ecosystem/pulid"
    PLAN_ROLE = "aux"
    TITLE = "Load InsightFace (PuLID MultiGPU)"

    def load_insightface(self, provider="CUDA", device=None, plan=None, *args, **kwargs):
        if plan is not None:
            device = resolve_plan_role(plan, "aux", device=device)[0]
        devices = get_device_list()
        target = str(device or (devices[1] if len(devices) > 1 else devices[0]))
        effective_provider = provider
        if target == "cpu":
            effective_provider = "CPU"
        elif target.startswith("cuda") and provider == "CPU":
            effective_provider = "CUDA"
        with onnx_device_scope(target, reason="PulidInsightFaceLoader"):
            return _call_provider(
                "PulidInsightFaceLoader",
                "load_insightface",
                effective_provider,
                *args,
                **kwargs,
            )


class PulidEvaClipLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return _delegate_inputs("PulidEvaClipLoader", lambda: {"required": {}})

    RETURN_TYPES = ("EVA_CLIP",)
    FUNCTION = "load_eva_clip"
    CATEGORY = "pulid"

    def load_eva_clip(self, *args, **kwargs):
        return _call_provider("PulidEvaClipLoader", "load_eva_clip", *args, **kwargs)


def load_ltx_nodes():
    return {
        "LTXVLoaderMultiGPU": override_class(
            LTXVLoader, sharding=False, category="multigpu/ecosystem/ltxvideo"
        )
    }


def load_florence_nodes():
    return {
        "Florence2ModelLoaderMultiGPU": override_class_offload(
            Florence2ModelLoader,
            text_encoder=True,
            category="multigpu/ecosystem/florence2",
        ),
        "DownloadAndLoadFlorence2ModelMultiGPU": override_class_offload(
            DownloadAndLoadFlorence2Model,
            text_encoder=True,
            category="multigpu/ecosystem/florence2",
        ),
    }


def load_nf4_nodes():
    return {
        "CheckpointLoaderNF4MultiGPU": override_class(
            CheckpointLoaderNF4, sharding=False, category="multigpu/ecosystem/nf4"
        )
    }


def load_flux_controlnet_nodes():
    return {
        "LoadFluxControlNetMultiGPU": override_class(
            LoadFluxControlNet,
            sharding=False,
            category="multigpu/ecosystem/xlabs",
            plan_role="aux",
        )
    }


def load_mmaudio_nodes():
    category = "multigpu/ecosystem/mmaudio"
    return {
        "MMAudioModelLoaderMultiGPU": override_class(
            MMAudioModelLoader, sharding=False, category=category
        ),
        "MMAudioFeatureUtilsLoaderMultiGPU": override_class(
            MMAudioFeatureUtilsLoader,
            sharding=False,
            category=category,
            plan_role="aux",
        ),
        "MMAudioSamplerMultiGPU": override_class(MMAudioSampler, sharding=False, category=category),
    }


def load_pulid_nodes():
    category = "multigpu/ecosystem/pulid"
    return {
        "PulidModelLoaderMultiGPU": override_class(
            PulidModelLoader, sharding=False, category=category, plan_role="aux"
        ),
        "PulidInsightFaceLoaderMultiGPU": PulidInsightFaceLoaderMultiGPU,
        "PulidEvaClipLoaderMultiGPU": override_class(
            PulidEvaClipLoader, sharding=False, category=category, plan_role="aux"
        ),
    }
