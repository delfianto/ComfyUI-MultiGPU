"""Optional third-party custom-node adapters (Florence2, LTXVideo, MMAudio, PuLID, NF4, XLabs)."""

import folder_paths
import nodes

from ..loaders.factories import override_class, override_class_offload


class LTXVLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "ckpt_name": (
                    folder_paths.get_filename_list("checkpoints"),
                    {"tooltip": "The name of the checkpoint (model) to load."},
                ),
                "dtype": (["bfloat16", "float32"], {"default": "bfloat16"}),
            }
        }

    RETURN_TYPES = ("MODEL", "VAE")
    RETURN_NAMES = ("model", "vae")
    FUNCTION = "load"
    CATEGORY = "lightricks/LTXV"
    TITLE = "LTXV Loader"
    OUTPUT_NODE = False

    def load(self, ckpt_name, dtype):
        original_loader = nodes.NODE_CLASS_MAPPINGS["LTXVLoader"]()
        return original_loader.load(ckpt_name, dtype)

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
        return nodes.NODE_CLASS_MAPPINGS["Florence2ModelLoader"].INPUT_TYPES()

    RETURN_TYPES = ("FL2MODEL",)
    RETURN_NAMES = ("florence2_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "Florence2"

    def loadmodel(self, *args, **kwargs):
        original_loader = nodes.NODE_CLASS_MAPPINGS["Florence2ModelLoader"]()
        return original_loader.loadmodel(*args, **kwargs)


class DownloadAndLoadFlorence2Model:
    @classmethod
    def INPUT_TYPES(node_cls):
        return nodes.NODE_CLASS_MAPPINGS["DownloadAndLoadFlorence2Model"].INPUT_TYPES()

    RETURN_TYPES = ("FL2MODEL",)
    RETURN_NAMES = ("florence2_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "Florence2"

    def loadmodel(self, *args, **kwargs):
        original_loader = nodes.NODE_CLASS_MAPPINGS["DownloadAndLoadFlorence2Model"]()
        return original_loader.loadmodel(*args, **kwargs)


class CheckpointLoaderNF4:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"),),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load_checkpoint"
    CATEGORY = "loaders"

    def load_checkpoint(self, ckpt_name):
        original_loader = nodes.NODE_CLASS_MAPPINGS["CheckpointLoaderNF4"]()
        return original_loader.load_checkpoint(ckpt_name)


class LoadFluxControlNet:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "model_name": (["flux-dev", "flux-dev-fp8", "flux-schnell"],),
                "controlnet_path": (folder_paths.get_filename_list("xlabs_controlnets"),),
            }
        }

    RETURN_TYPES = ("FluxControlNet",)
    RETURN_NAMES = ("ControlNet",)
    FUNCTION = "loadmodel"
    CATEGORY = "XLabsNodes"

    def loadmodel(self, model_name, controlnet_path):
        original_loader = nodes.NODE_CLASS_MAPPINGS["LoadFluxControlNet"]()
        return original_loader.loadmodel(model_name, controlnet_path)


class MMAudioModelLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "mmaudio_model": (
                    folder_paths.get_filename_list("mmaudio"),
                    {
                        "tooltip": "These models are loaded from the 'ComfyUI/models/mmaudio' -folder"
                    },
                ),
                "base_precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
            },
        }

    RETURN_TYPES = ("MMAUDIO_MODEL",)
    RETURN_NAMES = ("mmaudio_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "MMAudio"

    def loadmodel(self, mmaudio_model, base_precision):
        original_loader = nodes.NODE_CLASS_MAPPINGS["MMAudioModelLoader"]()
        return original_loader.loadmodel(mmaudio_model, base_precision)


class MMAudioFeatureUtilsLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "vae_model": (
                    folder_paths.get_filename_list("mmaudio"),
                    {"tooltip": "These models are loaded from 'ComfyUI/models/mmaudio'"},
                ),
                "synchformer_model": (
                    folder_paths.get_filename_list("mmaudio"),
                    {"tooltip": "These models are loaded from 'ComfyUI/models/mmaudio'"},
                ),
                "clip_model": (
                    folder_paths.get_filename_list("mmaudio"),
                    {"tooltip": "These models are loaded from 'ComfyUI/models/mmaudio'"},
                ),
            },
            "optional": {
                "bigvgan_vocoder_model": (
                    "VOCODER_MODEL",
                    {"tooltip": "These models are loaded from 'ComfyUI/models/mmaudio'"},
                ),
                "mode": (["16k", "44k"], {"default": "44k"}),
                "precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
            },
        }

    RETURN_TYPES = ("MMAUDIO_FEATUREUTILS",)
    RETURN_NAMES = ("mmaudio_featureutils",)
    FUNCTION = "loadmodel"
    CATEGORY = "MMAudio"

    def loadmodel(
        self, vae_model, precision, synchformer_model, clip_model, mode, bigvgan_vocoder_model=None
    ):
        original_loader = nodes.NODE_CLASS_MAPPINGS["MMAudioFeatureUtilsLoader"]()
        return original_loader.loadmodel(
            vae_model, precision, synchformer_model, clip_model, mode, bigvgan_vocoder_model
        )


class MMAudioSampler:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {
            "required": {
                "mmaudio_model": ("MMAUDIO_MODEL",),
                "feature_utils": ("MMAUDIO_FEATUREUTILS",),
                "duration": (
                    "FLOAT",
                    {"default": 8, "step": 0.01, "tooltip": "Duration of the audio in seconds"},
                ),
                "steps": (
                    "INT",
                    {"default": 25, "step": 1, "tooltip": "Number of steps to interpolate"},
                ),
                "cfg": (
                    "FLOAT",
                    {"default": 4.5, "step": 0.1, "tooltip": "Strength of the conditioning"},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "mask_away_clip": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "If true, the clip video will be masked away"},
                ),
                "force_offload": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "If true, the model will be offloaded to the offload device",
                    },
                ),
            },
            "optional": {
                "images": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "sample"
    CATEGORY = "MMAudio"

    def sample(
        self,
        mmaudio_model,
        seed,
        feature_utils,
        duration,
        steps,
        cfg,
        prompt,
        negative_prompt,
        mask_away_clip,
        force_offload,
        images=None,
    ):
        original_loader = nodes.NODE_CLASS_MAPPINGS["MMAudioSampler"]()
        return original_loader.sample(
            mmaudio_model,
            seed,
            feature_utils,
            duration,
            steps,
            cfg,
            prompt,
            negative_prompt,
            mask_away_clip,
            force_offload,
            images,
        )


class PulidModelLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {"required": {"pulid_file": (folder_paths.get_filename_list("pulid"),)}}

    RETURN_TYPES = ("PULID",)
    FUNCTION = "load_model"
    CATEGORY = "pulid"

    def load_model(self, pulid_file):
        original_loader = nodes.NODE_CLASS_MAPPINGS["PulidModelLoader"]()
        return original_loader.load_model(pulid_file)


class PulidInsightFaceLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {"required": {"provider": (["CPU", "CUDA", "ROCM", "CoreML"],)}}

    RETURN_TYPES = ("FACEANALYSIS",)
    FUNCTION = "load_insightface"
    CATEGORY = "pulid"

    def load_insightface(self, provider):
        original_loader = nodes.NODE_CLASS_MAPPINGS["PulidInsightFaceLoader"]()
        return original_loader.load_insightface(provider)


class PulidEvaClipLoader:
    @classmethod
    def INPUT_TYPES(node_cls):
        return {"required": {}}

    RETURN_TYPES = ("EVA_CLIP",)
    FUNCTION = "load_eva_clip"
    CATEGORY = "pulid"

    def load_eva_clip(self):
        original_loader = nodes.NODE_CLASS_MAPPINGS["PulidEvaClipLoader"]()
        return original_loader.load_eva_clip()


def load_ltx_nodes():
    return {"LTXVLoaderMultiGPU": override_class(LTXVLoader)}


def load_florence_nodes():
    return {
        "Florence2ModelLoaderMultiGPU": override_class_offload(
            Florence2ModelLoader, text_encoder=True
        ),
        "DownloadAndLoadFlorence2ModelMultiGPU": override_class_offload(
            DownloadAndLoadFlorence2Model, text_encoder=True
        ),
    }


def load_nf4_nodes():
    return {"CheckpointLoaderNF4MultiGPU": override_class(CheckpointLoaderNF4)}


def load_flux_controlnet_nodes():
    return {"LoadFluxControlNetMultiGPU": override_class(LoadFluxControlNet)}


def load_mmaudio_nodes():
    return {
        "MMAudioModelLoaderMultiGPU": override_class(MMAudioModelLoader),
        "MMAudioFeatureUtilsLoaderMultiGPU": override_class(MMAudioFeatureUtilsLoader),
        "MMAudioSamplerMultiGPU": override_class(MMAudioSampler),
    }


def load_pulid_nodes():
    return {
        "PulidModelLoaderMultiGPU": override_class(PulidModelLoader),
        "PulidInsightFaceLoaderMultiGPU": override_class(PulidInsightFaceLoader),
        "PulidEvaClipLoaderMultiGPU": override_class(PulidEvaClipLoader),
    }
