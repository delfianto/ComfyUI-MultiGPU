"""WanVideoWrapper adapters. Resolve providers lazily because custom node import order varies."""

import inspect
import sys
from contextlib import ExitStack, contextmanager
from threading import RLock

import comfy.model_management as mm
import nodes
import torch

from ..runtime.devices import get_device_list

_DEVICE_LINK = ("MULTIGPUDEVICE",)
_RELATED_MODULES = (
    "utils",
    "nodes_model_loading",
    "qwen.qwen",
    "multitalk.multitalk_loop",
    "wanvideo.wan_video_vae",
)
_provider_lock = RLock()


class _DeviceModule:
    """Route provider-local mm.get_torch_device() calls without patching ComfyUI."""

    def __init__(self, base, device: torch.device):
        self._base = base
        self._device = device

    def get_torch_device(self) -> torch.device:
        return self._device

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def _device_choice(cpu=False):
    devices = get_device_list()
    default = devices[0] if cpu or len(devices) == 1 else devices[1]
    return devices, {"default": default}


def _insert(fields, after, key, value):
    """Keep the device widget/socket at its saved canvas position."""
    items = [(k, v) for k, v in fields.items() if k != key]
    keys = [k for k, _ in items]
    position = keys.index(after) + 1 if after in keys else (len(items) if after else 0)
    items.insert(position, (key, value))
    return dict(items)


def _loader_module(loader):
    return inspect.getmodule(loader)


def _provider_modules(loader):
    module = _loader_module(loader)
    if module is None:
        return ()
    modules = [module]
    package = getattr(module, "__package__", None)
    if package:
        for name in _RELATED_MODULES:
            related = sys.modules.get(f"{package}.{name}")
            if related is not None and related not in modules:
                modules.append(related)
    return tuple(modules)


@contextmanager
def _placement(target, provider=None, swap=None, transformer=None):
    """Only provider APIs reading module globals or mm.get_torch_device need overrides."""
    from .. import cuda_device_guard, get_current_device, set_current_device

    previous = get_current_device()
    ambient = mm.get_torch_device()
    resolved = str(target or previous or ambient)
    target_device = torch.device(resolved)
    with ExitStack() as stack:
        stack.callback(set_current_device, previous)
        set_current_device(resolved)
        stack.enter_context(cuda_device_guard(resolved, reason="WanVideoWrapper"))

        def temporary(obj, key, value, *, compare=True):
            if hasattr(obj, key):
                original = getattr(obj, key)
                if compare and str(original) == str(value):
                    return
                stack.callback(setattr, obj, key, original)
            else:
                stack.callback(delattr, obj, key)
            setattr(obj, key, value)

        if provider is not None:
            stack.enter_context(_provider_lock)
            offload = torch.device(swap) if swap is not None else None
            for module in _provider_modules(provider):
                if hasattr(module, "device"):
                    temporary(module, "device", target_device)
                module_mm = getattr(module, "mm", None)
                get_device = getattr(module_mm, "get_torch_device", None)
                if callable(get_device) and str(get_device()) != str(target_device):
                    temporary(
                        module,
                        "mm",
                        _DeviceModule(module_mm, target_device),
                        compare=False,
                    )
                if offload is not None and hasattr(module, "offload_device"):
                    temporary(module, "offload_device", offload)
            if transformer is not None:
                if hasattr(transformer, "main_device"):
                    temporary(transformer, "main_device", target_device)
                if offload is not None:
                    temporary(transformer, "offload_device", offload)
                    temporary(transformer, "cache_device", offload)
        yield


def _unwrap(value):
    return value[0] if isinstance(value, tuple) and len(value) == 1 else value


class _WanNode:
    CATEGORY = "multigpu/ecosystem/wanvideo"

    @classmethod
    def provider(cls):
        return nodes.NODE_CLASS_MAPPINGS[cls.__name__]

    @classmethod
    def INPUT_TYPES(cls):
        schema = cls.provider().INPUT_TYPES().copy()
        required = schema["required"].copy()
        optional = schema.get("optional", {}).copy()
        cls.add_devices(required, optional)
        schema["required"] = required
        if optional or "optional" in schema:
            schema["optional"] = optional
        return schema

    @classmethod
    def add_devices(cls, required, _optional):
        required["device"] = _device_choice()


class WanVideoModelLoader(_WanNode):
    RETURN_TYPES = ("WANVIDEOMODEL", "MULTIGPUDEVICE")
    RETURN_NAMES = ("model", "compute_device")
    FUNCTION = "loadmodel"

    @classmethod
    def add_devices(cls, required, optional):
        required["compute_device"] = _device_choice()
        if "extra_model" in optional and "vace_model" not in optional:
            fields = _insert(
                optional,
                "extra_model",
                "vace_model",
                (
                    "VACEPATH",
                    {"default": None, "tooltip": "Backward-compatible alias for extra_model"},
                ),
            )
            optional.clear()
            optional.update(fields)

    def loadmodel(self, model, base_precision, compute_device, quantization, load_device, **kwargs):
        loader = self.provider()()
        alias = kwargs.pop("vace_model", None)
        if alias is not None and kwargs.get("extra_model") is None:
            kwargs["extra_model"] = alias
        with _placement(compute_device, loader):
            result = loader.loadmodel(
                model=model,
                base_precision=base_precision,
                load_device=load_device,
                quantization=quantization,
                **kwargs,
            )
        return result[0], compute_device


class WanVideoSampler(_WanNode):
    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("samples", "denoised_samples")
    FUNCTION = "process"

    @classmethod
    def add_devices(cls, required, _optional):
        fields = _insert(required, "model", "compute_device", _DEVICE_LINK)
        required.clear()
        required.update(fields)

    def process(self, model, compute_device, *args, **kwargs):
        sampler = self.provider()()
        options = getattr(model, "model_options", {})
        swap = (options.get("transformer_options", {}).get("block_swap_args") or {}).get(
            "swap_device"
        )
        transformer = getattr(getattr(model, "model", None), "diffusion_model", None)
        with _placement(compute_device, sampler, swap, transformer):
            if args:
                return sampler.process(model, *args, **kwargs)
            return sampler.process(model=model, **kwargs)


class WanVideoBlockSwap(_WanNode):
    RETURN_TYPES = ("BLOCKSWAPARGS",)
    RETURN_NAMES = ("block_swap_args",)
    FUNCTION = "setargs"

    @classmethod
    def add_devices(cls, _required, optional):
        devices, options = _device_choice(cpu=True)
        options["tooltip"] = "Device that receives swapped transformer blocks"
        optional["swap_device"] = devices, options

    def setargs(self, swap_device="cpu", **kwargs):
        (config,) = self.provider()().setargs(**kwargs)
        selected = "cpu" if swap_device is None else str(swap_device)
        return ({**config, "swap_device": selected},)


class _EncoderLoader(_WanNode):
    FUNCTION = "loadmodel"

    @classmethod
    def add_devices(cls, _required, optional):
        fields = _insert(
            {k: v for k, v in optional.items() if k != "load_device"},
            None,
            "device",
            _device_choice(),
        )
        optional.clear()
        optional.update(fields)

    def loadmodel(self, model_name, precision, device=None, *args, **kwargs):
        loader = self.provider()()
        slot = "offload_device" if device == "cpu" else "main_device"
        with _placement(device, loader):
            if args:
                result = loader.loadmodel(model_name, precision, slot, *args, **kwargs)
            else:
                result = loader.loadmodel(
                    model_name=model_name,
                    precision=precision,
                    load_device=slot,
                    **kwargs,
                )
        return result[0], device


class LoadWanVideoT5TextEncoder(_EncoderLoader):
    RETURN_TYPES = ("WANTEXTENCODER", "MULTIGPUDEVICE")
    RETURN_NAMES = ("wan_t5_model", "load_device")


class LoadWanVideoClipTextEncoder(_EncoderLoader):
    RETURN_TYPES = ("CLIP_VISION", "MULTIGPUDEVICE")
    RETURN_NAMES = ("wan_clip_vision", "load_device")


class WanVideoTextEncode(_WanNode):
    RETURN_TYPES = ("WANVIDEOTEXTEMBEDS",)
    RETURN_NAMES = ("text_embeds",)
    FUNCTION = "process"

    @classmethod
    def add_devices(cls, _required, optional):
        optional.pop("device", None)
        fields = _insert(optional, "t5", "load_device", _DEVICE_LINK)
        optional.clear()
        optional.update(fields)

    def process(self, *args, load_device=None, **kwargs):
        encoder = self.provider()()
        if "t5" in kwargs:
            kwargs["t5"] = _unwrap(kwargs["t5"])
        mode = "cpu" if load_device == "cpu" else "gpu"
        with _placement(load_device, encoder):
            return encoder.process(*args, device=mode, **kwargs)

    def parse_prompt_weights(self, prompt):
        return self.provider()().parse_prompt_weights(prompt)


class WanVideoTextEncodeSingle(WanVideoTextEncode):
    pass


class WanVideoTextEncodeCached(WanVideoTextEncode):
    RETURN_TYPES = ("WANVIDEOTEXTEMBEDS", "WANVIDEOTEXTEMBEDS", "STRING")
    RETURN_NAMES = ("text_embeds", "negative_text_embeds", "positive_prompt")
    OUTPUT_TOOLTIPS = (
        "The text embeddings for both prompts",
        "The text embeddings for the negative prompt only (for NAG)",
        "Positive prompt to display prompt extender results",
    )

    @classmethod
    def add_devices(cls, required, _optional):
        required.pop("device", None)
        required["load_device"] = _device_choice()


class WanVideoVAELoader(_WanNode):
    default_precision = "bf16"
    RETURN_TYPES = ("WANVAE", "MULTIGPUDEVICE")
    RETURN_NAMES = ("vae", "load_device")
    FUNCTION = "loadmodel"

    @classmethod
    def add_devices(cls, _required, optional):
        fields = _insert(optional, None, "load_device", _device_choice())
        optional.clear()
        optional.update(fields)

    def loadmodel(self, model_name, load_device=None, *args, **kwargs):
        loader = self.provider()()
        if not args:
            kwargs.setdefault("precision", self.default_precision)
        with _placement(load_device):
            if args:
                result = loader.loadmodel(model_name, *args, **kwargs)
            else:
                result = loader.loadmodel(model_name=model_name, **kwargs)
        return result[0], load_device


class WanVideoTinyVAELoader(WanVideoVAELoader):
    default_precision = "fp16"


class _Codec(_WanNode):
    component = "vae"
    FUNCTION = "process"
    RETURN_TYPES = ("WANVIDIMAGE_EMBEDS",)
    RETURN_NAMES = ("image_embeds",)

    @classmethod
    def add_devices(cls, required, optional):
        fields = required if cls.component in required else optional
        updated = _insert(fields, cls.component, "load_device", _DEVICE_LINK)
        fields.clear()
        fields.update(updated)

    def process(self, *args, load_device=None, **kwargs):
        codec = self.provider()()
        if self.component in kwargs:
            kwargs[self.component] = _unwrap(kwargs[self.component])
        elif args:
            args = (_unwrap(args[0]), *args[1:])
        with _placement(load_device, codec):
            return getattr(codec, self.FUNCTION)(*args, **kwargs)


class WanVideoImageToVideoEncode(_Codec):
    pass


class WanVideoVACEEncode(_Codec):
    RETURN_NAMES = ("vace_embeds",)


class WanVideoClipVisionEncode(_Codec):
    component = "clip_vision"
    RETURN_TYPES = ("WANVIDIMAGE_CLIPEMBEDS",)


class WanVideoEncode(_Codec):
    FUNCTION = "encode"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    encode = _Codec.process


class WanVideoDecode(_Codec):
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    decode = _Codec.process

    @classmethod
    def VALIDATE_INPUTS(cls, tile_x, tile_y, tile_stride_x, tile_stride_y):
        return cls.provider().VALIDATE_INPUTS(tile_x, tile_y, tile_stride_x, tile_stride_y)


class _AuxLoader(_WanNode):
    FUNCTION = "loadmodel"
    RETURN_TYPES = ("WANVIDEOCONTROLNET",)
    RETURN_NAMES = ("controlnet",)

    def loadmodel(self, *args, device=None, **kwargs):
        loader = self.provider()()
        with _placement(device, loader):
            return loader.loadmodel(*args, **kwargs)


class WanVideoControlnetLoader(_AuxLoader):
    pass


class WanVideoUni3C_ControlnetLoader(_AuxLoader):
    @classmethod
    def add_devices(cls, required, _optional):
        fields = _insert(required, "load_device", "device", _device_choice())
        required.clear()
        required.update(fields)


class FantasyTalkingModelLoader(_AuxLoader):
    RETURN_TYPES = ("FANTASYTALKINGMODEL",)
    RETURN_NAMES = ("model",)


class Wav2VecModelLoader(_AuxLoader):
    RETURN_TYPES = ("WAV2VECMODEL",)
    RETURN_NAMES = ("wav2vec_model",)


class DownloadAndLoadWav2VecModel(Wav2VecModelLoader):
    pass


def load_wanvideo_nodes():
    return {
        "LoadWanVideoT5TextEncoderMultiGPU": LoadWanVideoT5TextEncoder,
        "WanVideoTextEncodeMultiGPU": WanVideoTextEncode,
        "WanVideoTextEncodeCachedMultiGPU": WanVideoTextEncodeCached,
        "WanVideoTextEncodeSingleMultiGPU": WanVideoTextEncodeSingle,
        "WanVideoVAELoaderMultiGPU": WanVideoVAELoader,
        "WanVideoTinyVAELoaderMultiGPU": WanVideoTinyVAELoader,
        "WanVideoBlockSwapMultiGPU": WanVideoBlockSwap,
        "WanVideoImageToVideoEncodeMultiGPU": WanVideoImageToVideoEncode,
        "WanVideoDecodeMultiGPU": WanVideoDecode,
        "WanVideoModelLoaderMultiGPU": WanVideoModelLoader,
        "WanVideoSamplerMultiGPU": WanVideoSampler,
        "WanVideoVACEEncodeMultiGPU": WanVideoVACEEncode,
        "WanVideoEncodeMultiGPU": WanVideoEncode,
        "LoadWanVideoClipTextEncoderMultiGPU": LoadWanVideoClipTextEncoder,
        "WanVideoClipVisionEncodeMultiGPU": WanVideoClipVisionEncode,
        "WanVideoControlnetLoaderMultiGPU": WanVideoControlnetLoader,
        "FantasyTalkingModelLoaderMultiGPU": FantasyTalkingModelLoader,
        "Wav2VecModelLoaderMultiGPU": Wav2VecModelLoader,
        "WanVideoUni3C_ControlnetLoaderMultiGPU": WanVideoUni3C_ControlnetLoader,
        "DownloadAndLoadWav2VecModelMultiGPU": DownloadAndLoadWav2VecModel,
    }
