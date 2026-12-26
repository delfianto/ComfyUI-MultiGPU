"""WanVideoWrapper adapter schemas, provider-local device scopes and saved workflows."""

import json
import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from test_regressions import ROOT, SOURCE, load_module


class _NonCopyable:
    def __deepcopy__(self, _memo):
        raise AssertionError("WanVideo schemas must not be deep-copied")


def _build_fake_wan_package(mm_module):
    pkg_name = "fake_wan_wrapper"
    pkg: Any = ModuleType(pkg_name)
    pkg.__path__ = []

    def make_sub(rel_name, *, has_device=True, has_offload=True):
        full = f"{pkg_name}.{rel_name}"
        mod: Any = ModuleType(full)
        mod.__package__ = full.rpartition(".")[0]
        mod.mm = mm_module
        if has_device:
            mod.device = torch.device("cuda:0")
        if has_offload:
            mod.offload_device = torch.device("cpu")
        return full, mod

    modules = {pkg_name: pkg}
    for rel, has_dev, has_off in (
        ("utils", True, True),
        ("nodes_model_loading", True, True),
        ("nodes_sampler", True, True),
        ("nodes", True, True),
        ("qwen.qwen", True, True),
        ("multitalk.multitalk_loop", True, True),
        ("wanvideo.wan_video_vae", True, False),
        ("controlnet.nodes", False, False),
        ("uni3c.nodes", False, False),
        ("fantasytalking.nodes", False, False),
        ("multitalk.nodes", False, False),
    ):
        full, mod = make_sub(rel, has_device=has_dev, has_offload=has_off)
        modules[full] = mod

    loading = modules[f"{pkg_name}.nodes_model_loading"]
    sampler_mod = modules[f"{pkg_name}.nodes_sampler"]
    main_nodes = modules[f"{pkg_name}.nodes"]
    utils_mod = modules[f"{pkg_name}.utils"]
    qwen_mod = modules[f"{pkg_name}.qwen.qwen"]
    loop_mod = modules[f"{pkg_name}.multitalk.multitalk_loop"]
    vae_mod = modules[f"{pkg_name}.wanvideo.wan_video_vae"]
    cnet_mod = modules[f"{pkg_name}.controlnet.nodes"]
    uni3c_mod = modules[f"{pkg_name}.uni3c.nodes"]
    ft_mod = modules[f"{pkg_name}.fantasytalking.nodes"]
    mt_mod = modules[f"{pkg_name}.multitalk.nodes"]

    marker = _NonCopyable()
    registry: dict[str, Any] = {}

    def register(mod, name, required, optional=None, impl=None, attrs=None):
        schema = {"required": required}
        if optional is not None:
            schema["optional"] = optional
        body = {
            "__module__": mod.__name__,
            "INPUT_TYPES": classmethod(lambda _cls, s=schema: s),
            **(attrs or {}),
        }
        if impl is not None:
            fn_name, fn = impl
            body[fn_name] = fn
        cls = type(name, (), body)
        setattr(mod, name, cls)
        registry[name] = cls
        return cls

    register(
        loading,
        "WanVideoModelLoader",
        {
            "model": (["wan.safetensors"], {"meta": marker}),
            "base_precision": (["fp32", "bf16", "fp16", "fp16_fast"], {"default": "bf16"}),
            "quantization": (["disabled", "fp8_e4m3fn"], {"default": "disabled"}),
            "load_device": (["main_device", "offload_device"], {"default": "offload_device"}),
        },
        {
            "attention_mode": (["sdpa"], {"default": "sdpa"}),
            "compile_args": ("WANCOMPILEARGS",),
            "block_swap_args": ("BLOCKSWAPARGS",),
            "lora": ("WANVIDLORA",),
            "vram_management_args": ("VRAM_MANAGEMENTARGS",),
            "extra_model": ("VACEPATH", {"default": None}),
            "fantasytalking_model": ("FANTASYTALKINGMODEL",),
            "multitalk_model": ("MULTITALKMODEL",),
            "fantasyportrait_model": ("FANTASYPORTRAITMODEL",),
            "rms_norm_function": (["default", "pytorch"], {"default": "default"}),
        },
        (
            "loadmodel",
            lambda _self, **kw: ({"device": str(loading.device), "kwargs": kw},),
        ),
    )

    register(
        loading,
        "WanVideoBlockSwap",
        {
            "blocks_to_swap": ("INT", {"default": 20}),
            "offload_img_emb": ("BOOLEAN", {"default": False}),
            "offload_txt_emb": ("BOOLEAN", {"default": False}),
        },
        {
            "use_non_blocking": ("BOOLEAN", {"default": False}),
            "vace_blocks_to_swap": ("INT", {"default": 0}),
            "prefetch_blocks": ("INT", {"default": 0}),
            "block_swap_debug": ("BOOLEAN", {"default": False}),
        },
        ("setargs", lambda _self, **kw: (kw,)),
    )

    register(
        loading,
        "WanVideoVAELoader",
        {"model_name": (["wan_vae.safetensors"],)},
        {
            "precision": (["fp16", "fp32", "bf16"], {"default": "bf16"}),
            "compile_args": ("WANCOMPILEARGS",),
            "use_cpu_cache": ("BOOLEAN", {"default": False}),
            "verbose": ("BOOLEAN", {"default": False}),
        },
        (
            "loadmodel",
            lambda _self, model_name, precision, **kw: (
                {"vae": model_name, "precision": precision, "kwargs": kw},
            ),
        ),
    )

    register(
        loading,
        "WanVideoTinyVAELoader",
        {"model_name": (["taew.safetensors"],)},
        {
            "precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
            "parallel": ("BOOLEAN", {"default": False}),
        },
        (
            "loadmodel",
            lambda _self, model_name, precision, parallel=False: (
                {"tiny_vae": model_name, "precision": precision, "parallel": parallel},
            ),
        ),
    )

    register(
        loading,
        "LoadWanVideoT5TextEncoder",
        {
            "model_name": (["umt5.safetensors"],),
            "precision": (["fp32", "bf16"], {"default": "bf16"}),
        },
        {
            "load_device": (["main_device", "offload_device"], {"default": "offload_device"}),
            "quantization": (["disabled", "fp8_e4m3fn"], {"default": "disabled"}),
        },
        (
            "loadmodel",
            lambda _self, model_name, precision, load_device="offload_device", quantization="disabled": (
                {
                    "name": model_name,
                    "precision": precision,
                    "slot": load_device,
                    "quantization": quantization,
                    "module_device": str(loading.device),
                },
            ),
        ),
    )

    register(
        loading,
        "LoadWanVideoClipTextEncoder",
        {
            "model_name": (["clip_vision.safetensors"],),
            "precision": (["fp16", "fp32", "bf16"], {"default": "fp16"}),
        },
        {"load_device": (["main_device", "offload_device"], {"default": "offload_device"})},
        (
            "loadmodel",
            lambda _self, model_name, precision, load_device="offload_device": (
                {
                    "clip": model_name,
                    "precision": precision,
                    "slot": load_device,
                    "module_device": str(loading.device),
                },
            ),
        ),
    )

    register(
        sampler_mod,
        "WanVideoSampler",
        {
            "model": ("WANVIDEOMODEL",),
            "image_embeds": ("WANVIDIMAGE_EMBEDS",),
            "steps": ("INT", {"default": 30}),
            "cfg": ("FLOAT", {"default": 6.0}),
            "shift": ("FLOAT", {"default": 5.0}),
            "seed": ("INT", {"default": 0}),
            "force_offload": ("BOOLEAN", {"default": True}),
            "scheduler": (["unipc"], {"default": "unipc"}),
            "riflex_freq_index": ("INT", {"default": 0}),
        },
        {
            "text_embeds": ("WANVIDEOTEXTEMBEDS",),
            "samples": ("LATENT",),
            "denoise_strength": ("FLOAT", {"default": 1.0}),
            "feta_args": ("FETAARGS",),
            "context_options": ("WANVIDCONTEXT",),
            "cache_args": ("CACHEARGS",),
            "flowedit_args": ("FLOWEDITARGS",),
            "batched_cfg": ("BOOLEAN", {"default": False}),
            "slg_args": ("SLGARGS",),
            "rope_function": (["comfy"], {"default": "comfy"}),
            "loop_args": ("LOOPARGS",),
            "experimental_args": ("EXPERIMENTALARGS",),
            "sigmas": ("SIGMAS",),
            "unianimate_poses": ("UNIANIMATE_POSE",),
            "fantasytalking_embeds": ("FANTASYTALKING_EMBEDS",),
            "uni3c_embeds": ("UNI3C_EMBEDS",),
            "multitalk_embeds": ("MULTITALK_EMBEDS",),
            "freeinit_args": ("FREEINITARGS",),
            "start_step": ("INT", {"default": 0}),
            "end_step": ("INT", {"default": -1}),
            "add_noise_to_samples": ("BOOLEAN", {"default": False}),
        },
        (
            "process",
            lambda _self, model, **kw: (
                {
                    "sampler_device": str(sampler_mod.device),
                    "sampler_offload": str(sampler_mod.offload_device),
                    "utils_device": str(utils_mod.device),
                    "utils_offload": str(utils_mod.offload_device),
                    "loop_device": str(loop_mod.device),
                    "loop_offload": str(loop_mod.offload_device),
                    "transformer_main": str(model.model.diffusion_model.main_device),
                    "transformer_offload": str(model.model.diffusion_model.offload_device),
                    "transformer_cache": str(model.model.diffusion_model.cache_device),
                    "kwargs": kw,
                },
                {"denoised": True},
            ),
        ),
    )

    register(
        main_nodes,
        "WanVideoTextEncode",
        {
            "positive_prompt": ("STRING", {"default": ""}),
            "negative_prompt": ("STRING", {"default": ""}),
        },
        {
            "t5": ("WANTEXTENCODER",),
            "force_offload": ("BOOLEAN", {"default": True}),
            "model_to_offload": ("WANVIDEOMODEL",),
            "use_disk_cache": ("BOOLEAN", {"default": False}),
            "device": (["gpu", "cpu"], {"default": "gpu"}),
        },
        (
            "process",
            lambda _self, positive_prompt, negative_prompt, t5=None, device="gpu", **kw: (
                {
                    "pos": positive_prompt,
                    "neg": negative_prompt,
                    "t5": t5,
                    "mode": device,
                    "torch_device": str(
                        main_nodes.mm.get_torch_device() if device == "gpu" else "cpu"
                    ),
                    "kwargs": kw,
                },
            ),
        ),
        {"parse_prompt_weights": lambda _self, prompt: (prompt.strip(), {"tag": 1.2})},
    )

    register(
        main_nodes,
        "WanVideoTextEncodeSingle",
        {"prompt": ("STRING", {"default": ""})},
        {
            "t5": ("WANTEXTENCODER",),
            "force_offload": ("BOOLEAN", {"default": True}),
            "model_to_offload": ("WANVIDEOMODEL",),
            "use_disk_cache": ("BOOLEAN", {"default": False}),
            "device": (["gpu", "cpu"], {"default": "gpu"}),
        },
        (
            "process",
            lambda _self, prompt, t5=None, device="gpu", **kw: (
                {
                    "prompt": prompt,
                    "t5": t5,
                    "mode": device,
                    "torch_device": str(
                        main_nodes.mm.get_torch_device() if device == "gpu" else "cpu"
                    ),
                    "kwargs": kw,
                },
            ),
        ),
    )

    register(
        main_nodes,
        "WanVideoTextEncodeCached",
        {
            "model_name": (["umt5.safetensors"],),
            "precision": (["fp32", "bf16"], {"default": "bf16"}),
            "positive_prompt": ("STRING", {"default": ""}),
            "negative_prompt": ("STRING", {"default": ""}),
            "quantization": (["disabled", "fp8_e4m3fn"], {"default": "disabled"}),
            "use_disk_cache": ("BOOLEAN", {"default": True}),
            "device": (["gpu", "cpu"], {"default": "gpu"}),
        },
        {"extender_args": ("WANVIDEOPROMPTEXTENDER_ARGS",)},
        (
            "process",
            lambda _self, model_name, precision, positive_prompt, negative_prompt, device="gpu", **kw: (
                {
                    "model_name": model_name,
                    "precision": precision,
                    "mode": device,
                    "loader_device": str(loading.device),
                    "qwen_device": str(qwen_mod.device),
                    "qwen_mm": str(qwen_mod.mm.get_torch_device()),
                    "encode_mm": str(main_nodes.mm.get_torch_device()),
                    "kwargs": kw,
                },
                {"neg": negative_prompt},
                positive_prompt,
            ),
        ),
    )

    register(
        main_nodes,
        "WanVideoImageToVideoEncode",
        {
            "width": ("INT", {"default": 832}),
            "height": ("INT", {"default": 480}),
            "num_frames": ("INT", {"default": 81}),
            "noise_aug_strength": ("FLOAT", {"default": 0.0}),
            "start_latent_strength": ("FLOAT", {"default": 1.0}),
            "end_latent_strength": ("FLOAT", {"default": 1.0}),
            "force_offload": ("BOOLEAN", {"default": True}),
        },
        {
            "vae": ("WANVAE",),
            "clip_embeds": ("WANVIDIMAGE_CLIPEMBEDS",),
            "start_image": ("IMAGE",),
            "end_image": ("IMAGE",),
            "control_embeds": ("WANVIDIMAGE_EMBEDS",),
            "fun_or_fl2v_model": ("BOOLEAN", {"default": True}),
            "temporal_mask": ("MASK",),
            "extra_latents": ("LATENT",),
            "tiled_vae": ("BOOLEAN", {"default": False}),
            "add_cond_latents": ("ADD_COND_LATENTS",),
            "augment_empty_frames": ("FLOAT", {"default": 0.0}),
        },
        (
            "process",
            lambda _self, **kw: (
                {
                    "device": str(main_nodes.device),
                    "vae_log_device": str(vae_mod.device),
                    "vae": kw.get("vae"),
                    "augment": kw.get("augment_empty_frames"),
                },
            ),
        ),
    )

    register(
        main_nodes,
        "WanVideoVACEEncode",
        {
            "vae": ("WANVAE",),
            "width": ("INT", {"default": 832}),
            "height": ("INT", {"default": 480}),
            "num_frames": ("INT", {"default": 81}),
            "strength": ("FLOAT", {"default": 1.0}),
            "vace_start_percent": ("FLOAT", {"default": 0.0}),
            "vace_end_percent": ("FLOAT", {"default": 1.0}),
        },
        {
            "input_frames": ("IMAGE",),
            "ref_images": ("IMAGE",),
            "input_masks": ("MASK",),
            "prev_vace_embeds": ("WANVIDIMAGE_EMBEDS",),
            "tiled_vae": ("BOOLEAN", {"default": False}),
        },
        (
            "process",
            lambda _self, vae, **kw: ({"vae": vae, "device": str(main_nodes.device), **kw},),
        ),
    )

    register(
        main_nodes,
        "WanVideoClipVisionEncode",
        {
            "clip_vision": ("CLIP_VISION",),
            "image_1": ("IMAGE",),
            "strength_1": ("FLOAT", {"default": 1.0}),
            "strength_2": ("FLOAT", {"default": 1.0}),
            "crop": (["center", "disabled"], {"default": "center"}),
            "combine_embeds": (["average"], {"default": "average"}),
            "force_offload": ("BOOLEAN", {"default": True}),
        },
        {
            "image_2": ("IMAGE",),
            "negative_image": ("IMAGE",),
            "tiles": ("INT", {"default": 0}),
            "ratio": ("FLOAT", {"default": 0.5}),
        },
        (
            "process",
            lambda _self, clip_vision, **kw: (
                {"clip_vision": clip_vision, "device": str(main_nodes.device), **kw},
            ),
        ),
    )

    register(
        main_nodes,
        "WanVideoEncode",
        {
            "vae": ("WANVAE",),
            "image": ("IMAGE",),
            "enable_vae_tiling": ("BOOLEAN", {"default": False}),
            "tile_x": ("INT", {"default": 272}),
            "tile_y": ("INT", {"default": 272}),
            "tile_stride_x": ("INT", {"default": 144}),
            "tile_stride_y": ("INT", {"default": 128}),
        },
        {
            "noise_aug_strength": ("FLOAT", {"default": 0.0}),
            "latent_strength": ("FLOAT", {"default": 1.0}),
            "mask": ("MASK",),
        },
        (
            "encode",
            lambda _self, vae, **kw: ({"vae": vae, "device": str(main_nodes.device), **kw},),
        ),
    )

    register(
        main_nodes,
        "WanVideoDecode",
        {
            "vae": ("WANVAE",),
            "samples": ("LATENT",),
            "enable_vae_tiling": ("BOOLEAN", {"default": False}),
            "tile_x": ("INT", {"default": 272}),
            "tile_y": ("INT", {"default": 272}),
            "tile_stride_x": ("INT", {"default": 144}),
            "tile_stride_y": ("INT", {"default": 128}),
        },
        {"normalization": (["default", "minmax", "none"], {"advanced": True})},
        (
            "decode",
            lambda _self, vae, **kw: ({"vae": vae, "device": str(main_nodes.device), **kw},),
        ),
        {
            "VALIDATE_INPUTS": classmethod(
                lambda _cls, tx, ty, sx, sy: True if tx > sx and ty > sy else "invalid tiles"
            )
        },
    )

    for aux_mod, aux_name, req, opt in (
        (
            cnet_mod,
            "WanVideoControlnetLoader",
            {
                "model": (["cn.safetensors"],),
                "base_precision": (["bf16"],),
                "quantization": (["disabled"],),
                "load_device": (["main_device", "offload_device"],),
            },
            None,
        ),
        (
            uni3c_mod,
            "WanVideoUni3C_ControlnetLoader",
            {
                "model": (["uni3c.safetensors"],),
                "base_precision": (["fp16"],),
                "quantization": (["disabled"],),
                "load_device": (["main_device", "offload_device"],),
                "attention_mode": (["sdpa", "sageattn"],),
            },
            {"compile_args": ("WANCOMPILEARGS",)},
        ),
        (
            ft_mod,
            "FantasyTalkingModelLoader",
            {"model": (["ft.safetensors"],), "base_precision": (["fp16"],)},
            None,
        ),
        (
            mt_mod,
            "Wav2VecModelLoader",
            {
                "model": (["w2v.safetensors"],),
                "base_precision": (["fp16"],),
                "load_device": (["main_device", "offload_device"],),
            },
            None,
        ),
        (
            ft_mod,
            "DownloadAndLoadWav2VecModel",
            {
                "model": (["facebook/wav2vec2-base-960h"],),
                "base_precision": (["fp16"],),
                "load_device": (["main_device", "offload_device"],),
            },
            None,
        ),
    ):
        register(
            aux_mod,
            aux_name,
            req,
            opt,
            (
                "loadmodel",
                lambda _self, m=aux_mod, **kw: (
                    {"device": str(m.mm.get_torch_device()), "kwargs": kw},
                ),
            ),
        )

    return modules, registry


class WanVideoAdapterTests(unittest.TestCase):
    def setUp(self):
        self.current_device = "cuda:0"
        self.cuda_index = 0
        self.core_get_torch_device = lambda: torch.device("cuda:0")
        self.mm: Any = ModuleType("comfy.model_management")
        self.mm.get_torch_device = self.core_get_torch_device
        self.mm.unet_offload_device = lambda: torch.device("cpu")

        comfy: Any = ModuleType("comfy")
        comfy.model_management = self.mm

        package: Any = ModuleType("mgpu_regression")
        package.__path__ = [str(SOURCE)]
        package.get_current_device = lambda: self.current_device
        package.set_current_device = lambda value: setattr(self, "current_device", value)

        @contextmanager
        def guard(device, **_kwargs):
            previous = self.cuda_index
            if str(device).startswith("cuda:"):
                self.cuda_index = int(str(device).split(":")[1])
            try:
                yield
            finally:
                self.cuda_index = previous

        package.cuda_device_guard = guard
        devices: Any = ModuleType("mgpu_regression.runtime.devices")
        devices.get_device_list = lambda: ["cpu", "cuda:0", "cuda:1"]

        self.wan_modules, self.registry = _build_fake_wan_package(self.mm)
        nodes: Any = ModuleType("nodes")
        nodes.NODE_CLASS_MAPPINGS = self.registry

        self.patcher = patch.dict(
            sys.modules,
            {
                "comfy": comfy,
                "comfy.model_management": self.mm,
                "mgpu_regression": package,
                "mgpu_regression.runtime.devices": devices,
                "nodes": nodes,
                **self.wan_modules,
            },
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.wan = load_module("providers.wanvideo")
        self.adapters = {
            "LoadWanVideoT5TextEncoderMultiGPU": self.wan.LoadWanVideoT5TextEncoder,
            "WanVideoTextEncodeMultiGPU": self.wan.WanVideoTextEncode,
            "WanVideoTextEncodeCachedMultiGPU": self.wan.WanVideoTextEncodeCached,
            "WanVideoTextEncodeSingleMultiGPU": self.wan.WanVideoTextEncodeSingle,
            "WanVideoVAELoaderMultiGPU": self.wan.WanVideoVAELoader,
            "WanVideoTinyVAELoaderMultiGPU": self.wan.WanVideoTinyVAELoader,
            "WanVideoBlockSwapMultiGPU": self.wan.WanVideoBlockSwap,
            "WanVideoImageToVideoEncodeMultiGPU": self.wan.WanVideoImageToVideoEncode,
            "WanVideoDecodeMultiGPU": self.wan.WanVideoDecode,
            "WanVideoModelLoaderMultiGPU": self.wan.WanVideoModelLoader,
            "WanVideoSamplerMultiGPU": self.wan.WanVideoSampler,
            "WanVideoVACEEncodeMultiGPU": self.wan.WanVideoVACEEncode,
            "WanVideoEncodeMultiGPU": self.wan.WanVideoEncode,
            "LoadWanVideoClipTextEncoderMultiGPU": self.wan.LoadWanVideoClipTextEncoder,
            "WanVideoClipVisionEncodeMultiGPU": self.wan.WanVideoClipVisionEncode,
            "WanVideoControlnetLoaderMultiGPU": self.wan.WanVideoControlnetLoader,
            "FantasyTalkingModelLoaderMultiGPU": self.wan.FantasyTalkingModelLoader,
            "Wav2VecModelLoaderMultiGPU": self.wan.Wav2VecModelLoader,
            "WanVideoUni3C_ControlnetLoaderMultiGPU": self.wan.WanVideoUni3C_ControlnetLoader,
            "DownloadAndLoadWav2VecModelMultiGPU": self.wan.DownloadAndLoadWav2VecModel,
        }

    def assert_clean_state(self):
        self.assertEqual(self.current_device, "cuda:0")
        self.assertEqual(self.cuda_index, 0)
        self.assertIs(self.mm.get_torch_device, self.core_get_torch_device)
        for mod in self.wan_modules.values():
            if hasattr(mod, "mm"):
                self.assertIs(mod.mm, self.mm)
            if hasattr(mod, "device"):
                self.assertEqual(mod.device, torch.device("cuda:0"))
            if hasattr(mod, "offload_device"):
                self.assertEqual(mod.offload_device, torch.device("cpu"))

    def test_all_twenty_schemas_preserve_socket_order_and_upstream_isolation(self):
        self.assertEqual(len(self.adapters), 20)
        for name, adapter in self.adapters.items():
            with self.subTest(node=name):
                upstream = self.registry[adapter.__name__].INPUT_TYPES()
                before_req = list(upstream["required"])
                before_opt = list(upstream.get("optional", ()))
                schema = adapter.INPUT_TYPES()
                self.assertIn("required", schema)
                self.assertEqual(adapter.CATEGORY, "multigpu/ecosystem/wanvideo")
                self.assertEqual(list(upstream["required"]), before_req)
                self.assertEqual(list(upstream.get("optional", ())), before_opt)
                self.assertTrue(callable(getattr(adapter, adapter.FUNCTION)))

        loader_schema = self.wan.WanVideoModelLoader.INPUT_TYPES()
        self.assertEqual(
            list(loader_schema["required"]),
            ["model", "base_precision", "quantization", "load_device", "compute_device"],
        )
        opt_keys = list(loader_schema["optional"])
        self.assertEqual(opt_keys[opt_keys.index("extra_model") + 1], "vace_model")

        sampler_req = list(self.wan.WanVideoSampler.INPUT_TYPES()["required"])
        self.assertEqual(sampler_req[:3], ["model", "compute_device", "image_embeds"])

        uni3c_req = list(self.wan.WanVideoUni3C_ControlnetLoader.INPUT_TYPES()["required"])
        self.assertEqual(
            uni3c_req,
            [
                "model",
                "base_precision",
                "quantization",
                "load_device",
                "device",
                "attention_mode",
            ],
        )

        self.assertEqual(
            list(self.wan.LoadWanVideoT5TextEncoder.INPUT_TYPES()["optional"]),
            ["device", "quantization"],
        )
        self.assertEqual(
            list(self.wan.WanVideoTextEncode.INPUT_TYPES()["optional"])[:3],
            ["t5", "load_device", "force_offload"],
        )
        self.assertEqual(
            list(self.wan.WanVideoTextEncodeCached.INPUT_TYPES()["required"])[-1],
            "load_device",
        )
        self.assertEqual(
            list(self.wan.WanVideoVAELoader.INPUT_TYPES()["optional"])[:3],
            ["load_device", "precision", "compile_args"],
        )
        self.assertEqual(
            list(self.wan.WanVideoImageToVideoEncode.INPUT_TYPES()["optional"])[:3],
            ["vae", "load_device", "clip_embeds"],
        )
        for codec in (
            self.wan.WanVideoDecode,
            self.wan.WanVideoEncode,
            self.wan.WanVideoVACEEncode,
            self.wan.WanVideoClipVisionEncode,
        ):
            self.assertEqual(list(codec.INPUT_TYPES()["required"])[1], "load_device")

    def test_saved_example_workflows_match_adapter_schemas(self):
        api_dir = ROOT / "ci/example_workflows_api"
        ui_dir = ROOT / "docs/example_workflows"
        api_files = sorted(api_dir.glob("*WanVideo*.json"))
        ui_files = sorted(ui_dir.glob("*WanVideo*.json"))
        self.assertTrue(api_files)
        self.assertTrue(ui_files)

        for path in api_files:
            graph = json.loads(path.read_text(encoding="utf-8"))
            for node in graph.values():
                class_type = node.get("class_type", "")
                if class_type not in self.adapters:
                    continue
                schema = self.adapters[class_type].INPUT_TYPES()
                declared = set(schema["required"]) | set(schema.get("optional", ()))
                self.assertLessEqual(set(node["inputs"]), declared, (path.name, class_type))

        for path in ui_files:
            canvas = json.loads(path.read_text(encoding="utf-8"))
            for node in canvas.get("nodes", ()):
                class_type = node.get("type", "")
                if class_type not in self.adapters:
                    continue
                adapter = self.adapters[class_type]
                schema = adapter.INPUT_TYPES()
                declared = set(schema["required"]) | set(schema.get("optional", ()))
                inputs = {slot["name"] for slot in node.get("inputs", ())}
                outputs = [slot["name"] for slot in node.get("outputs", ())]
                self.assertLessEqual(inputs, declared, (path.name, class_type))
                self.assertEqual(outputs, list(adapter.RETURN_NAMES), (path.name, class_type))

    def test_model_loader_aliases_vace_and_sampler_scopes_swap_devices(self):
        loader = self.wan.WanVideoModelLoader()
        model, device = loader.loadmodel(
            model="wan.safetensors",
            base_precision="bf16",
            compute_device="cuda:1",
            quantization="disabled",
            load_device="offload_device",
            vace_model="legacy_vace.safetensors",
        )
        self.assertEqual(device, "cuda:1")
        self.assertEqual(model["device"], "cuda:1")
        self.assertEqual(model["kwargs"]["extra_model"], "legacy_vace.safetensors")
        self.assertNotIn("vace_model", model["kwargs"])

        explicit, _ = loader.loadmodel(
            model="wan.safetensors",
            base_precision="bf16",
            compute_device="cuda:0",
            quantization="disabled",
            load_device="offload_device",
            extra_model="primary.safetensors",
            vace_model="legacy_vace.safetensors",
        )
        self.assertEqual(explicit["kwargs"]["extra_model"], "primary.safetensors")

        (swap_cfg,) = self.wan.WanVideoBlockSwap().setargs(
            blocks_to_swap=24, swap_device="cuda:0", prefetch_blocks=1
        )
        self.assertEqual(
            swap_cfg, {"blocks_to_swap": 24, "prefetch_blocks": 1, "swap_device": "cuda:0"}
        )

        transformer = SimpleNamespace(
            main_device=torch.device("cuda:0"),
            offload_device=torch.device("cpu"),
            cache_device=torch.device("cpu"),
        )
        patcher = SimpleNamespace(
            model=SimpleNamespace(diffusion_model=transformer),
            model_options={"transformer_options": {"block_swap_args": swap_cfg}},
        )
        samples, denoised = self.wan.WanVideoSampler().process(
            model=patcher,
            compute_device="cuda:1",
            image_embeds={},
            steps=4,
        )
        self.assertTrue(denoised["denoised"])
        self.assertEqual(samples["sampler_device"], "cuda:1")
        self.assertEqual(samples["utils_device"], "cuda:1")
        self.assertEqual(samples["loop_device"], "cuda:1")
        self.assertEqual(samples["sampler_offload"], "cuda:0")
        self.assertEqual(samples["utils_offload"], "cuda:0")
        self.assertEqual(samples["loop_offload"], "cuda:0")
        self.assertEqual(samples["transformer_main"], "cuda:1")
        self.assertEqual(samples["transformer_offload"], "cuda:0")
        self.assertEqual(samples["transformer_cache"], "cuda:0")
        self.assertEqual(transformer.main_device, torch.device("cuda:0"))
        self.assertEqual(transformer.offload_device, torch.device("cpu"))
        self.assertEqual(transformer.cache_device, torch.device("cpu"))
        self.assert_clean_state()

    def test_encoders_codecs_and_auxiliary_loaders_route_provider_local_devices(self):
        t5, t5_dev = self.wan.LoadWanVideoT5TextEncoder().loadmodel(
            model_name="umt5.safetensors", precision="bf16", device="cuda:1"
        )
        self.assertEqual(t5_dev, "cuda:1")
        self.assertEqual(t5["slot"], "main_device")
        self.assertEqual(t5["module_device"], "cuda:1")

        cpu_clip, clip_dev = self.wan.LoadWanVideoClipTextEncoder().loadmodel(
            model_name="clip.safetensors", precision="fp16", device="cpu"
        )
        self.assertEqual(clip_dev, "cpu")
        self.assertEqual(cpu_clip["slot"], "offload_device")
        self.assertEqual(cpu_clip["module_device"], "cpu")

        # Both unwrapped payloads and legacy 1-tuple payloads must work.
        for payload in (t5, (t5,)):
            (encoded,) = self.wan.WanVideoTextEncode().process(
                positive_prompt="sky",
                negative_prompt="blur",
                t5=payload,
                load_device="cuda:1",
            )
            self.assertIs(encoded["t5"], t5)
            self.assertEqual(encoded["mode"], "gpu")
            self.assertEqual(encoded["torch_device"], "cuda:1")

        (single,) = self.wan.WanVideoTextEncodeSingle().process(
            prompt="ocean", t5=t5, load_device="cpu"
        )
        self.assertEqual(single["mode"], "cpu")
        self.assertEqual(single["torch_device"], "cpu")
        self.assertEqual(
            self.wan.WanVideoTextEncode().parse_prompt_weights(" hello "),
            ("hello", {"tag": 1.2}),
        )

        cached, neg, prompt_out = self.wan.WanVideoTextEncodeCached().process(
            model_name="umt5.safetensors",
            precision="bf16",
            positive_prompt="city",
            negative_prompt="noise",
            load_device="cuda:1",
        )
        self.assertEqual(prompt_out, "city")
        self.assertEqual(neg, {"neg": "noise"})
        self.assertEqual(cached["loader_device"], "cuda:1")
        self.assertEqual(cached["qwen_device"], "cuda:1")
        self.assertEqual(cached["qwen_mm"], "cuda:1")
        self.assertEqual(cached["encode_mm"], "cuda:1")

        vae, vae_dev = self.wan.WanVideoVAELoader().loadmodel(
            model_name="wan_vae.safetensors", load_device="cuda:1", use_cpu_cache=True
        )
        self.assertEqual(vae_dev, "cuda:1")
        self.assertEqual(vae["precision"], "bf16")
        self.assertEqual(vae["kwargs"]["use_cpu_cache"], True)

        tiny_vae, _ = self.wan.WanVideoTinyVAELoader().loadmodel(
            model_name="taew.safetensors", load_device="cuda:1"
        )
        self.assertEqual(tiny_vae["precision"], "fp16")

        (i2v,) = self.wan.WanVideoImageToVideoEncode().process(
            width=832,
            height=480,
            num_frames=17,
            noise_aug_strength=0.0,
            start_latent_strength=1.0,
            end_latent_strength=1.0,
            force_offload=True,
            vae=(vae,),
            load_device="cuda:1",
            augment_empty_frames=0.5,
        )
        self.assertIs(i2v["vae"], vae)
        self.assertEqual(i2v["device"], "cuda:1")
        self.assertEqual(i2v["vae_log_device"], "cuda:1")
        self.assertEqual(i2v["augment"], 0.5)

        (decoded,) = self.wan.WanVideoDecode().decode(
            vae=vae, load_device="cuda:1", samples={}, normalization="none"
        )
        self.assertEqual(decoded["device"], "cuda:1")
        self.assertEqual(decoded["normalization"], "none")
        self.assertIs(self.wan.WanVideoDecode.VALIDATE_INPUTS(272, 272, 144, 128), True)
        self.assertEqual(
            self.wan.WanVideoDecode.VALIDATE_INPUTS(128, 272, 144, 128), "invalid tiles"
        )

        for aux in (
            self.wan.WanVideoControlnetLoader,
            self.wan.WanVideoUni3C_ControlnetLoader,
            self.wan.FantasyTalkingModelLoader,
            self.wan.Wav2VecModelLoader,
            self.wan.DownloadAndLoadWav2VecModel,
        ):
            (loaded,) = aux().loadmodel(model="x", device="cuda:1")
            self.assertEqual(loaded["device"], "cuda:1")

        # Matching ambient device leaves module.mm unwrapped and restores after errors.
        cnet_mod = self.wan_modules["fake_wan_wrapper.controlnet.nodes"]

        def check_matching_and_fail(**_kw):
            self.assertIs(cnet_mod.mm, self.mm)
            raise ValueError("aux load failed")

        with patch.object(
            self.registry["WanVideoControlnetLoader"],
            "loadmodel",
            side_effect=check_matching_and_fail,
        ):
            with self.assertRaisesRegex(ValueError, "aux load failed"):
                self.wan.WanVideoControlnetLoader().loadmodel(model="x", device="cuda:0")

        self.assert_clean_state()


if __name__ == "__main__":
    unittest.main()
