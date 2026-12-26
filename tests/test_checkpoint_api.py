"""Verify native checkpoint delegation and independent component placement."""

import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_regressions import SOURCE, load_module


class CheckpointAPITests(unittest.TestCase):
    def setUp(self):
        package = ModuleType("mgpu_regression")
        package.__dict__.update(
            __path__=[str(SOURCE)], cuda_device_guard=lambda *a, **kw: nullcontext()
        )
        self.register = Mock()
        self.route = Mock(side_effect=lambda obj, device: obj)
        self.model = SimpleNamespace(model=SimpleNamespace(), cached_patcher_init=object())
        self.clip = SimpleNamespace(patcher=SimpleNamespace(model=SimpleNamespace()))
        self.vae = SimpleNamespace(patcher=SimpleNamespace(model=SimpleNamespace()))
        self.core = Mock(return_value=(self.model, self.clip, self.vae, None))
        sd = SimpleNamespace(load_checkpoint_guess_config=self.core)
        modules = {
            "mgpu_regression": package,
            "mgpu_regression.runtime.devices": SimpleNamespace(
                get_device_list=lambda: ["cpu", "cuda:0"]
            ),
            "mgpu_regression.distorch.safetensors": SimpleNamespace(
                register_patched_safetensor_modelpatcher=self.register
            ),
            "mgpu_regression.runtime.routing": SimpleNamespace(route_output=self.route),
            "folder_paths": SimpleNamespace(
                get_filename_list=lambda key: ["ckpt.safetensors"],
                get_folder_paths=lambda key: ["embeddings"],
                get_full_path_or_raise=lambda key, name: name,
            ),
            "comfy": SimpleNamespace(sd=sd),
            "comfy.sd": sd,
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.loader = load_module("loaders.checkpoints")
        self.devices = dict(unet_device="cuda:0", clip_device="cuda:0", vae_device="cuda:0")

    def load(self, **config):
        return self.loader.load_checkpoint_with_placement("ckpt", self.devices, config)

    def test_single_pass_preserves_core_reload_factory_and_outputs(self):
        factory = self.model.cached_patcher_init
        self.assertEqual(self.load(), (self.model, self.clip, self.vae))
        self.assertIs(self.model.cached_patcher_init, factory)
        self.core.assert_called_once_with(
            "ckpt",
            output_model=True,
            output_clip=True,
            output_vae=True,
            output_clipvision=False,
            embedding_directory=["embeddings"],
            disable_dynamic=False,
            model_options={"load_device": torch.device("cuda:0")},
            te_model_options={"load_device": torch.device("cuda:0")},
        )
        self.register.assert_not_called()

    def test_separate_vae_only_requests_decoder(self):
        self.devices.update(vae_device="cpu", clip_device="cuda:1")
        self.core.side_effect = [(self.model, self.clip, None, None), (None, None, self.vae, None)]
        self.assertEqual(self.load(), (self.model, self.clip, self.vae))
        first, second = [call.kwargs for call in self.core.call_args_list]
        self.assertFalse(first["output_vae"])
        self.assertEqual(first["te_model_options"]["load_device"], torch.device("cuda:1"))
        self.assertEqual(second["model_options"]["load_device"], torch.device("cpu"))
        self.assertFalse(second["output_model"] or second["output_clip"])
        self.assertTrue(second["output_vae"])

    def test_auto_checkpoint_components_use_core_independently(self):
        loader = self.loader.CheckpointLoaderAdvancedDisTorch2MultiGPU()
        for unet, clip in (("auto", ""), ("", "auto"), ("auto", "auto")):
            self.core.reset_mock()
            loader.load_checkpoint(
                "checkpoint", "cuda:0", 4, "cpu", "cuda:0", 2, "cpu", "cpu", unet, clip
            )
            first, second = [c.kwargs for c in self.core.call_args_list]
            self.assertEqual(first["disable_dynamic"], not unet)
            self.assertEqual(second["output_clip"], bool(unet) != bool(clip))
            self.assertEqual(second["disable_dynamic"], not clip)

    def test_cpu_encoder_can_share_dynamic_model_pass(self):
        self.devices["clip_device"] = "cpu"
        self.load(clip_allocation="#cpu;1;cpu")
        self.assertFalse(self.core.call_args.kwargs["disable_dynamic"])
        self.assertEqual(self.core.call_count, 1)
        self.register.assert_called_once_with(self.clip.patcher)
        self.assertTrue(getattr(self.clip.patcher, "is_clip", False))

    def test_invalid_lora_mode_fails_before_reading_weights(self):
        with self.assertRaisesRegex(ValueError, "Unknown LoRA mode"):
            self.load(lora_mode="invalid")
        self.core.assert_not_called()

    def test_fixed_metadata_is_component_local(self):
        schema = self.loader.CheckpointLoaderAdvancedDisTorch2MultiGPU.INPUT_TYPES()
        self.assertEqual(schema["required"]["unet_virtual_vram_gb"][1]["default"], 0.0)
        self.assertEqual(schema["required"]["clip_virtual_vram_gb"][1]["default"], 0.0)
        self.assertIs(schema["optional"]["eject_models"][1]["default"], False)
        self.assertEqual(schema["optional"]["lora_mode"][1]["default"], "auto")
        self.load(
            unet_allocation="#cuda:0;4;cpu",
            clip_allocation="#cuda:0;2;cpu",
            high_precision_loras=False,
            eject_models=True,
            lora_mode="native",
        )
        self.assertEqual(self.core.call_count, 1)
        self.assertTrue(self.core.call_args.kwargs["disable_dynamic"])
        self.assertTrue(self.model._distorch_v2_meta["eject_models"])
        self.assertFalse(self.clip.patcher._distorch_v2_meta["eject_models"])
        self.assertFalse(getattr(self.model, "is_clip", False))
        self.assertTrue(getattr(self.clip.patcher, "is_clip", False))
        self.assertFalse(self.model._distorch_v2_meta["high_precision_loras"])
        self.assertFalse(hasattr(self.model.model, "_distorch_high_precision_loras"))
        self.assertEqual(self.clip.patcher._distorch_v2_meta["lora_mode"], "native")
        self.assertFalse(hasattr(self.vae.patcher, "_distorch_v2_meta"))

    def test_absent_encoder_and_vae_placeholder_are_preserved(self):
        invalid = SimpleNamespace(first_stage_model=None)
        self.core.return_value = (self.model, None, invalid, None)
        self.assertEqual(self.load(), (self.model, None, invalid))
        self.route.assert_called_once_with(self.model, torch.device("cuda:0"))

    def test_core_failure_is_not_retried(self):
        self.core.side_effect = RuntimeError("unsupported")
        with self.assertRaisesRegex(RuntimeError, "unsupported"):
            self.load()
        self.assertEqual(self.core.call_count, 1)
        self.register.assert_not_called()

    def test_unified_checkpoint_loader_supports_four_arg_placement_and_optional_sharding(self):
        adv_cls = self.loader.CheckpointLoaderAdvancedMultiGPU
        dt2_cls = self.loader.CheckpointLoaderAdvancedDisTorch2MultiGPU
        self.assertEqual(adv_cls.CATEGORY, "multigpu/core")
        self.assertFalse(getattr(adv_cls, "DEPRECATED", False))
        self.assertEqual(dt2_cls.CATEGORY, "multigpu/legacy")
        self.assertTrue(dt2_cls.DEPRECATED)

        schema = adv_cls.INPUT_TYPES()
        self.assertEqual(
            list(schema["required"]),
            ["ckpt_name", "unet_device", "clip_device", "vae_device"],
        )
        self.assertEqual(schema["optional"]["unet_offload_mode"][1]["default"], "auto")
        self.assertEqual(schema["optional"]["clip_offload_mode"][1]["default"], "auto")

        loader = adv_cls()
        # Classic 4-argument call keeps native dynamic loading without DisTorch2 hooks.
        self.assertEqual(
            loader.load_checkpoint("ckpt.safetensors", "cuda:0", "cuda:0", "cuda:0"),
            (self.model, self.clip, self.vae),
        )
        self.assertFalse(self.core.call_args.kwargs["disable_dynamic"])
        self.register.assert_not_called()

        # Unified per-component sharding activates DisTorch2 independently for UNet and CLIP.
        self.core.reset_mock()
        loader.load_checkpoint(
            "ckpt.safetensors",
            "cuda:0",
            "cuda:0",
            "cuda:0",
            unet_offload_mode="virtual_vram",
            unet_virtual_vram_gb=4.0,
            unet_donor_device="cpu",
            clip_offload_mode="expert",
            clip_expert_mode_allocations="cuda:0,1gb;cpu,*",
            eject_models=True,
            lora_mode="runtime",
        )
        self.assertTrue(self.core.call_args.kwargs["disable_dynamic"])
        self.assertIn("cuda:0;4.0;cpu", self.model._distorch_v2_meta["full_allocation"])
        self.assertEqual(
            self.clip.patcher._distorch_v2_meta["full_allocation"], "cuda:0,1gb;cpu,*#cuda:0"
        )
        self.assertTrue(self.clip.patcher.is_clip)
        self.assertEqual(self.model._distorch_v2_meta["lora_mode"], "runtime")

        # Connected MULTIGPU_PLAN overrides unet, clip, and vae roles from one plan object.
        self.core.reset_mock()
        self.register.reset_mock()
        self.assertIn("plan", schema["optional"])
        plan = {
            "version": 1,
            "eject_models": True,
            "lora_mode": "native",
            "roles": {
                "unet": {
                    "device": "cuda:0",
                    "offload_mode": "virtual_vram",
                    "virtual_vram_gb": 3.0,
                    "donor_device": "cpu",
                    "expert_mode_allocations": "",
                },
                "clip": {
                    "device": "cpu",
                    "offload_mode": "auto",
                    "virtual_vram_gb": 0.0,
                    "donor_device": "cpu",
                    "expert_mode_allocations": "",
                },
                "vae": {
                    "device": "cuda:0",
                    "offload_mode": "auto",
                    "virtual_vram_gb": 0.0,
                    "donor_device": "cpu",
                    "expert_mode_allocations": "",
                },
            },
        }
        loader.load_checkpoint(
            "ckpt.safetensors",
            "cpu",
            "cuda:0",
            "cpu",
            plan=plan,
        )
        self.assertEqual(
            self.core.call_args.kwargs["model_options"]["load_device"], torch.device("cuda:0")
        )
        self.assertEqual(
            self.core.call_args.kwargs["te_model_options"]["load_device"], torch.device("cpu")
        )
        self.assertIn("cuda:0;3.0;cpu", self.model._distorch_v2_meta["full_allocation"])
        self.assertEqual(self.model._distorch_v2_meta["lora_mode"], "native")
