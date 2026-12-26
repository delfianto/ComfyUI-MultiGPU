"""Loader contract, failures, cancellation and concurrent device isolation."""

import asyncio
import inspect
import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
from test_regressions import SOURCE, load_module


class LoaderExecutionTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "device": "cuda:0",
            "text_encoder_device": "cuda:0",
            "unet_offload_device": "cpu",
        }
        self.package: Any = ModuleType("mgpu_regression")
        self.package.__path__ = [str(SOURCE)]
        for name in self.state:
            setattr(self.package, f"get_current_{name}", lambda name=name: self.state[name])
            setattr(
                self.package,
                f"set_current_{name}",
                lambda value, name=name: self.state.__setitem__(name, value),
            )
        self.cuda = 0

        @contextmanager
        def cuda_guard(device, **_kwargs):
            previous = self.cuda
            self.cuda = int(device.split(":")[1])
            try:
                yield
            finally:
                self.cuda = previous

        self.package.cuda_device_guard = cuda_guard
        devices: Any = ModuleType("mgpu_regression.runtime.devices")
        devices.get_device_list = lambda: ["cpu", "cuda:0", "cuda:1"]
        distorch: Any = ModuleType("mgpu_regression.distorch.safetensors")
        self.registration = Mock()
        distorch.register_patched_safetensor_modelpatcher = self.registration
        self.core = object()
        self.legacy = object()
        self.patcher = SimpleNamespace(CoreModelPatcher=self.core, ModelPatcher=self.legacy)
        comfy: Any = ModuleType("comfy")
        comfy.model_patcher = self.patcher
        comfy.model_management = SimpleNamespace(current_loaded_models=[])
        self.modules = patch.dict(
            sys.modules,
            {
                "mgpu_regression": self.package,
                "mgpu_regression.runtime.devices": devices,
                "mgpu_regression.distorch.safetensors": distorch,
                "comfy": comfy,
                "comfy.model_patcher": self.patcher,
                "comfy.model_management": comfy.model_management,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.wrappers: Any = load_module("loaders.factories")
        self.wrappers.logger = SimpleNamespace(info=Mock(), mgpu_mm_log=Mock())
        self.factories = [
            ("override_class", "device", "device", False),
            ("override_class_offload", "device", "device", False),
            ("override_class_clip", "device", "text_encoder_device", False),
            ("override_class_clip_no_device", "device", "text_encoder_device", False),
            ("override_class_with_distorch_gguf", "device", "device", True),
            ("override_class_with_distorch_clip", "device", "text_encoder_device", True),
            ("override_class_with_distorch_clip_no_device", "device", "text_encoder_device", True),
            ("override_class_with_distorch_safetensor_v2", "compute_device", "device", True),
            (
                "override_class_with_distorch_safetensor_v2_clip",
                "device",
                "text_encoder_device",
                True,
            ),
            (
                "override_class_with_distorch_safetensor_v2_clip_no_device",
                "device",
                "text_encoder_device",
                True,
            ),
        ]

    def node(self, factory, load):
        provider = type("Provider", (), {"FUNCTION": "load", "load": load})
        return getattr(self.wrappers, factory)(provider)()

    def assert_restored(self):
        self.assertEqual(
            self.state,
            {"device": "cuda:0", "text_encoder_device": "cuda:0", "unet_offload_device": "cpu"},
        )
        self.assertIs(self.patcher.CoreModelPatcher, self.core)
        self.assertEqual(self.cuda, 0)

    def test_wan_provider_failure_restores_both_device_selectors(self):
        provider = SimpleNamespace(device="cuda:0")

        def fail(*_args, **_kwargs):
            self.assertEqual(str(provider.device), "cuda:1")
            raise RuntimeError("provider failed")

        nodes = SimpleNamespace(
            NODE_CLASS_MAPPINGS={"WanVideoModelLoader": lambda: SimpleNamespace(loadmodel=fail)}
        )
        with patch.dict(sys.modules, {"nodes": nodes, "folder_paths": ModuleType("folder_paths")}):
            wan = load_module("providers.wanvideo")
            with (
                patch.object(wan, "_loader_module", return_value=provider),
                patch.object(
                    wan.mm, "get_torch_device", self.package.get_current_device, create=True
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "provider failed"):
                    wan.WanVideoModelLoader().loadmodel(
                        "model", "fp16", "cuda:1", "disabled", "cpu"
                    )
        self.assertEqual(provider.device, "cuda:0")
        self.assert_restored()

    def test_florence_selects_text_encoder_and_restores_both_device_scopes(self):
        for asynchronous in (False, True):
            for fail in (False, True):
                with self.subTest(asynchronous=asynchronous, fail=fail):

                    def check(fail=fail):
                        self.assertEqual(self.state["device"], "cuda:1")
                        self.assertEqual(self.state["text_encoder_device"], "cuda:1")
                        self.assertEqual(self.state["unet_offload_device"], "cuda:0")
                        self.assertEqual(self.cuda, 1)
                        if fail:
                            raise ValueError("Florence provider failed")
                        return ({"patcher": object()},)

                    def sync_load(_self, **kwargs):
                        self.assertEqual(kwargs, {"model": "Florence-2-base", "precision": "fp16"})
                        return check()

                    async def async_load(_self, **kwargs):
                        await asyncio.sleep(0)
                        return sync_load(_self, **kwargs)

                    provider = type(
                        "FlorenceProvider",
                        (),
                        {
                            "FUNCTION": "loadmodel",
                            "loadmodel": async_load if asynchronous else sync_load,
                        },
                    )
                    node = self.wrappers.override_class_offload(provider, text_encoder=True)()

                    def execute(node=node, asynchronous=asynchronous):
                        result = node.override(
                            model="Florence-2-base",
                            precision="fp16",
                            device="cuda:1",
                            offload_device="cuda:0",
                        )
                        return asyncio.run(result) if asynchronous else result

                    if fail:
                        with self.assertRaisesRegex(ValueError, "Florence provider failed"):
                            execute()
                    else:
                        self.assertIn("patcher", execute()[0])
                    self.assert_restored()

    def test_sync_results_failures_and_metadata(self):
        for factory, parameter, state_key, distributed in self.factories:
            for failure in (None, "provider", "output", "registration"):
                with self.subTest(factory=factory, failure=failure):

                    def load(_self, state_key=state_key, failure=failure, **kwargs):
                        self.assertEqual(self.state[state_key], "cuda:1")
                        self.assertTrue(kwargs["future_option"])
                        if failure == "provider":
                            raise ValueError("provider failure")
                        return (
                            ()
                            if failure == "output"
                            else (SimpleNamespace(model=SimpleNamespace()),)
                        )

                    node = self.node(factory, load)
                    self.assertFalse(inspect.iscoroutinefunction(node.override))
                    kwargs = {parameter: "cuda:1", "future_option": True}
                    if distributed:
                        kwargs["virtual_vram_gb"] = 1.0
                    self.registration.side_effect = (
                        ValueError("registration failure") if failure == "registration" else None
                    )
                    if failure == "provider" or (
                        distributed and failure in ("output", "registration")
                    ):
                        with self.assertRaises((ValueError, IndexError)):
                            node.override(**kwargs)
                    else:
                        result = node.override(**kwargs)
                        if distributed:
                            self.assertIn(
                                "cuda:1;1.0;cpu",
                                result[0]._distorch_v2_meta["full_allocation"],
                            )
                    self.assert_restored()

    def test_async_success_failure_and_cancellation_all_wrappers(self):
        async def exercise():
            for factory, parameter, state_key, distributed in self.factories:
                for failure in (None, "provider", "output", "cancel"):
                    with self.subTest(factory=factory, failure=failure):
                        entered = asyncio.Event()
                        resume = asyncio.Event()

                        def verify(state_key=state_key, factory=factory, distributed=distributed):
                            self.assertEqual(self.state[state_key], "cuda:1")
                            if "safetensor_v2" in factory and distributed:
                                self.assertIs(self.patcher.CoreModelPatcher, self.core)

                        async def load(
                            _self,
                            verify=verify,
                            entered=entered,
                            resume=resume,
                            failure=failure,
                            **kwargs,
                        ):
                            self.assertTrue(kwargs["future_option"])
                            verify()
                            entered.set()
                            try:
                                await resume.wait()
                                verify()
                                await asyncio.sleep(0)
                                verify()
                                if failure == "provider":
                                    raise ValueError("async provider failure")
                                return (
                                    ()
                                    if failure == "output"
                                    else (
                                        SimpleNamespace(
                                            patcher=SimpleNamespace(model=SimpleNamespace())
                                        ),
                                    )
                                )
                            finally:
                                verify()

                        node = self.node(factory, load)
                        self.assertTrue(inspect.iscoroutinefunction(node.override))
                        kwargs = {parameter: "cuda:1", "future_option": True}
                        if distributed:
                            kwargs["virtual_vram_gb"] = 1.0
                        if factory == "override_class_offload":
                            kwargs["offload_device"] = "cuda:1"
                        task = asyncio.create_task(node.override(**kwargs))
                        await entered.wait()
                        self.assert_restored()
                        if failure == "cancel":
                            task.cancel()
                        else:
                            resume.set()
                        if failure == "cancel":
                            with self.assertRaises(asyncio.CancelledError):
                                await task
                        elif failure == "provider" or (distributed and failure == "output"):
                            with self.assertRaises((ValueError, IndexError)):
                                await task
                        else:
                            result = await task
                            if distributed:
                                self.assertIn(
                                    "cuda:1;1.0;cpu",
                                    result[0].patcher._distorch_v2_meta["full_allocation"],
                                )
                        self.assert_restored()

        with (
            patch.object(torch.cuda, "is_initialized", return_value=True),
            patch.object(torch.cuda, "current_device", side_effect=lambda: self.cuda),
            patch.object(
                torch.cuda, "set_device", side_effect=lambda device: setattr(self, "cuda", device)
            ),
        ):
            asyncio.run(exercise())

    def test_legacy_donor_order_and_provider_keywords(self):
        for factory in (
            "override_class_with_distorch_gguf",
            "override_class_with_distorch_clip",
            "override_class_with_distorch_clip_no_device",
        ):
            patcher = SimpleNamespace(model=object())

            def load(_self, *, future_option, output=patcher):
                self.assertTrue(future_option)
                return (SimpleNamespace(patcher=output),)

            node = self.node(factory, load)
            node.override(
                device="cuda:1", virtual_vram_gb=2.0, use_other_vram=True, future_option=True
            )
            self.assertEqual(
                patcher._distorch_v2_meta, {"full_allocation": "#cuda:1;2.0;cuda:0,cpu"}
            )
            self.assert_restored()

    def test_distorch2_defaults_to_automatic_placement_and_lora_auto(self):
        provider = type(
            "ProviderWithSchema",
            (),
            {
                "INPUT_TYPES": classmethod(lambda _cls: {"required": {}}),
                "FUNCTION": "load",
                "load": lambda _self: (SimpleNamespace(model=object()),),
            },
        )
        node = self.wrappers.override_class_with_distorch_safetensor_v2(provider)()
        optional = node.INPUT_TYPES()["optional"]
        self.assertEqual(optional["virtual_vram_gb"][1]["default"], 0.0)
        self.assertIs(optional["eject_models"][1]["default"], False)
        self.assertEqual(optional["lora_mode"][1]["default"], "auto")
        (model,) = node.override(compute_device="cuda:0")
        self.registration.assert_not_called()
        self.assertFalse(hasattr(model, "_distorch_v2_meta"))
        self.assert_restored()

    def test_encoder_split_sets_is_clip_and_multi_output_loader_routes_all_outputs(self):
        clip_patcher = SimpleNamespace(model=SimpleNamespace())
        clip_node = self.node(
            "override_class_with_distorch_safetensor_v2_clip",
            lambda _self, **_kw: (SimpleNamespace(patcher=clip_patcher),),
        )
        clip_node.override(device="cuda:1", virtual_vram_gb=1.0)
        self.assertTrue(getattr(clip_patcher, "is_clip", False))

        unet_patcher = SimpleNamespace(model=SimpleNamespace())
        unet_node = self.node(
            "override_class_with_distorch_safetensor_v2",
            lambda _self, **_kw: (unet_patcher,),
        )
        unet_node.override(compute_device="cuda:1", virtual_vram_gb=1.0)
        self.assertFalse(getattr(unet_patcher, "is_clip", False))

        routing_mod: Any = ModuleType("mgpu_regression.runtime.routing")
        routed_calls = []

        def fake_route(value, target=None, offload=None, **options):
            routed_calls.append((value, target, offload, options))
            return value

        routing_mod.route_output = fake_route
        outputs = tuple(
            SimpleNamespace(patcher=SimpleNamespace(add_callback_with_key=Mock())) for _ in range(4)
        )
        with patch.dict(sys.modules, {"mgpu_regression.runtime.routing": routing_mod}):
            provider = type(
                "MultiOutProvider",
                (),
                {"FUNCTION": "load", "load": lambda _self: outputs},
            )
            multi_node = self.wrappers.override_class(provider, direct_model=True)()
            self.assertEqual(multi_node.override(device="cpu"), outputs)
        self.assertEqual(len(routed_calls), 4)
        for index, (val, target, offload, options) in enumerate(routed_calls):
            self.assertIs(val, outputs[index])
            self.assertEqual(target, "cpu")
            self.assertIsNone(offload)
            self.assertEqual(options, {"direct_model": True} if index == 0 else {})
        self.assert_restored()

    def test_lora_mode_is_local_to_placement_and_changes_cache_key(self):
        def load(_self):
            return (SimpleNamespace(model=SimpleNamespace()),)

        node = self.node("override_class_with_distorch_safetensor_v2", load)
        keys = set()
        for mode in ("auto", "runtime", "merged", "native"):
            (model,) = node.override(compute_device="cuda:0", virtual_vram_gb=1.0, lora_mode=mode)
            self.assertEqual(model._distorch_v2_meta["lora_mode"], mode)
            keys.add(node.IS_CHANGED(compute_device="cuda:0", lora_mode=mode))
        self.assertEqual(len(keys), 4)
        self.assertFalse(hasattr(type(node).__bases__[0], "_last_hash"))
        self.assertEqual(node.IS_CHANGED(), node.IS_CHANGED(lora_mode="auto"))
        with self.assertRaises(ValueError):
            node.override(lora_mode="other")
        self.assert_restored()

    def test_auto_uses_native_budget_without_installing_hooks(self):
        def load(_self):
            self.assertIs(self.patcher.CoreModelPatcher, self.core)
            return (
                SimpleNamespace(
                    model=SimpleNamespace(), offload_device="cpu", is_dynamic=lambda: True
                ),
            )

        node = self.node("override_class_with_distorch_safetensor_v2", load)
        (model,) = node.override(compute_device="cuda:0", expert_mode_allocations=" AUTO ")
        self.assertFalse(hasattr(model, "_distorch_v2_meta"))
        with self.assertRaisesRegex(ValueError, "CPU donor"):
            node.override(
                compute_device="cuda:0", expert_mode_allocations="auto", donor_device="cuda:1"
            )
        self.registration.assert_not_called()
        self.assert_restored()

    def test_native_disable_dynamic_does_not_replace_core_alias(self):
        calls = []

        def load(_self, *, disable_dynamic=False):
            self.assertIs(self.patcher.CoreModelPatcher, self.core)
            calls.append(disable_dynamic)
            return (SimpleNamespace(model=SimpleNamespace()),)

        node = self.node("override_class_with_distorch_safetensor_v2", load)
        node.override(compute_device="cuda:0", virtual_vram_gb=0)
        node.override(compute_device="cuda:0", expert_mode_allocations="auto")
        node.override(compute_device="cuda:0", virtual_vram_gb=1)
        self.assertEqual(calls, [False, False, True])
        self.registration.assert_called_once()
        self.assert_restored()

    def test_async_setup_failure_and_empty_allocation_restore_core_alias(self):
        async def exercise():
            expected = self.core

            async def load(_self, **_kwargs):
                self.assertIs(self.patcher.CoreModelPatcher, expected)
                await asyncio.sleep(0)
                self.assertIs(self.patcher.CoreModelPatcher, expected)
                return (SimpleNamespace(model=SimpleNamespace()),)

            node = self.node("override_class_with_distorch_safetensor_v2", load)
            result = await node.override(compute_device="cuda:1", virtual_vram_gb=0.0)
            self.registration.assert_not_called()
            self.assertFalse(hasattr(result[0], "_distorch_v2_meta"))
            self.assert_restored()
            self.registration.side_effect = ValueError("setup failure")
            with self.assertRaisesRegex(ValueError, "setup failure"):
                await node.override(compute_device="cuda:1", virtual_vram_gb=1.0)
            self.assert_restored()

        asyncio.run(exercise())

    def test_concurrent_loaders_keep_independent_device_and_cuda_contexts(self):
        async def exercise():
            events = [asyncio.Event(), asyncio.Event()]

            async def load(_self, selected, **_kwargs):
                expected = f"cuda:{selected}"
                self.assertEqual(self.state["device"], expected)
                self.assertEqual(self.cuda, selected)
                events[selected].set()
                await events[1 - selected].wait()
                for _ in range(3):
                    await asyncio.sleep(0)
                    self.assertEqual(self.state["device"], expected)
                    self.assertEqual(self.cuda, selected)
                return (expected,)

            node = self.node("override_class", load)
            result = await asyncio.gather(
                *(node.override(device=f"cuda:{index}", selected=index) for index in range(2))
            )
            self.assertEqual(result, [("cuda:0",), ("cuda:1",)])
            self.assert_restored()

        with (
            patch.object(torch.cuda, "is_initialized", return_value=True),
            patch.object(torch.cuda, "current_device", side_effect=lambda: self.cuda),
            patch.object(
                torch.cuda, "set_device", side_effect=lambda device: setattr(self, "cuda", device)
            ),
        ):
            asyncio.run(exercise())

    def test_unified_standard_loader_offload_modes_and_lora_capability_flag(self):
        calls: list[bool] = []

        class ProviderWithDynamicSwitch:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"unet_name": (["m.safetensors"],)}}

            FUNCTION = "load"

            def load(self, unet_name, *, disable_dynamic=False):
                _ = unet_name
                calls.append(disable_dynamic)
                return (SimpleNamespace(model=SimpleNamespace()),)

        routing_mod: Any = ModuleType("mgpu_regression.runtime.routing")
        routing_mod.route_output = lambda value, *_a, **_kw: value
        with patch.dict(sys.modules, {"mgpu_regression.runtime.routing": routing_mod}):
            unet_cls = self.wrappers.override_class(
                ProviderWithDynamicSwitch, supports_lora=True, category="multigpu/core"
            )
            vae_cls = self.wrappers.override_class(
                ProviderWithDynamicSwitch, supports_lora=False, category="multigpu/core"
            )
            self.assertEqual(unet_cls.CATEGORY, "multigpu/core")
            self.assertFalse(getattr(unet_cls, "DEPRECATED", False))
            self.assertIn("offload_mode", unet_cls.INPUT_TYPES()["optional"])
            self.assertIn("lora_mode", unet_cls.INPUT_TYPES()["optional"])
            self.assertNotIn("lora_mode", vae_cls.INPUT_TYPES()["optional"])

            node = unet_cls()
            # 1. Explicit offload_mode='auto' ignores stale hidden virtual_vram_gb values.
            (auto_out,) = node.override(
                "m.safetensors",
                device="cuda:0",
                offload_mode="auto",
                virtual_vram_gb=4.0,
            )
            self.assertFalse(hasattr(auto_out, "_distorch_v2_meta"))
            self.registration.assert_not_called()

            # 2. offload_mode='virtual_vram' activates DisTorch2 and passes disable_dynamic=True.
            (vvram_out,) = node.override(
                "m.safetensors",
                device="cuda:0",
                offload_mode="virtual_vram",
                virtual_vram_gb=3.5,
                donor_device="cuda:1",
                lora_mode="runtime",
            )
            self.assertIn("cuda:0;3.5;cuda:1", vvram_out._distorch_v2_meta["full_allocation"])
            self.assertEqual(vvram_out._distorch_v2_meta["lora_mode"], "runtime")
            self.registration.assert_called_once_with(vvram_out)

            # 3. offload_mode='expert' uses expert_mode_allocations even when virtual_vram_gb > 0.
            self.registration.reset_mock()
            (expert_out,) = node.override(
                "m.safetensors",
                device="cuda:0",
                offload_mode="expert",
                virtual_vram_gb=3.5,
                expert_mode_allocations="cuda:0,6gb;cpu,*",
            )
            self.assertEqual(
                expert_out._distorch_v2_meta["full_allocation"], "cuda:0,6gb;cpu,*#cuda:0"
            )
            self.registration.assert_called_once_with(expert_out)

            # 4. Direct Python caller omitting offload_mode honors virtual_vram_gb > 0.
            self.registration.reset_mock()
            (direct_out,) = node.override(
                "m.safetensors",
                device="cuda:0",
                virtual_vram_gb=2.0,
                donor_device="cpu",
            )
            self.assertIn("cuda:0;2.0;cpu", direct_out._distorch_v2_meta["full_allocation"])
            self.registration.assert_called_once_with(direct_out)
            self.assertEqual(calls, [False, True, True, True])

            # 5. Encoder unified loader marks patcher.is_clip = True when sharding is active.
            clip_cls = self.wrappers.override_class_clip_no_device(
                ProviderWithDynamicSwitch, supports_lora=True
            )
            clip_patcher = SimpleNamespace(model=SimpleNamespace())
            clip_cls_inst = self.wrappers.override_class_clip_no_device(
                type(
                    "ClipProv",
                    (),
                    {
                        "FUNCTION": "load",
                        "load": lambda _s: (SimpleNamespace(patcher=clip_patcher),),
                    },
                )
            )()
            clip_cls_inst.override(
                device="cuda:1", offload_mode="virtual_vram", virtual_vram_gb=1.0
            )
            self.assertTrue(getattr(clip_patcher, "is_clip", False))
            self.assertIn("offload_mode", clip_cls.INPUT_TYPES()["optional"])

            # 6. Invalid offload_mode fails cleanly before mutating state.
            with self.assertRaisesRegex(ValueError, "Unknown offload_mode"):
                node.override("m.safetensors", device="cuda:0", offload_mode="bogus")

            # 7. Connected MULTIGPU_PLAN overrides local widgets by plan_role and updates IS_CHANGED.
            self.registration.reset_mock()
            plan = {
                "version": 1,
                "eject_models": True,
                "lora_mode": "native",
                "roles": {
                    "unet": {
                        "device": "cuda:1",
                        "offload_mode": "virtual_vram",
                        "virtual_vram_gb": 5.0,
                        "donor_device": "cpu",
                        "expert_mode_allocations": "",
                    },
                    "aux": {
                        "device": "cpu",
                        "offload_mode": "auto",
                        "virtual_vram_gb": 0.0,
                        "donor_device": "cpu",
                        "expert_mode_allocations": "",
                    },
                },
            }
            self.assertIn("plan", unet_cls.INPUT_TYPES()["optional"])
            (planned_out,) = node.override(
                "m.safetensors",
                device="cuda:0",
                offload_mode="auto",
                plan=plan,
            )
            self.assertIn("cuda:1;5.0;cpu", planned_out._distorch_v2_meta["full_allocation"])
            self.assertTrue(planned_out._distorch_v2_meta["eject_models"])
            self.assertEqual(planned_out._distorch_v2_meta["lora_mode"], "native")
            self.assertNotEqual(
                unet_cls.IS_CHANGED(device="cuda:0"),
                unet_cls.IS_CHANGED(device="cuda:0", plan=plan),
            )

            seen_aux: list[str] = []
            aux_cls = self.wrappers.override_class(
                type(
                    "AuxProv",
                    (),
                    {
                        "INPUT_TYPES": classmethod(lambda _c: {"required": {}}),
                        "FUNCTION": "load",
                        "load": lambda _s: seen_aux.append(self.state["device"]) or (object(),),
                    },
                ),
                sharding=False,
                plan_role="aux",
            )
            self.assertEqual(aux_cls.PLAN_ROLE, "aux")
            self.assertIn("plan", aux_cls.INPUT_TYPES()["optional"])
            aux_cls().override(device="cuda:0", plan=plan)
            self.assertEqual(seen_aux, ["cpu"])
        self.assert_restored()
