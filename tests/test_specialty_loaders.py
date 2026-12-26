"""V3 ComfyNode provider adaptation, specialty loaders and direct-model routing."""

import asyncio
import inspect
import sys
import unittest
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
from test_regressions import SOURCE, load_module


class _FakeV3Base:
    """Mimics ComfyUI V3 _ComfyNodeBaseInternal @final properties and EXECUTE_NORMALIZED."""

    FUNCTION = "EXECUTE_NORMALIZED"
    RETURN_TYPES = ["SPECIALTY_MODEL"]
    RETURN_NAMES = ["specialty"]
    OUTPUT_IS_LIST = [False]
    OUTPUT_TOOLTIPS = ["Loaded specialty model"]
    DESCRIPTION = "V3 specialty loader"
    EXPERIMENTAL = True
    DEPRECATED = False
    DEV_ONLY = False
    INPUT_IS_LIST = False
    NOT_IDEMPOTENT = False

    @classmethod
    def GET_SCHEMA(cls):
        return SimpleNamespace(
            display_name="Load Specialty Model",
            search_aliases=["specialty", "v3"],
        )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": (list(cls.OPTIONS),)}}

    OPTIONS: tuple[str, ...] = ("alpha.safetensors",)


class SpecialtyLoaderTests(unittest.TestCase):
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
            target = str(device)
            previous = self.cuda
            if target.startswith("cuda:"):
                self.cuda = int(target.split(":")[1])
            try:
                yield
            finally:
                self.cuda = previous

        @contextmanager
        def runtime_guard(device, **_kwargs):
            previous = self.state["device"]
            self.state["device"] = str(device)
            try:
                with cuda_guard(device):
                    yield torch.device(device)
            finally:
                self.state["device"] = previous

        self.package.cuda_device_guard = cuda_guard
        self.package.multigpu_runtime_device_guard = runtime_guard
        self.package._aimdo_device_ready = lambda device: str(device) == "cuda:0"

        devices: Any = ModuleType("mgpu_regression.runtime.devices")
        devices.get_device_list = lambda: ["cpu", "cuda:0", "cuda:1"]
        devices.is_accelerator_available = lambda: True
        devices.soft_empty_cache_multigpu = lambda *_a, **_kw: None

        distorch: Any = ModuleType("mgpu_regression.distorch.safetensors")
        self.registration = Mock()
        distorch.register_patched_safetensor_modelpatcher = self.registration
        distorch.analyze_safetensor_loading = Mock()
        distorch.calculate_safetensor_vvram_allocation = Mock()

        distributed_memory: Any = ModuleType("mgpu_regression.distorch.donor_memory")
        self.scope_calls: list[Any] = []

        @contextmanager
        def allocation_scope(patcher):
            self.scope_calls.append(patcher)
            yield

        distributed_memory.allocation_scope = allocation_scope

        deep_guard: Any = ModuleType("mgpu_regression.runtime.dynamic_traversal")
        deep_guard.bind_deep_graph = Mock()

        patcher_ext: Any = ModuleType("comfy.patcher_extension")
        patcher_ext.WrappersMP = SimpleNamespace(OUTER_SAMPLE="outer_sample")
        patcher_ext.CallbacksMP = SimpleNamespace(ON_LOAD="on_load", ON_CLONE="on_clone")

        comfy: Any = ModuleType("comfy")
        comfy.model_patcher = SimpleNamespace(CoreModelPatcher=object(), ModelPatcher=object())
        comfy.model_management = SimpleNamespace(
            current_loaded_models=[],
            get_torch_device=lambda: torch.device("cuda:0"),
        )
        comfy.patcher_extension = patcher_ext

        self.modules = patch.dict(
            sys.modules,
            {
                "mgpu_regression": self.package,
                "mgpu_regression.runtime.devices": devices,
                "mgpu_regression.distorch.safetensors": distorch,
                "mgpu_regression.distorch.donor_memory": distributed_memory,
                "mgpu_regression.runtime.dynamic_traversal": deep_guard,
                "comfy": comfy,
                "comfy.model_patcher": comfy.model_patcher,
                "comfy.model_management": comfy.model_management,
                "comfy.patcher_extension": patcher_ext,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.compatibility: Any = load_module("distorch.compatibility")
        self.guard_module: Any = load_module("runtime.routing")
        self.wrappers: Any = load_module("loaders.factories")

    def test_v3_sync_and_async_providers_expose_v1_schemas_and_unpack_node_output(self):
        calls: list[tuple[str, bool]] = []

        class SyncV3(_FakeV3Base):
            @classmethod
            def execute(cls, model_name: str, disable_dynamic: bool = False):
                _ = cls
                calls.append((model_name, disable_dynamic))
                return SimpleNamespace(args=(SimpleNamespace(model=SimpleNamespace()),))

            @classmethod
            def EXECUTE_NORMALIZED(cls, *args, **kwargs):
                return cls.execute(*args, **kwargs)

        std_cls = self.wrappers.override_class(SyncV3)
        dt2_cls = self.wrappers.override_class_with_distorch_safetensor_v2(SyncV3)
        self.assertFalse(issubclass(std_cls, _FakeV3Base))
        self.assertFalse(issubclass(dt2_cls, _FakeV3Base))
        self.assertEqual(std_cls.RETURN_TYPES, ("SPECIALTY_MODEL",))
        self.assertEqual(std_cls.RETURN_NAMES, ("specialty",))
        self.assertEqual(std_cls.OUTPUT_TOOLTIPS, ("Loaded specialty model",))
        self.assertEqual(std_cls.DESCRIPTION, "V3 specialty loader")
        self.assertTrue(std_cls.EXPERIMENTAL)
        self.assertEqual(std_cls.SEARCH_ALIASES, ["specialty", "v3"])
        self.assertEqual(dt2_cls.TITLE, "Load Specialty Model (DisTorch2)")

        # Dynamic folder_paths refresh must reflect updated provider OPTIONS without re-wrapping.
        SyncV3.OPTIONS = ("alpha.safetensors", "beta.safetensors")
        self.assertEqual(
            std_cls.INPUT_TYPES()["required"]["model_name"][0],
            ["alpha.safetensors", "beta.safetensors"],
        )
        self.assertIn("device", std_cls.INPUT_TYPES()["optional"])
        self.assertIn("compute_device", dt2_cls.INPUT_TYPES()["optional"])

        (std_out,) = std_cls().override(model_name="alpha.safetensors", device="cuda:1")
        self.assertIsNotNone(std_out.model)
        (dt2_out,) = dt2_cls().override(
            model_name="beta.safetensors", compute_device="cuda:0", virtual_vram_gb=2.0
        )
        self.assertEqual(calls, [("alpha.safetensors", False), ("beta.safetensors", True)])
        self.assertIn("cuda:0;2.0;cpu", dt2_out._distorch_v2_meta["full_allocation"])

        class AsyncV3(_FakeV3Base):
            FUNCTION = "EXECUTE_NORMALIZED_ASYNC"

            @classmethod
            async def execute(cls, model_name: str):
                _ = cls
                self.assertEqual(self.state["device"], "cuda:1")
                await asyncio.sleep(0)
                self.assertEqual(self.state["device"], "cuda:1")
                return SimpleNamespace(args=((model_name, "loaded"),))

            @classmethod
            async def EXECUTE_NORMALIZED_ASYNC(cls, *args, **kwargs):
                return await cls.execute(*args, **kwargs)

        async_node = self.wrappers.override_class(AsyncV3)()
        self.assertTrue(inspect.iscoroutinefunction(async_node.override))
        result = asyncio.run(async_node.override(model_name="alpha.safetensors", device="cuda:1"))
        self.assertEqual(result, (("alpha.safetensors", "loaded"),))
        self.assertEqual(self.state["device"], "cuda:0")

    def test_required_device_input_is_replaced_in_place_without_optional_duplicate(self):
        received: list[dict[str, Any]] = []

        class LTXAVLike(_FakeV3Base):
            RETURN_TYPES = ["CLIP"]
            RETURN_NAMES = ["CLIP"]

            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "text_encoder": (["gemma.safetensors"],),
                        "ckpt_name": (["ltx.safetensors"],),
                        "device": (["default", "cpu"],),
                    }
                }

            @classmethod
            def execute(cls, text_encoder, ckpt_name, device="default"):
                _ = cls
                received.append(
                    {
                        "text_encoder": text_encoder,
                        "ckpt_name": ckpt_name,
                        "device": device,
                        "selected": self.state["text_encoder_device"],
                    }
                )
                return SimpleNamespace(args=(SimpleNamespace(model=SimpleNamespace()),))

            @classmethod
            def EXECUTE_NORMALIZED(cls, *args, **kwargs):
                return cls.execute(*args, **kwargs)

        for factory in (
            self.wrappers.override_class_clip,
            self.wrappers.override_class_with_distorch_safetensor_v2_clip,
        ):
            wrapped = factory(LTXAVLike)
            schema = wrapped.INPUT_TYPES()
            self.assertEqual(
                list(schema["required"].keys()), ["text_encoder", "ckpt_name", "device"]
            )
            self.assertEqual(schema["required"]["device"][0], ["cpu", "cuda:0", "cuda:1"])
            self.assertNotIn("device", schema.get("optional", {}))
            wrapped().override(
                text_encoder="gemma.safetensors",
                ckpt_name="ltx.safetensors",
                device="cuda:1",
            )
        self.assertEqual(len(received), 2)
        for call_info in received:
            self.assertEqual(call_info["device"], "default")
            self.assertEqual(call_info["selected"], "cuda:1")

    def test_pristine_specialty_patchers_convert_to_static_and_retarget_cleanly(self):
        class ReadOnlyDescriptor:
            def __init__(self, model, patcher):
                self._model = model
                self.patcher = patcher
                self.load_device = patcher.load_device
                self.dtype = torch.bfloat16

            @property
            def model(self):
                return self._model

            def infer(self, x):
                return x

        class InterpNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Linear(2, 2).to(torch.float16)

            def extract_features(self, x):
                return self.conv(x)

        raw_model = SimpleNamespace()

        def make_dynamic_patcher(inner: object = raw_model):
            static_clone = SimpleNamespace(
                model=inner,
                load_device=torch.device("cuda:0"),
                offload_device=torch.device("cpu"),
                is_dynamic=lambda: False,
                add_callback_with_key=Mock(),
                get_wrappers=Mock(return_value=()),
                add_wrapper_with_key=Mock(),
            )
            registered_devices: list[torch.device] = []
            patcher = SimpleNamespace(
                model=inner,
                load_device=torch.device("cuda:0"),
                offload_device=torch.device("cpu"),
                cached_patcher_init=None,
                patches={},
                loaded_size=Mock(return_value=0),
                is_dynamic=lambda: True,
                get_clone_model_override=Mock(return_value=(inner, ({}, {}, {}, set()))),
                clone=Mock(return_value=static_clone),
                get_non_dynamic_delegate=Mock(side_effect=AssertionError("unexpected reload")),
                deepclone_multigpu=Mock(side_effect=AssertionError("unexpected deepclone")),
                register_load_device=lambda dev: registered_devices.append(dev),
                add_callback_with_key=Mock(),
                get_wrappers=Mock(return_value=()),
                add_wrapper_with_key=Mock(),
                registered_devices=registered_devices,
            )
            return patcher, static_clone

        # Read-only .model wrapper retargeted to CPU updates .patcher, .load_device and .dtype.
        dyn_patcher, static_clone = make_dynamic_patcher()
        descriptor = ReadOnlyDescriptor(raw_model, dyn_patcher)
        routed = self.guard_module.route_output(descriptor, "cpu")
        self.assertIs(routed.patcher, static_clone)
        self.assertEqual(routed.load_device, torch.device("cpu"))
        self.assertEqual(routed.patcher.load_device, torch.device("cpu"))
        self.assertEqual(routed.dtype, torch.float32)

        # Secondary GPU without AIMDO converts pristine dynamic patcher and retargets without deepclone_multigpu.
        dyn_gpu, static_gpu = make_dynamic_patcher()
        routed_gpu = self.guard_module.route_output(dyn_gpu, "cuda:1")
        self.assertIs(routed_gpu, static_gpu)
        self.assertEqual(routed_gpu.load_device, torch.device("cuda:1"))

        # Secondary GPU with AIMDO ready registers load_device in place on pristine dynamic patcher.
        with patch.object(self.package, "_aimdo_device_ready", return_value=True):
            dyn_aimdo, _ = make_dynamic_patcher()
            routed_aimdo = self.guard_module.route_output(dyn_aimdo, "cuda:1")
            self.assertIs(routed_aimdo, dyn_aimdo)
            self.assertEqual(routed_aimdo.load_device, torch.device("cuda:1"))
            self.assertEqual(dyn_aimdo.registered_devices, [torch.device("cuda:1")])

        # Frame interpolation fp16 pure-torch.nn model promotes to fp32 when retargeted to CPU.
        interp_net = InterpNet()
        interp_patcher = SimpleNamespace(
            model=interp_net,
            load_device=torch.device("cuda:0"),
            offload_device=torch.device("cpu"),
            is_dynamic=lambda: False,
            model_dtype=lambda: next(interp_net.parameters()).dtype,
            add_callback_with_key=Mock(),
        )
        self.guard_module.route_output(interp_patcher, "cpu")
        self.assertEqual(interp_net.conv.weight.dtype, torch.float32)

        # Dynamic VAE with raw fp16 lazy weights and automatic bf16 CUDA vae_dtype
        # updates vae_dtype to fp32 and casts first_stage_model when retargeted to CPU,
        # while preserving explicit force_fp32 overrides on secondary GPUs.
        mm = sys.modules["comfy.model_management"]
        with patch.object(
            mm,
            "vae_dtype",
            side_effect=lambda dev, _allowed=(): (
                torch.float32 if torch.device(dev).type == "cpu" else torch.bfloat16
            ),
            create=True,
        ):
            vae_net = torch.nn.Conv2d(4, 3, 1).to(torch.float16)
            dyn_vae_patcher, static_vae_clone = make_dynamic_patcher(vae_net)
            auto_vae = SimpleNamespace(
                first_stage_model=vae_net,
                patcher=dyn_vae_patcher,
                device=torch.device("cuda:0"),
                vae_dtype=torch.bfloat16,
                working_dtypes=[torch.bfloat16, torch.float32],
            )
            self.guard_module.route_output(auto_vae, "cpu")
            self.assertIs(auto_vae.patcher, static_vae_clone)
            self.assertEqual(auto_vae.device, torch.device("cpu"))
            self.assertEqual(auto_vae.vae_dtype, torch.float32)
            self.assertEqual(vae_net.weight.dtype, torch.float32)

            explicit_fp32_net = torch.nn.Conv2d(4, 3, 1).to(torch.float16)
            dyn_fp32_patcher, _ = make_dynamic_patcher(explicit_fp32_net)
            explicit_vae = SimpleNamespace(
                first_stage_model=explicit_fp32_net,
                patcher=dyn_fp32_patcher,
                device=torch.device("cuda:0"),
                vae_dtype=torch.float32,
                working_dtypes=[torch.bfloat16, torch.float32],
            )
            self.guard_module.route_output(explicit_vae, "cuda:1")
            self.assertEqual(explicit_vae.device, torch.device("cuda:1"))
            self.assertEqual(explicit_vae.vae_dtype, torch.float32)
            self.assertEqual(explicit_fp32_net.weight.dtype, torch.float32)

    def test_extended_codec_guard_wraps_specialty_methods_and_clones(self):
        observed: list[tuple[str, str]] = []

        class AudioAndMoGe:
            def __init__(self):
                self.patcher = SimpleNamespace(load_device="cuda:1")

            def encode_audio(self, waveform, sample_rate):
                observed.append(("encode_audio", self.current()))
                return waveform, sample_rate

            def resample_latent(self, latent):
                observed.append(("resample_latent", self.current()))
                return latent

            def infer(self, image):
                observed.append(("infer", self.current()))
                return {"depth": image}

            def current(self):
                return self.patcher_state()

            def patcher_state(self):
                return self_test.state["device"]

            def clone(self):
                cloned = AudioAndMoGe()
                cloned.patcher = SimpleNamespace(load_device="cpu")
                return cloned

        self_test = self
        codec = AudioAndMoGe()
        self.guard_module._guard_codec(
            codec,
            self.package.multigpu_runtime_device_guard,
            sys.modules["mgpu_regression.distorch.donor_memory"].allocation_scope,
        )
        codec.encode_audio("wav", 16000)
        codec.resample_latent("lat")
        codec.infer("img")
        cloned = codec.clone()
        cloned.infer("img2")
        self.assertEqual(
            observed,
            [
                ("encode_audio", "cuda:1"),
                ("resample_latent", "cuda:1"),
                ("infer", "cuda:1"),
                ("infer", "cpu"),
            ],
        )
        self.assertEqual(len(self.scope_calls), 4)
        self.assertEqual(self.state["device"], "cuda:0")

    def test_direct_model_routing_preserves_mutable_state_and_cpu_metadata(self):
        # Use a lightweight Tensor subclass with a virtual device tag so two-device
        # translation is tested deterministically even on CPU-only CI runners.
        class _TaggedTensor(torch.Tensor):
            _vdev: torch.device = torch.device("cpu")

            @staticmethod
            def make(shape, vdev: str, dtype: torch.dtype = torch.float32):
                base = torch.zeros(shape, dtype=dtype)
                inst = base.as_subclass(_TaggedTensor)
                inst._vdev = torch.device(vdev)
                return inst

            @property
            def device(self):  # type: ignore[override]
                return self._vdev

            def to(self, *args, **kwargs):  # type: ignore[override]
                target = args[0] if args else kwargs.get("device", self._vdev)
                moved = torch.Tensor.clone(self).as_subclass(_TaggedTensor)
                moved._vdev = torch.device(target)
                return moved

        mm = sys.modules["comfy.model_management"]
        caller = torch.device("cuda:0")
        worker = torch.device("cuda:1")

        class FakeRaft(torch.nn.Module):
            def forward(self, x1, x2, state):
                assert x1.device == worker
                assert x2.device == worker
                state["steps"] = state.get("steps", 0) + 1
                state["prev"] = _TaggedTensor.make((1,), "cuda:1")
                return (_TaggedTensor.make((2, 4, 4), "cuda:1"),)

        raft = FakeRaft()
        callbacks: dict[tuple[str, str], Any] = {}
        raft_patcher = SimpleNamespace(
            model=raft,
            load_device=worker,
            offload_device=torch.device("cpu"),
            is_dynamic=lambda: False,
            get_callbacks=lambda kind, key: (
                [callbacks[(kind, key)]] if (kind, key) in callbacks else []
            ),
            add_callback_with_key=lambda kind, key, fn: callbacks.__setitem__((kind, key), fn),
            get_wrappers=lambda *_a: (),
            add_wrapper_with_key=lambda *_a: None,
        )
        with patch.object(mm, "get_torch_device", return_value=caller):
            self.guard_module.route_output(raft_patcher, "cuda:1", direct_model=True)
            recurrent_state: dict[str, Any] = {}
            x_caller = _TaggedTensor.make((1, 3, 4, 4), "cuda:0")
            (flow1,) = raft(x_caller, x_caller, recurrent_state)
            (flow2,) = raft(x_caller, x_caller, recurrent_state)
            self.assertEqual(flow1.device, caller)
            self.assertEqual(flow2.device, caller)
            self.assertEqual(recurrent_state["steps"], 2)
            self.assertEqual(recurrent_state["prev"].device, worker)

        # Test SAM3DBody-like run_inference(img_per_crop_cpu, batch_caller_dict) + ON_LOAD clone switch.
        seen_devices: list[tuple[str, str, str]] = []

        class FakeSAM3D(torch.nn.Module):
            def run_inference(self, crops, batch, *, inference_type="body"):
                _ = inference_type
                seen_devices.append(
                    (str(crops[0].device), str(batch["img"].device), self_test.state["device"])
                )
                return {
                    "mhr": {
                        "keypoints": _TaggedTensor.make((1, 3), str(batch["img"].device)),
                    }
                }

        self_test = self
        sam = FakeSAM3D()
        sam_callbacks: dict[tuple[str, str], Any] = {}
        sam_patcher = SimpleNamespace(
            model=sam,
            load_device=worker,
            offload_device=torch.device("cpu"),
            is_dynamic=lambda: False,
            get_callbacks=lambda kind, key: (
                [sam_callbacks[(kind, key)]] if (kind, key) in sam_callbacks else []
            ),
            add_callback_with_key=lambda kind, key, fn: sam_callbacks.__setitem__((kind, key), fn),
            get_wrappers=lambda *_a: (),
            add_wrapper_with_key=lambda *_a: None,
        )
        with patch.object(mm, "get_torch_device", return_value=caller):
            self.guard_module.route_output(sam_patcher, "cuda:1", direct_model=True)
            cpu_crops = [_TaggedTensor.make((8, 8, 3), "cpu", dtype=torch.uint8)]
            caller_batch = {"img": _TaggedTensor.make((1, 3, 8, 8), "cuda:0")}
            pose = sam.run_inference(cpu_crops, caller_batch, inference_type="body")
            self.assertEqual(pose["mhr"]["keypoints"].device, caller)
            # Simulate loading a cloned patcher on cuda:0: ON_LOAD switches active patcher.
            cloned_patcher = SimpleNamespace(load_device=caller)
            sam_callbacks[("on_load", "multigpu.direct_model")](cloned_patcher)
            pose_caller = sam.run_inference(cpu_crops, caller_batch, inference_type="body")
            self.assertEqual(pose_caller["mhr"]["keypoints"].device, caller)
        self.assertEqual(
            seen_devices,
            [("cpu", "cuda:1", "cuda:1"), ("cpu", "cuda:0", "cuda:0")],
        )

        # Test DA3-like BaseModel.diffusion_model.forward routing.
        class FakeDA3Net(torch.nn.Module):
            def forward(self, x):
                return {"depth": _TaggedTensor.make((x.shape[0], 4, 4), str(x.device))}

        da3_base = SimpleNamespace(diffusion_model=FakeDA3Net())
        da3_patcher = SimpleNamespace(
            model=da3_base,
            load_device=worker,
            offload_device=torch.device("cpu"),
            is_dynamic=lambda: False,
            get_callbacks=lambda *_args: [],
            add_callback_with_key=Mock(),
            get_wrappers=lambda *_a: (),
            add_wrapper_with_key=lambda *_a: None,
        )
        with patch.object(mm, "get_torch_device", return_value=caller):
            self.guard_module.route_output(da3_patcher, "cuda:1", direct_model=True)
            out = da3_base.diffusion_model(_TaggedTensor.make((1, 3, 4, 4), "cuda:0"))
            self.assertEqual(out["depth"].device, caller)

    def test_optional_p4_registration_covers_all_twenty_two_nodes(self):
        base_loaders = [
            "UNETLoader",
            "VAELoader",
            "CLIPLoader",
            "DualCLIPLoader",
            "TripleCLIPLoader",
            "QuadrupleCLIPLoader",
            "CLIPVisionLoader",
            "CheckpointLoaderSimple",
            "ControlNetLoader",
            "DiffusersLoader",
            "DiffControlNetLoader",
            "ImageOnlyCheckpointLoader",
            "unCLIPCheckpointLoader",
        ]
        p4_paired = [
            "LTXAVTextEncoderLoader",
            "LTXVAudioVAELoader",
            "AudioEncoderLoader",
            "ModelPatchLoader",
            "LatentUpscaleModelLoader",
            "OpticalFlowLoader",
            "LoadDA3Model",
            "LoadMoGeModel",
            "LoadBackgroundRemovalModel",
            "SAM3DBody_Loader",
        ]
        p4_standard_only = [
            "UpscaleModelLoader",
            "FrameInterpolationModelLoader",
        ]
        global_mappings = {}
        for name in [*base_loaders, *p4_paired, *p4_standard_only]:
            global_mappings[name] = type(
                name,
                (_FakeV3Base,),
                {
                    "execute": classmethod(lambda cls, **kw: SimpleNamespace(args=(kw,))),
                    "EXECUTE_NORMALIZED": classmethod(
                        lambda cls, *a, **kw: getattr(cls, "execute")(*a, **kw)
                    ),
                },
            )
        folder = ModuleType("folder_paths")
        setattr(folder, "get_folder_paths", lambda _kind: [])
        setattr(folder, "get_filename_list", lambda _kind: [])
        nodes_mod: Any = ModuleType("nodes")
        nodes_mod.NODE_CLASS_MAPPINGS = global_mappings
        memory_mgmt = ModuleType("comfy.memory_management")
        setattr(memory_mgmt, "aimdo_enabled", False)
        comfy_sd = ModuleType("comfy.sd")
        comfy_pkg: Any = sys.modules["comfy"]
        comfy_mm: Any = sys.modules["comfy.model_management"]
        comfy_mp: Any = sys.modules["comfy.model_patcher"]
        comfy_mp.QuantizedTensor = type("QuantizedTensor", (), {})
        comfy_mp.get_key_weight = Mock()
        comfy_mp.low_vram_patch_estimate_vram = Mock()
        comfy_float = ModuleType("comfy.float")
        comfy_utils = ModuleType("comfy.utils")
        comfy_pkg.memory_management = memory_mgmt
        comfy_pkg.sd = comfy_sd
        comfy_pkg.float = comfy_float
        comfy_pkg.utils = comfy_utils
        comfy_mm.text_encoder_device = lambda: torch.device("cpu")
        comfy_mm.unet_offload_device = lambda: torch.device("cpu")
        comfy_mm.soft_empty_cache = lambda *_a, **_kw: None
        saved_mgpu = {
            k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("mgpu_regression")
        }
        try:
            with patch.dict(
                sys.modules,
                {
                    "nodes": nodes_mod,
                    "folder_paths": folder,
                    "server": ModuleType("server"),
                    "psutil": sys.modules.get(
                        "psutil",
                        SimpleNamespace(virtual_memory=lambda: SimpleNamespace(used=0, total=0)),
                    ),
                    "comfy.memory_management": memory_mgmt,
                    "comfy.sd": comfy_sd,
                    "comfy.float": comfy_float,
                    "comfy.utils": comfy_utils,
                },
            ):
                with patch.object(nullcontext, "__enter__", return_value=None):
                    entry = load_module("__init__")
        finally:
            for k in [k for k in list(sys.modules) if k.startswith("mgpu_regression")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved_mgpu)

        registered = entry.NODE_CLASS_MAPPINGS
        display_names = entry.NODE_DISPLAY_NAME_MAPPINGS
        self.assertIn("UNETLoaderPipelineMultiGPU", registered)
        self.assertIn("MultiGPUDevicePlan", registered)
        self.assertIn("DistributeModelDisTorch2", registered)
        self.assertEqual(set(display_names), set(registered))
        for name in p4_paired:
            self.assertIn(name + "MultiGPU", registered)
            self.assertIn(name + "DisTorch2MultiGPU", registered)
        for name in p4_standard_only:
            self.assertIn(name + "MultiGPU", registered)
            self.assertNotIn(name + "DisTorch2MultiGPU", registered)

    def test_distribute_model_distorch2_routes_and_shards_model_clip_and_vae(self):
        folder: Any = ModuleType("folder_paths")
        folder.get_filename_list = lambda _kind: []
        nodes_mod: Any = ModuleType("nodes")
        nodes_mod.NODE_CLASS_MAPPINGS = {}
        comfy_sd = ModuleType("comfy.sd")
        comfy_pkg: Any = sys.modules["comfy"]
        comfy_pkg.sd = comfy_sd
        with patch.dict(
            sys.modules,
            {"folder_paths": folder, "nodes": nodes_mod, "comfy.sd": comfy_sd},
        ):
            core_nodes = load_module("loaders.core_nodes")

        dist_cls = core_nodes.DistributeModelDisTorch2
        plan_cls = core_nodes.MultiGPUDevicePlan
        self.assertEqual(dist_cls.CATEGORY, "multigpu/utilities")
        self.assertEqual(plan_cls.CATEGORY, "multigpu/utilities")
        self.assertEqual(dist_cls.RETURN_TYPES, ("MODEL", "CLIP", "VAE"))
        self.assertEqual(plan_cls.RETURN_TYPES, ("MULTIGPU_PLAN",))

        # On a dual-GPU device list ['cpu', 'cuda:0', 'cuda:1'], MultiGPUDevicePlan defaults
        # UNet to cuda:0 and CLIP/VAE/Aux to cuda:1.
        plan_schema = plan_cls.INPUT_TYPES()["required"]
        self.assertEqual(plan_schema["unet_device"][1]["default"], "cuda:0")
        self.assertEqual(plan_schema["clip_device"][1]["default"], "cuda:1")
        self.assertEqual(plan_schema["vae_device"][1]["default"], "cuda:1")
        self.assertEqual(plan_schema["aux_device"][1]["default"], "cuda:1")

        (built_plan,) = plan_cls().build_plan(
            unet_device="cuda:0",
            unet_offload_mode="virtual_vram",
            unet_virtual_vram_gb=3.0,
            unet_donor_device="cpu",
            clip_device="cuda:1",
            vae_device="cpu",
            aux_device="cuda:1",
            eject_models=True,
            lora_mode="native",
        )
        self.assertEqual(built_plan["roles"]["unet"]["device"], "cuda:0")
        self.assertEqual(built_plan["roles"]["clip"]["device"], "cuda:1")
        self.assertEqual(built_plan["roles"]["vae"]["device"], "cpu")
        with self.assertRaisesRegex(ValueError, "Unknown offload_mode"):
            plan_cls().build_plan(unet_offload_mode="invalid")

        def make_patcher():
            inner = SimpleNamespace()
            return SimpleNamespace(
                model=inner,
                load_device=torch.device("cuda:0"),
                offload_device=torch.device("cpu"),
                cached_patcher_init=None,
                patches={"lora.weight": [1]},
                loaded_size=Mock(return_value=1024),
                detach=Mock(),
                is_dynamic=lambda: False,
                add_callback_with_key=Mock(),
                get_wrappers=Mock(return_value=()),
                add_wrapper_with_key=Mock(),
            )

        model_p = make_patcher()
        clip_p = make_patcher()
        vae_p = make_patcher()
        clip_obj = SimpleNamespace(patcher=clip_p)
        vae_obj = SimpleNamespace(
            patcher=vae_p,
            first_stage_model=torch.nn.Conv2d(4, 3, 1),
            device=torch.device("cuda:0"),
            vae_dtype=torch.float32,
            working_dtypes=[torch.float32],
        )

        node = dist_cls()
        self.registration.reset_mock()
        out_m, out_c, out_v = node.distribute(
            device="cuda:1",
            offload_mode="virtual_vram",
            virtual_vram_gb=2.5,
            donor_device="cpu",
            model=model_p,
            clip=clip_obj,
            vae=vae_obj,
            eject_models=True,
            lora_mode="runtime",
        )
        assert out_m is not None and out_c is not None and out_v is not None
        self.assertEqual(out_m.load_device, torch.device("cuda:1"))
        self.assertEqual(out_c.patcher.load_device, torch.device("cuda:1"))
        self.assertEqual(out_v.patcher.load_device, torch.device("cuda:1"))
        self.assertIn("cuda:1;2.5;cpu", out_m._distorch_v2_meta["full_allocation"])
        self.assertTrue(out_m._distorch_v2_meta["eject_models"])
        self.assertTrue(out_c.patcher.is_clip)
        self.assertFalse(out_c.patcher._distorch_v2_meta["eject_models"])
        self.assertEqual(out_v.patcher._distorch_v2_meta["lora_mode"], "merged")
        self.assertEqual(self.registration.call_count, 3)

        # Unconnected optional inputs stay None and offload_mode='auto' skips DisTorch2 hooks.
        self.registration.reset_mock()
        auto_m = make_patcher()
        only_m, none_c, none_v = node.distribute(
            device="cuda:1",
            offload_mode="auto",
            virtual_vram_gb=4.0,
            model=auto_m,
        )
        assert only_m is not None
        self.assertIsNone(none_c)
        self.assertIsNone(none_v)
        self.assertEqual(only_m.load_device, torch.device("cuda:1"))
        self.assertFalse(hasattr(only_m, "_distorch_v2_meta"))
        self.registration.assert_not_called()
        self.assertNotEqual(
            dist_cls.IS_CHANGED(device="cuda:0", offload_mode="auto"),
            dist_cls.IS_CHANGED(device="cuda:0", offload_mode="virtual_vram"),
        )

        # Independent per-component devices + MULTIGPU_PLAN override on DistributeModelDisTorch2.
        self.registration.reset_mock()
        ind_m, ind_c, ind_v = node.distribute(
            device="cuda:0",
            clip_device="cuda:1",
            vae_device="cpu",
            model=make_patcher(),
            clip=SimpleNamespace(patcher=make_patcher()),
            vae=SimpleNamespace(
                patcher=make_patcher(),
                first_stage_model=torch.nn.Conv2d(4, 3, 1),
                device=torch.device("cuda:0"),
                vae_dtype=torch.float32,
                working_dtypes=[torch.float32],
            ),
        )
        assert ind_m is not None and ind_c is not None and ind_v is not None
        self.assertEqual(ind_m.load_device, torch.device("cuda:0"))
        self.assertEqual(ind_c.patcher.load_device, torch.device("cuda:1"))
        self.assertEqual(ind_v.patcher.load_device, torch.device("cpu"))

        plan_m, plan_c, plan_v = node.distribute(
            device="cpu",
            model=make_patcher(),
            clip=SimpleNamespace(patcher=make_patcher()),
            vae=SimpleNamespace(
                patcher=make_patcher(),
                first_stage_model=torch.nn.Conv2d(4, 3, 1),
                device=torch.device("cuda:0"),
                vae_dtype=torch.float32,
                working_dtypes=[torch.float32],
            ),
            plan=built_plan,
        )
        assert plan_m is not None and plan_c is not None and plan_v is not None
        self.assertEqual(plan_m.load_device, torch.device("cuda:0"))
        self.assertIn("cuda:0;3.0;cpu", plan_m._distorch_v2_meta["full_allocation"])
        self.assertEqual(plan_c.patcher.load_device, torch.device("cuda:1"))
        self.assertEqual(plan_v.patcher.load_device, torch.device("cpu"))

    def test_pipeline_loader_unifies_unet_multi_clip_gguf_vae_and_memoizes_components(self):
        load_counts = {"unet": 0, "unet_gguf": 0, "clip1": 0, "clip2": 0, "clip3": 0, "vae": 0}

        def make_fake_patcher():
            p: Any = SimpleNamespace(
                model=SimpleNamespace(),
                load_device=torch.device("cuda:0"),
                offload_device=torch.device("cpu"),
                is_dynamic=lambda: False,
                add_callback_with_key=Mock(),
                get_wrappers=Mock(return_value=()),
                add_wrapper_with_key=Mock(),
            )
            p.clone = lambda: p
            return p

        class FakeUNETLoader:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "unet_name": (["krea2.safetensors"],),
                        "weight_dtype": (["default", "fp8_e4m3fn"],),
                    }
                }

            FUNCTION = "load_unet"

            def load_unet(self, unet_name, weight_dtype):
                _ = unet_name, weight_dtype
                load_counts["unet"] += 1
                return (make_fake_patcher(),)

        class FakeUnetGGUF:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"unet_name": (["flux-q8.gguf"],)}}

            FUNCTION = "load_unet"

            def load_unet(self, unet_name):
                _ = unet_name
                load_counts["unet_gguf"] += 1
                return (make_fake_patcher(),)

        class FakeCLIP1:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "clip_name": (["qwen3-vl.safetensors"],),
                        "type": (["krea2", "flux"],),
                    }
                }

            FUNCTION = "load_clip"

            def load_clip(self, clip_name, type, device="default"):
                _ = clip_name, type, device
                load_counts["clip1"] += 1
                return (SimpleNamespace(patcher=make_fake_patcher()),)

        class FakeCLIP2:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "clip_name1": (["clip_l.safetensors"],),
                        "clip_name2": (["t5xxl.safetensors"],),
                        "type": (["flux"],),
                    }
                }

            FUNCTION = "load_clip"

            def load_clip(self, clip_name1, clip_name2, type, device="default"):
                _ = clip_name1, clip_name2, type, device
                load_counts["clip2"] += 1
                return (SimpleNamespace(patcher=make_fake_patcher()),)

        class FakeCLIP3GGUF:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "clip_name1": (["a.gguf"],),
                        "clip_name2": (["b.safetensors"],),
                        "clip_name3": (["c.safetensors"],),
                    }
                }

            FUNCTION = "load_clip"

            def load_clip(self, clip_name1, clip_name2, clip_name3):
                _ = clip_name1, clip_name2, clip_name3
                load_counts["clip3"] += 1
                return (SimpleNamespace(patcher=make_fake_patcher()),)

        class FakeVAELoader:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"vae_name": (["wan.safetensors", "alt.safetensors"],)}}

            FUNCTION = "load_vae"

            def load_vae(self, vae_name):
                _ = vae_name
                load_counts["vae"] += 1
                return (
                    SimpleNamespace(
                        patcher=make_fake_patcher(),
                        first_stage_model=torch.nn.Conv2d(4, 3, 1),
                        device=torch.device("cuda:0"),
                        vae_dtype=torch.float32,
                        working_dtypes=[torch.float32],
                    ),
                )

        files = {
            "diffusion_models": ["krea2.safetensors"],
            "unet_gguf": ["flux-q8.gguf"],
            "text_encoders": ["qwen3-vl.safetensors", "clip_l.safetensors", "t5xxl.safetensors"],
            "clip_gguf": ["a.gguf"],
            "vae": ["wan.safetensors", "alt.safetensors"],
        }
        folder: Any = ModuleType("folder_paths")
        folder.get_filename_list = lambda kind: list(files.get(kind, ()))
        nodes_mod: Any = ModuleType("nodes")
        nodes_mod.NODE_CLASS_MAPPINGS = {
            "UNETLoader": FakeUNETLoader,
            "UnetLoaderGGUF": FakeUnetGGUF,
            "CLIPLoader": FakeCLIP1,
            "DualCLIPLoader": FakeCLIP2,
            "TripleCLIPLoaderGGUF": FakeCLIP3GGUF,
            "VAELoader": FakeVAELoader,
        }
        with patch.dict(sys.modules, {"folder_paths": folder, "nodes": nodes_mod}):
            pipeline_mod = load_module("loaders.pipeline")
            pipe_cls = pipeline_mod.UNETLoaderPipelineMultiGPU
            schema = pipe_cls.INPUT_TYPES()
            self.assertEqual(list(schema["required"])[0], "unet_name")
            self.assertIn("flux-q8.gguf", schema["required"]["unet_name"][0])
            self.assertIn("a.gguf", schema["required"]["clip_name"][0])
            self.assertIn("plan", schema["optional"])

            node = pipe_cls()
            m1, c1, v1, p1 = node.load_pipeline(
                unet_name="krea2.safetensors",
                weight_dtype="default",
                unet_device="cuda:0",
                encoder_count="1",
                clip_name="qwen3-vl.safetensors",
                type="krea2",
                clip_device="cuda:1",
                vae_name="wan.safetensors",
                vae_device="cuda:1",
                aux_device="cuda:1",
            )
            self.assertEqual(m1.load_device, torch.device("cuda:0"))
            self.assertEqual(c1.patcher.load_device, torch.device("cuda:1"))
            self.assertEqual(v1.patcher.load_device, torch.device("cuda:1"))
            self.assertEqual(p1["roles"]["aux"]["device"], "cuda:1")
            self.assertEqual(load_counts["unet"], 1)
            self.assertEqual(load_counts["clip1"], 1)
            self.assertEqual(load_counts["vae"], 1)

            # Changing only vae_name reuses cached UNet & CLIP without reloading them!
            node.load_pipeline(
                unet_name="krea2.safetensors",
                weight_dtype="default",
                unet_device="cuda:0",
                encoder_count="1",
                clip_name="qwen3-vl.safetensors",
                type="krea2",
                clip_device="cuda:1",
                vae_name="alt.safetensors",
                vae_device="cuda:1",
                aux_device="cuda:1",
            )
            self.assertEqual(load_counts["unet"], 1)
            self.assertEqual(load_counts["clip1"], 1)
            self.assertEqual(load_counts["vae"], 2)

            # GGUF UNet + Triple GGUF CLIP + skipped VAE ('none').
            _, _, v_none, _ = node.load_pipeline(
                unet_name="flux-q8.gguf",
                unet_device="cuda:0",
                encoder_count="3",
                clip_name="a.gguf",
                clip_name2="clip_l.safetensors",
                clip_name3="t5xxl.safetensors",
                clip_device="cuda:1",
                vae_name="none",
            )
            self.assertEqual(load_counts["unet_gguf"], 1)
            self.assertEqual(load_counts["clip3"], 1)
            self.assertIsNone(v_none)

            with self.assertRaisesRegex(ValueError, "non-'none' clip_name"):
                node.load_pipeline(
                    unet_name="krea2.safetensors",
                    encoder_count="2",
                    clip_name="qwen3-vl.safetensors",
                    clip_name2="none",
                )
