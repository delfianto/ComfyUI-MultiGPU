"""Optional provider tests for Kandinsky-ImageSR-2.0, llama.cpp, GGUF, PuLID/ONNX, Impact, VAE-Utils, KJNodes, and AusBoss."""

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
from test_regressions import SOURCE, load_module


def _make_mock_patcher(load_dev="cuda:0", offload_dev="cpu", *, dynamic=True):
    class FakeInner(torch.nn.Module):
        def forward(self, x):
            return x

    base = SimpleNamespace(diffusion_model=FakeInner())
    static_clone: Any = SimpleNamespace(
        model=base,
        load_device=torch.device(load_dev),
        offload_device=torch.device(offload_dev),
        is_dynamic=lambda: False,
        get_callbacks=lambda *_a: (),
        add_callback_with_key=Mock(),
        get_wrappers=lambda *_a: (),
        add_wrapper_with_key=Mock(),
    )
    patcher: Any = SimpleNamespace(
        model=base,
        load_device=torch.device(load_dev),
        offload_device=torch.device(offload_dev),
        cached_patcher_init=None,
        patches={},
        loaded_size=lambda: 0,
        is_dynamic=lambda: dynamic,
        get_clone_model_override=lambda: (base, ({}, {}, {}, set())),
        clone=lambda **_kw: static_clone,
        get_callbacks=lambda *_a: (),
        add_callback_with_key=Mock(),
        get_wrappers=lambda *_a: (),
        add_wrapper_with_key=Mock(),
    )
    return patcher


class ProviderIntegrationTests(unittest.TestCase):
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
        self.cuda_history: list[int] = []
        self.cuda = 0

        @contextmanager
        def cuda_guard(device, **_kwargs):
            target = str(device)
            previous = self.cuda
            if target.startswith("cuda:"):
                self.cuda = int(target.split(":")[1])
                self.cuda_history.append(self.cuda)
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

        distorch: Any = ModuleType("mgpu_regression.distorch.safetensors")
        self.registration = Mock()
        distorch.register_patched_safetensor_modelpatcher = self.registration

        donor_mem: Any = ModuleType("mgpu_regression.distorch.donor_memory")
        self.allocation_scopes: list[Any] = []

        @contextmanager
        def allocation_scope(patcher):
            self.allocation_scopes.append(patcher)
            yield

        donor_mem.allocation_scope = allocation_scope

        deep_guard: Any = ModuleType("mgpu_regression.runtime.dynamic_traversal")
        deep_guard.bind_deep_graph = Mock()

        self.node_registry: dict[str, Any] = {}
        nodes_mod: Any = ModuleType("nodes")
        nodes_mod.NODE_CLASS_MAPPINGS = self.node_registry

        folder_paths_mod: Any = ModuleType("folder_paths")
        folder_paths_mod.get_filename_list = lambda _kind: ["sample.safetensors"]

        patcher_ext: Any = ModuleType("comfy.patcher_extension")
        patcher_ext.WrappersMP = SimpleNamespace(OUTER_SAMPLE="outer_sample")
        patcher_ext.CallbacksMP = SimpleNamespace(ON_LOAD="on_load", ON_CLONE="on_clone")

        comfy: Any = ModuleType("comfy")
        comfy.__path__ = []
        comfy.sd = ModuleType("comfy.sd")
        comfy.model_patcher = SimpleNamespace(CoreModelPatcher=object(), ModelPatcher=object())
        comfy.model_management = SimpleNamespace(
            current_loaded_models=[],
            get_torch_device=lambda: torch.device("cuda:0"),
        )
        comfy.patcher_extension = patcher_ext

        self.modules = patch.dict(
            sys.modules,
            {
                "nodes": nodes_mod,
                "folder_paths": folder_paths_mod,
                "mgpu_regression": self.package,
                "mgpu_regression.runtime.devices": devices,
                "mgpu_regression.distorch.safetensors": distorch,
                "mgpu_regression.distorch.donor_memory": donor_mem,
                "mgpu_regression.runtime.dynamic_traversal": deep_guard,
                "comfy": comfy,
                "comfy.sd": comfy.sd,
                "comfy.model_patcher": comfy.model_patcher,
                "comfy.model_management": comfy.model_management,
                "comfy.patcher_extension": patcher_ext,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_kandinsky_sr2_lazy_registration_v3_unpacking_and_distorch2_split(self):
        ksr = load_module("providers.kandinsky_sr2")
        nodes_map = ksr.load_kandinsky_sr2_nodes()
        self.assertEqual(
            set(nodes_map),
            {"KandinskyImageSR2LoaderMultiGPU", "KandinskyImageSR2LoaderDisTorch2MultiGPU"},
        )

        provider_calls: list[dict[str, Any]] = []

        class FakeKandinskyV3Loader:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "model_name": (["kandinsky-imagesr-2.0-int8-convrot.safetensors"],),
                        "compute_dtype": (["auto", "bfloat16", "float16"], {"default": "auto"}),
                        "fast_gelu_fusion": ("BOOLEAN", {"default": False}),
                        "exact_mode": ("BOOLEAN", {"default": False}),
                    }
                }

            @classmethod
            def EXECUTE_NORMALIZED(cls, **kwargs):
                _ = cls
                provider_calls.append(kwargs)
                return SimpleNamespace(args=(_make_mock_patcher(),))

        self.node_registry["KandinskyImageSR2Loader"] = FakeKandinskyV3Loader

        std_cls = nodes_map["KandinskyImageSR2LoaderMultiGPU"]
        dt2_cls = nodes_map["KandinskyImageSR2LoaderDisTorch2MultiGPU"]
        self.assertIn("device", std_cls.INPUT_TYPES()["optional"])
        self.assertIn("compute_device", dt2_cls.INPUT_TYPES()["optional"])
        self.assertEqual(
            list(std_cls.INPUT_TYPES()["required"]),
            ["model_name", "compute_dtype", "fast_gelu_fusion", "exact_mode"],
        )

        (cpu_patcher,) = std_cls().override(
            model_name="kandinsky-imagesr-2.0-int8-convrot.safetensors",
            compute_dtype="auto",
            fast_gelu_fusion=False,
            exact_mode=False,
            device="cpu",
        )
        self.assertEqual(cpu_patcher.load_device, torch.device("cpu"))
        self.assertTrue(getattr(cpu_patcher.model.diffusion_model, "_mgpu_direct_routed", False))

        (split_patcher,) = dt2_cls().override(
            model_name="kandinsky-imagesr-2.0-int8-convrot.safetensors",
            compute_dtype="bfloat16",
            fast_gelu_fusion=True,
            exact_mode=False,
            compute_device="cuda:0",
            virtual_vram_gb=1.5,
            donor_device="cpu",
        )
        self.assertIn("cuda:0;1.5;cpu", split_patcher._distorch_v2_meta["full_allocation"])
        self.registration.assert_called_once_with(split_patcher)
        self.assertEqual(len(provider_calls), 2)

    def test_llama_cpp_placement_caching_cpu_offload_and_lazy_reload(self):
        fake_mod: Any = ModuleType("fake_llama_cpp_vllm_nodes")
        llama_inits: list[dict[str, Any]] = []
        handler_inits: list[dict[str, Any]] = []

        class FakeQwen3VLChatHandler:
            def __init__(
                self,
                clip_model_path: str | None = None,
                verbose: bool = False,
                use_gpu: bool = True,
                **kwargs,
            ):
                handler_inits.append(
                    {
                        "clip_model_path": clip_model_path,
                        "verbose": verbose,
                        "use_gpu": use_gpu,
                        **kwargs,
                    }
                )

        class FakeLlama:
            def __init__(
                self,
                model_path: str,
                *,
                chat_handler: Any = None,
                n_gpu_layers: int = -1,
                split_mode: int = 1,
                main_gpu: int = 0,
                tensor_split: list[float] | None = None,
                cpu_moe: bool = False,
                n_cpu_moe: int = 0,
                n_ctx: int = 8192,
                load_mtp: bool = False,
                verbose: bool = False,
            ):
                _ = verbose
                llama_inits.append(
                    {
                        "model_path": model_path,
                        "chat_handler": chat_handler,
                        "n_gpu_layers": n_gpu_layers,
                        "split_mode": split_mode,
                        "main_gpu": main_gpu,
                        "tensor_split": tensor_split,
                        "cpu_moe": cpu_moe,
                        "n_cpu_moe": n_cpu_moe,
                        "n_ctx": n_ctx,
                        "load_mtp": load_mtp,
                        "active_cuda": self_test.cuda,
                    }
                )

        self_test = self
        fake_mod.Qwen3VLChatHandler = FakeQwen3VLChatHandler
        fake_mod.Llama = FakeLlama

        class FakeStorage:
            llm: Any = None
            chat_handler: Any = None
            current_config: dict[str, Any] | None = None

            @classmethod
            def clean(cls, all: bool = False):
                _ = all
                cls.llm = None
                cls.chat_handler = None
                cls.current_config = None

            @classmethod
            def load_model(cls, config: dict[str, Any]):
                cls.clean(all=True)
                cls.current_config = config.copy()
                handler = None
                if config["mmproj"] != "None":
                    handler = fake_mod.Qwen3VLChatHandler(
                        clip_model_path=config["mmproj"], verbose=False
                    )
                cls.chat_handler = handler
                cls.llm = fake_mod.Llama(
                    model_path=config["model"],
                    chat_handler=handler,
                    n_gpu_layers=-1 if config["vram_limit"] == -1 else 16,
                    n_ctx=config["n_ctx"],
                    load_mtp=config["load_mtp"],
                    verbose=False,
                )

        class FakeNativeLoader:
            __module__ = fake_mod.__name__

            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "model": (["qwen3-vl-8b-q4.gguf"],),
                        "mmproj": (["None", "mmproj-qwen3.gguf"], {"default": "None"}),
                        "chat_handler": (["None", "Qwen3-VL"], {"default": "Qwen3-VL"}),
                        "n_ctx": ("INT", {"default": 8192}),
                        "vram_limit": ("INT", {"default": -1}),
                        "image_min_tokens": ("INT", {"default": 0}),
                        "image_max_tokens": ("INT", {"default": 0}),
                        "load_mtp": ("BOOLEAN", {"default": False}),
                    }
                }

            RETURN_TYPES = ("LLAMACPPMODEL",)
            RETURN_NAMES = ("llama_model",)
            FUNCTION = "loadmodel"

            def loadmodel(
                self,
                model,
                mmproj,
                chat_handler,
                n_ctx,
                vram_limit,
                image_min_tokens,
                image_max_tokens,
                load_mtp,
            ):
                cfg = {
                    "model": model,
                    "mmproj": mmproj,
                    "chat_handler": chat_handler,
                    "n_ctx": n_ctx,
                    "vram_limit": vram_limit,
                    "image_min_tokens": image_min_tokens,
                    "image_max_tokens": image_max_tokens,
                    "load_mtp": load_mtp,
                }
                if not FakeStorage.llm or FakeStorage.current_config != cfg:
                    FakeStorage.load_model(cfg)
                return (cfg,)

        fake_mod.LLAMA_CPP_STORAGE = FakeStorage
        fake_mod.llama_cpp_model_loader = FakeNativeLoader
        self.node_registry["llama_cpp_model_loader"] = FakeNativeLoader

        with patch.dict(sys.modules, {fake_mod.__name__: fake_mod}):
            llama_mgpu = load_module("providers.llama_cpp")
            wrapper_cls = llama_mgpu.load_llama_cpp_nodes()["llama_cpp_model_loaderMultiGPU"]
            schema = wrapper_cls.INPUT_TYPES()
            self.assertEqual(
                set(schema["optional"]),
                {"device", "split_mode", "tensor_split", "n_cpu_moe", "plan"},
            )

            base_kwargs = {
                "model": "qwen3-vl-8b-q4.gguf",
                "mmproj": "mmproj-qwen3.gguf",
                "chat_handler": "Qwen3-VL",
                "n_ctx": 8192,
                "vram_limit": -1,
                "image_min_tokens": 0,
                "image_max_tokens": 0,
                "load_mtp": False,
            }
            node = wrapper_cls()

            (cfg_gpu1,) = node.loadmodel(**base_kwargs, device="cuda:1")
            self.assertEqual(len(llama_inits), 1)
            self.assertEqual(llama_inits[-1]["main_gpu"], 1)
            self.assertEqual(llama_inits[-1]["split_mode"], 0)
            self.assertIsNone(llama_inits[-1]["tensor_split"])
            self.assertEqual(llama_inits[-1]["active_cuda"], 1)
            self.assertTrue(handler_inits[-1]["use_gpu"])

            node.loadmodel(**base_kwargs, device="cuda:1")
            self.assertEqual(len(llama_inits), 1)

            FakeStorage.clean(all=True)
            FakeStorage.load_model(cfg_gpu1)
            self.assertEqual(len(llama_inits), 2)
            self.assertEqual(llama_inits[-1]["main_gpu"], 1)
            self.assertEqual(llama_inits[-1]["split_mode"], 0)
            self.assertEqual(llama_inits[-1]["active_cuda"], 1)

            node.loadmodel(
                **base_kwargs,
                device="cuda:1",
                split_mode="auto",
                tensor_split="1, 3",
                n_cpu_moe=8,
            )
            self.assertEqual(len(llama_inits), 3)
            self.assertEqual(llama_inits[-1]["main_gpu"], 1)
            self.assertEqual(llama_inits[-1]["split_mode"], 1)
            self.assertEqual(llama_inits[-1]["tensor_split"], [1.0, 3.0])
            self.assertTrue(llama_inits[-1]["cpu_moe"])
            self.assertEqual(llama_inits[-1]["n_cpu_moe"], 8)

            node.loadmodel(**base_kwargs, device="cpu")
            self.assertEqual(len(llama_inits), 4)
            self.assertEqual(llama_inits[-1]["n_gpu_layers"], 0)
            self.assertEqual(llama_inits[-1]["split_mode"], 0)
            self.assertFalse(handler_inits[-1]["use_gpu"])
            self.assertIs(fake_mod.Llama, FakeLlama)
            self.assertIs(fake_mod.Qwen3VLChatHandler, FakeQwen3VLChatHandler)

            FakeStorage.clean(all=True)
            FakeNativeLoader().loadmodel(**base_kwargs)
            self.assertEqual(len(llama_inits), 5)
            self.assertEqual(llama_inits[-1]["main_gpu"], 0)
            self.assertEqual(llama_inits[-1]["split_mode"], 1)
            self.assertEqual(llama_inits[-1]["n_gpu_layers"], -1)

            with self.assertRaisesRegex(ValueError, "tensor_split"):
                node.loadmodel(**base_kwargs, device="cuda:0", tensor_split="0, 0")

    def test_gguf_dynamic_schema_delegation_and_pulid_onnx_device_id(self):
        clip_calls: list[tuple[Any, Any]] = []

        class FakeCLIPLoaderGGUF:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "clip_name": (["umt5-xxl-q8.gguf"],),
                        "type": (["wan", "qwen_image", "moss_image"],),
                        "upstream_future_flag": ("BOOLEAN", {"default": True}),
                    }
                }

            def load_clip(self, clip_name, type="wan", upstream_future_flag=True):
                clip_calls.append(
                    (
                        (clip_name, type, upstream_future_flag),
                        self_test.state["text_encoder_device"],
                    )
                )
                return (SimpleNamespace(patcher=_make_mock_patcher(dynamic=False)),)

        self_test = self
        self.node_registry["CLIPLoaderGGUF"] = FakeCLIPLoaderGGUF
        gguf = load_module("providers.gguf")
        gguf_nodes = gguf.load_gguf_nodes()
        self.assertEqual(len(gguf_nodes), 18)

        clip_mgpu = gguf_nodes["CLIPLoaderGGUFMultiGPU"]
        self.assertIn("upstream_future_flag", clip_mgpu.INPUT_TYPES()["required"])
        clip_mgpu().override(
            clip_name="umt5-xxl-q8.gguf",
            type="moss_image",
            upstream_future_flag=False,
            device="cuda:1",
        )
        self.assertEqual(clip_calls, [(("umt5-xxl-q8.gguf", "moss_image", False), "cuda:1")])

        # PuLID InsightFace ONNX device_id + FaceAnalysis.prepare(ctx_id=...) routing
        ort_calls: list[Any] = []
        prepare_calls: list[Any] = []

        fake_ort: Any = ModuleType("onnxruntime")
        fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def fake_session(model_path, *args, **kwargs):
            _ = args
            ort_calls.append((model_path, kwargs.get("providers")))
            return SimpleNamespace(path=model_path)

        fake_ort.InferenceSession = fake_session

        fake_insight_app: Any = ModuleType("insightface.app")

        class FakeFaceAnalysis:
            def __init__(self, name="antelopev2", providers=None):
                self.session = fake_ort.InferenceSession(name, providers=providers)

            def prepare(self, ctx_id=0, det_size=(640, 640)):
                prepare_calls.append((ctx_id, det_size))

        fake_insight_app.FaceAnalysis = FakeFaceAnalysis

        class FakePulidInsightFaceLoader:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"provider": (["CPU", "CUDA", "ROCM", "CoreML"],)}}

            def load_insightface(self, provider):
                app = FakeFaceAnalysis(providers=[f"{provider}ExecutionProvider"])
                app.prepare(ctx_id=0)
                return (app,)

        self.node_registry["PulidInsightFaceLoader"] = FakePulidInsightFaceLoader
        with patch.dict(
            sys.modules, {"onnxruntime": fake_ort, "insightface.app": fake_insight_app}
        ):
            opt = load_module("providers.optional_packs")
            pulid_cls = opt.load_pulid_nodes()["PulidInsightFaceLoaderMultiGPU"]
            pulid_cls().load_insightface(provider="CUDA", device="cuda:1")
            self.assertEqual(
                ort_calls[-1],
                (
                    "antelopev2",
                    [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"],
                ),
            )
            self.assertEqual(prepare_calls[-1][0], 1)

            pulid_cls().load_insightface(provider="CUDA", device="cpu")
            self.assertEqual(ort_calls[-1], ("antelopev2", ["CPUExecutionProvider"]))
            self.assertEqual(prepare_calls[-1][0], -1)
            self.assertIs(fake_ort.InferenceSession, fake_session)

    def test_impact_pack_and_subpack_route_yolo_sam_families_and_onnx(self):
        # 1. Impact Subpack UltralyticsDetectorProviderMultiGPU
        yolo_calls: list[tuple[Any, int]] = []

        class FakeYolo:
            names = {0: "face"}

            def __call__(self, image, conf=0.3, device=""):
                _ = image, conf
                yolo_calls.append((device, self_test.cuda))
                return ["segs_ok"]

        self_test = self

        class FakeUltraDetector:
            def __init__(self, bbox_model):
                self.bbox_model = bbox_model

            def detect(self, image, threshold=0.3):
                return self.bbox_model(image, conf=threshold, device="")

        class FakeNoSegm:
            pass

        class FakeUltralyticsProvider:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"model_name": (["bbox/face_yolov8m.pt"],)}}

            def doit(self, model_name):
                _ = model_name
                return FakeUltraDetector(FakeYolo()), FakeNoSegm()

        self.node_registry["UltralyticsDetectorProvider"] = FakeUltralyticsProvider

        # 2. Impact Pack SAMLoader (classic SAM, SAM2, SAM3) and ONNXDetectorProvider
        fake_impact_mod: Any = ModuleType("fake_impact_pack")
        fake_core_mod: Any = ModuleType("fake_impact_core")
        fake_core_mod.comfy = SimpleNamespace(
            model_management=SimpleNamespace(get_torch_device=lambda: torch.device("cuda:0"))
        )
        fake_impact_mod.comfy = fake_core_mod.comfy
        fake_impact_mod.core = fake_core_mod

        sam_devices_seen: list[tuple[str, str]] = []

        class FakeSAMWrapper:
            def prepare_device(self):
                sam_devices_seen.append(
                    ("sam1_prepare", str(fake_core_mod.comfy.model_management.get_torch_device()))
                )

            def predict(self, image):
                _ = image
                self.prepare_device()
                return ["mask1"]

        class FakeSAM2Wrapper:
            def prepare_image_device(self):
                sam_devices_seen.append(
                    ("sam2_prepare", str(fake_core_mod.comfy.model_management.get_torch_device()))
                )

            def predict(self, image):
                _ = image
                self.prepare_image_device()
                return ["mask2"]

        class FakeSAM3Wrapper:
            def __init__(self):
                self.model = _make_mock_patcher()

            def prepare_device(self):
                sam_devices_seen.append(("sam3_patcher", str(self.model.load_device)))

            def predict(self, image):
                _ = image
                self.prepare_device()
                sam_devices_seen.append(
                    ("sam3_predict", str(fake_core_mod.comfy.model_management.get_torch_device()))
                )
                return ["mask3"]

        class FakeSAMLoader:
            __module__ = fake_impact_mod.__name__

            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "model_name": (
                            ["sam_vit_b.pth", "sam2.1_hiera_tiny.pt", "sam3.safetensors"],
                        ),
                        "device_mode": (["AUTO", "Prefer GPU", "CPU"],),
                    }
                }

            def load_model(self, model_name, device_mode="AUTO"):
                sam_devices_seen.append(
                    (
                        f"load:{model_name}:{device_mode}",
                        str(fake_impact_mod.comfy.model_management.get_torch_device()),
                    )
                )
                if model_name.startswith("sam3"):
                    return (FakeSAM3Wrapper(),)
                if model_name.startswith("sam2"):
                    return (FakeSAM2Wrapper(),)
                classic = SimpleNamespace(sam_wrapper=FakeSAMWrapper())
                return (classic,)

        ort_providers_seen: list[Any] = []
        fake_ort: Any = ModuleType("onnxruntime")
        fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def fake_ort_session(_path, **kwargs):
            ort_providers_seen.append(kwargs.get("providers"))
            return SimpleNamespace()

        fake_ort.InferenceSession = fake_ort_session

        class FakeONNXDetector:
            def __init__(self, path):
                self.path = path

            def detect(self, _image):
                fake_ort.InferenceSession(self.path, providers=["CPUExecutionProvider"])
                return ("segs",)

        class FakeONNXProvider:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"model_name": (["face.onnx"],)}}

            def load_onnx(self, model_name):
                return (FakeONNXDetector(model_name),)

        self.node_registry["SAMLoader"] = FakeSAMLoader
        self.node_registry["ONNXDetectorProvider"] = FakeONNXProvider

        with patch.dict(
            sys.modules,
            {
                fake_impact_mod.__name__: fake_impact_mod,
                fake_core_mod.__name__: fake_core_mod,
                "onnxruntime": fake_ort,
            },
        ):
            impact = load_module("providers.impact")
            sub_nodes = impact.load_impact_subpack_nodes()
            pack_nodes = impact.load_impact_pack_nodes()

            bbox_det, segm_det = sub_nodes["UltralyticsDetectorProviderMultiGPU"]().doit(
                model_name="bbox/face_yolov8m.pt", device="cuda:1"
            )
            self.assertIsInstance(segm_det, FakeNoSegm)
            self.assertEqual(bbox_det.detect("img"), ["segs_ok"])
            self.assertEqual(yolo_calls[-1], ("cuda:1", 1))

            sam_loader = pack_nodes["SAMLoaderMultiGPU"]()
            (sam1,) = sam_loader.load_model("sam_vit_b.pth", "AUTO", device="cuda:1")
            sam1.sam_wrapper.predict("img")
            self.assertIn(("sam1_prepare", "cuda:1"), sam_devices_seen)

            (sam2,) = sam_loader.load_model("sam2.1_hiera_tiny.pt", "AUTO", device="cuda:1")
            sam2.predict("img")
            self.assertIn(("sam2_prepare", "cuda:1"), sam_devices_seen)

            (sam3,) = sam_loader.load_model("sam3.safetensors", "AUTO", device="cpu")
            sam3.predict("img")
            self.assertEqual(sam3.model.load_device, torch.device("cpu"))
            self.assertIn(("sam3_predict", "cpu"), sam_devices_seen)
            # Core module references must be restored after scoped calls.
            self.assertEqual(str(fake_core_mod.comfy.model_management.get_torch_device()), "cuda:0")

            (onnx_det,) = pack_nodes["ONNXDetectorProviderMultiGPU"]().load_onnx(
                model_name="face.onnx", device="cuda:1"
            )
            onnx_det.detect("img")
            self.assertEqual(
                ort_providers_seen[-1],
                [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"],
            )

    def test_vae_utils_offload_policy_sync_and_kjnodes_loaders(self):
        # 1. ComfyUI-VAE-Utils
        class FakeVAEUtilsLoader:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "vae_name": (["wan_2.1_vae.safetensors"],),
                        "disable_offload": ("BOOLEAN", {"default": True}),
                        "precision": (["auto", "fp32"], {"default": "auto"}),
                    }
                }

            def load_vae(self, vae_name, disable_offload, precision="auto"):
                _ = vae_name, precision
                patcher = _make_mock_patcher(
                    load_dev="cuda:0",
                    offload_dev="cuda:0" if disable_offload else "cpu",
                    dynamic=False,
                )
                vae = SimpleNamespace(
                    patcher=patcher,
                    first_stage_model=patcher.model,
                    device=torch.device("cuda:0"),
                    disable_offload=disable_offload,
                )
                return (vae,)

        self.node_registry["VAEUtils_CustomVAELoader"] = FakeVAEUtilsLoader
        vae_utils = load_module("providers.vae_utils")
        vu_nodes = vae_utils.load_vae_utils_nodes()

        (pinned_vae,) = vu_nodes["VAEUtils_CustomVAELoaderMultiGPU"]().override(
            vae_name="wan_2.1_vae.safetensors",
            disable_offload=True,
            precision="fp32",
            device="cuda:1",
        )
        self.assertEqual(pinned_vae.patcher.load_device, torch.device("cuda:1"))
        self.assertEqual(pinned_vae.patcher.offload_device, torch.device("cuda:1"))

        (split_vae,) = vu_nodes["VAEUtils_CustomVAELoaderDisTorch2MultiGPU"]().override(
            vae_name="wan_2.1_vae.safetensors",
            disable_offload=False,
            precision="fp32",
            compute_device="cuda:0",
            virtual_vram_gb=1.0,
            donor_device="cpu",
        )
        self.assertIn("cuda:0;1.0;cpu", split_vae.patcher._distorch_v2_meta["full_allocation"])

        # 2. ComfyUI-KJNodes (DiffusionModelLoaderKJ, V3 GGUFLoaderKJ, VAELoaderKJ, CheckpointLoaderKJ)
        vae_kj_devices: list[Any] = []

        class FakeDiffusionModelLoaderKJ:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"model_name": (["wan2.2.safetensors"],)}}

            def patch_and_load(self, model_name):
                _ = model_name
                return (_make_mock_patcher(),)

        class FakeGGUFLoaderKJ:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"model_name": (["ltx23.gguf"],)}}

            @classmethod
            def EXECUTE_NORMALIZED(cls, **kwargs):
                _ = cls, kwargs
                return SimpleNamespace(args=(_make_mock_patcher(dynamic=False),))

        class FakeVAELoaderKJ:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "vae_name": (["taehv.safetensors"],),
                        "device": (["main_device", "cpu"],),
                        "weight_dtype": (["bf16", "fp16", "fp32"],),
                    }
                }

            def load_vae(self, vae_name, device, weight_dtype):
                _ = vae_name, weight_dtype
                vae_kj_devices.append(device)
                resolved = "cuda:0" if device == "main_device" else str(device)
                patcher = _make_mock_patcher(load_dev=resolved, dynamic=False)
                return (
                    SimpleNamespace(
                        patcher=patcher,
                        first_stage_model=patcher.model,
                        device=torch.device(resolved),
                    ),
                )

        class FakeCheckpointLoaderKJ:
            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {"required": {"ckpt_name": (["model.safetensors"],)}}

            def load(self, ckpt_name):
                _ = ckpt_name
                m = _make_mock_patcher()
                c_p = _make_mock_patcher(dynamic=False)
                v_p = _make_mock_patcher(dynamic=False)
                clip = SimpleNamespace(patcher=c_p, cond_stage_model=c_p.model)
                vae = SimpleNamespace(
                    patcher=v_p, first_stage_model=v_p.model, device=torch.device("cuda:0")
                )
                return (m, clip, vae)

        self.node_registry["DiffusionModelLoaderKJ"] = FakeDiffusionModelLoaderKJ
        self.node_registry["GGUFLoaderKJ"] = FakeGGUFLoaderKJ
        self.node_registry["VAELoaderKJ"] = FakeVAELoaderKJ
        self.node_registry["CheckpointLoaderKJ"] = FakeCheckpointLoaderKJ

        kj = load_module("providers.kjnodes")
        kj_nodes = kj.load_kjnodes_nodes()
        self.assertEqual(len(kj_nodes), 8)

        # VAELoaderKJMultiGPU replaces required["device"] in-place; DisTorch2 drops binary required["device"]
        vae_std_in = kj_nodes["VAELoaderKJMultiGPU"].INPUT_TYPES()
        self.assertEqual(list(vae_std_in["required"]), ["vae_name", "device", "weight_dtype"])
        self.assertNotIn("device", vae_std_in.get("optional", {}))
        vae_dt2_in = kj_nodes["VAELoaderKJDisTorch2MultiGPU"].INPUT_TYPES()
        self.assertEqual(list(vae_dt2_in["required"]), ["vae_name", "weight_dtype"])
        self.assertIn("compute_device", vae_dt2_in["optional"])

        (vae_kj_out,) = kj_nodes["VAELoaderKJMultiGPU"]().override(
            vae_name="taehv.safetensors", device="cuda:1", weight_dtype="bf16"
        )
        self.assertEqual(vae_kj_devices[-1], torch.device("cuda:1"))
        self.assertEqual(vae_kj_out.device, torch.device("cuda:1"))

        (gguf_kj_out,) = kj_nodes["GGUFLoaderKJDisTorch2MultiGPU"]().override(
            model_name="ltx23.gguf",
            compute_device="cuda:0",
            virtual_vram_gb=2.5,
            donor_device="cpu",
        )
        self.assertIn("cuda:0;2.5;cpu", gguf_kj_out._distorch_v2_meta["full_allocation"])

        # CheckpointLoaderKJ routes all 3 components to primary device by default, or independently
        m_out, c_out, v_out = kj_nodes["CheckpointLoaderKJMultiGPU"]().override(
            ckpt_name="model.safetensors",
            device="cuda:1",
            clip_device="cpu",
            vae_device="same as model",
        )
        self.assertEqual(m_out.load_device, torch.device("cuda:1"))
        self.assertEqual(c_out.patcher.load_device, torch.device("cpu"))
        self.assertEqual(v_out.patcher.load_device, torch.device("cuda:1"))

    def test_ausboss_flashvsr_and_lama_inpaint_placement_and_distorch2(self):
        fake_fvsr_helpers: Any = ModuleType("fake_ausboss_flashvsr_helpers")
        fake_fvsr_node: Any = ModuleType("fake_ausboss_flashvsr_node")
        fake_fvsr_helpers._loaded = {}
        fvsr_runs: list[dict[str, Any]] = []

        def fake_load_flashvsr(path: str, dtype: torch.dtype | None = None):
            cached = fake_fvsr_helpers._loaded
            stamp = (path, dtype)
            if cached.get("stamp") == stamp:
                return cached["patcher"], cached["dtype"]
            resolved_dtype = dtype or torch.float16
            patcher = _make_mock_patcher(load_dev="cuda:0", dynamic=True)
            cached.clear()
            cached.update(stamp=stamp, patcher=patcher, dtype=resolved_dtype)
            return patcher, resolved_dtype

        def fake_upscale_frames(model, frames, scale, *, device, dtype, **_kwargs):
            _ = model, scale
            fvsr_runs.append(
                {
                    "device": str(device),
                    "dtype": dtype,
                    "active_cuda": self_test.cuda,
                    "alloc_scopes": len(self_test.allocation_scopes),
                }
            )
            return frames

        def fake_run_flashvsr(path, frames, scale, color_match=True, vae=None):
            _ = color_match, vae
            patcher, dtype = fake_fvsr_helpers.load_flashvsr(path)
            return fake_fvsr_helpers.upscale_frames(
                patcher.model, frames, scale, device=patcher.load_device, dtype=dtype
            )

        self_test = self
        fake_run_flashvsr.__module__ = fake_fvsr_helpers.__name__
        fake_fvsr_helpers.load_flashvsr = fake_load_flashvsr
        fake_fvsr_helpers.upscale_frames = fake_upscale_frames
        fake_fvsr_helpers.run_flashvsr = fake_run_flashvsr
        fake_fvsr_node.run_flashvsr = fake_run_flashvsr

        class FakeAusBossFlashVSR:
            __module__ = fake_fvsr_node.__name__

            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "frames": ("IMAGE",),
                        "model": (["flashvsr_v1.1_fp16.safetensors"],),
                        "scale": ("FLOAT", {"default": 2.0}),
                        "color_match": ("BOOLEAN", {"default": True}),
                    },
                    "optional": {"vae": ("VAE",)},
                }

            FUNCTION = "upscale"

            def upscale(self, frames, model, scale, color_match=True, vae=None):
                return (fake_fvsr_node.run_flashvsr(model, frames, scale, color_match, vae),)

        fake_lama_helpers: Any = ModuleType("fake_ausboss_lama_helpers")
        fake_lama_node: Any = ModuleType("fake_ausboss_lama_node")
        lama_devices: list[str] = []
        fake_lama_helpers.comfy_torch_device = lambda: torch.device("cuda:0")

        def fake_run_lama_inpaint(image, _mask, _model, node_id=None):
            _ = node_id
            lama_devices.append(str(fake_lama_helpers.comfy_torch_device()))
            return image

        fake_run_lama_inpaint.__module__ = fake_lama_helpers.__name__
        fake_lama_helpers.run_lama_inpaint = fake_run_lama_inpaint
        fake_lama_node.run_lama_inpaint = fake_run_lama_inpaint

        class FakeAusBossLaMa:
            __module__ = fake_lama_node.__name__

            @classmethod
            def INPUT_TYPES(cls):
                _ = cls
                return {
                    "required": {
                        "image": ("IMAGE",),
                        "mask": ("MASK",),
                        "model": (["big-lama.pt"],),
                    },
                    "optional": {"preview": ("BOOLEAN", {"default": True})},
                    "hidden": {"unique_id": "UNIQUE_ID"},
                }

            FUNCTION = "inpaint"

            @classmethod
            def VALIDATE_INPUTS(cls, model):
                _ = cls
                return True if model == "big-lama.pt" else "bad model"

            def inpaint(self, image, mask, model, unique_id=None, preview=True):
                _ = preview
                return (fake_lama_node.run_lama_inpaint(image, mask, model, node_id=unique_id),)

        self.node_registry["AUSBOSS_NODES_FlashVSRUpscale"] = FakeAusBossFlashVSR
        self.node_registry["AUSBOSS_NODES_LaMaInpaint"] = FakeAusBossLaMa

        with patch.dict(
            sys.modules,
            {
                fake_fvsr_helpers.__name__: fake_fvsr_helpers,
                fake_fvsr_node.__name__: fake_fvsr_node,
                fake_lama_helpers.__name__: fake_lama_helpers,
                fake_lama_node.__name__: fake_lama_node,
            },
        ):
            aus = load_module("providers.ausboss")
            aus_nodes = aus.load_ausboss_nodes()
            frames = torch.zeros((2, 8, 8, 3))

            # 1. FlashVSR on cuda:1, then cpu (forces float32 & invalidates cache), then DisTorch2 split
            fvsr_std = aus_nodes["AUSBOSS_NODES_FlashVSRUpscaleMultiGPU"]()
            fvsr_std.upscale(frames, "flashvsr_v1.1_fp16.safetensors", 2.0, True, device="cuda:1")
            self.assertEqual(fvsr_runs[-1]["device"], "cuda:1")
            self.assertEqual(fvsr_runs[-1]["active_cuda"], 1)

            fvsr_std.upscale(frames, "flashvsr_v1.1_fp16.safetensors", 2.0, True, device="cpu")
            self.assertEqual(fvsr_runs[-1]["device"], "cpu")
            self.assertEqual(fvsr_runs[-1]["dtype"], torch.float32)

            prev_scopes = len(self.allocation_scopes)
            fvsr_std.upscale(
                frames,
                "flashvsr_v1.1_fp16.safetensors",
                2.0,
                True,
                device="cuda:0",
                offload_mode="virtual_vram",
                virtual_vram_gb=2.0,
                donor_device="cpu",
            )
            self.assertEqual(fvsr_runs[-1]["device"], "cuda:0")
            self.assertEqual(len(self.allocation_scopes), prev_scopes + 1)
            self.assertIn(
                "cuda:0;2.0;cpu",
                fake_fvsr_helpers._loaded["patcher"]._distorch_v2_meta["full_allocation"],
            )

            fvsr_dt2 = aus_nodes["AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU"]()
            self.assertTrue(aus_nodes["AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU"].DEPRECATED)
            prev_scopes = len(self.allocation_scopes)
            fvsr_dt2.upscale(
                frames,
                "flashvsr_v1.1_fp16.safetensors",
                2.0,
                True,
                compute_device="cuda:0",
                virtual_vram_gb=1.5,
                donor_device="cpu",
            )
            self.assertEqual(fvsr_runs[-1]["device"], "cuda:0")
            self.assertEqual(len(self.allocation_scopes), prev_scopes + 1)
            self.assertIn(
                "cuda:0;1.5;cpu",
                fake_fvsr_helpers._loaded["patcher"]._distorch_v2_meta["full_allocation"],
            )
            self.assertIs(fake_fvsr_helpers.load_flashvsr, fake_load_flashvsr)
            self.assertIs(fake_fvsr_helpers.upscale_frames, fake_upscale_frames)

            # 2. LaMa Inpaint preserves hidden UNIQUE_ID, VALIDATE_INPUTS, and routes comfy_torch_device
            lama_cls = aus_nodes["AUSBOSS_NODES_LaMaInpaintMultiGPU"]
            self.assertEqual(lama_cls.INPUT_TYPES()["hidden"], {"unique_id": "UNIQUE_ID"})
            self.assertEqual(lama_cls.VALIDATE_INPUTS(model="big-lama.pt", device="cuda:1"), True)
            self.assertEqual(lama_cls.VALIDATE_INPUTS(model="other.pt"), "bad model")
            lama_cls().inpaint(
                frames, torch.ones((2, 8, 8)), "big-lama.pt", unique_id="42", device="cuda:1"
            )
            self.assertEqual(lama_devices[-1], "cuda:1")
            self.assertEqual(str(fake_lama_helpers.comfy_torch_device()), "cuda:0")

            # MULTIGPU_PLAN aux role overrides AusBoss LaMa device when connected.
            lama_cls().inpaint(
                frames,
                torch.ones((2, 8, 8)),
                "big-lama.pt",
                unique_id="43",
                device="cuda:0",
                plan={"roles": {"aux": {"device": "cpu"}}},
            )
            self.assertEqual(lama_devices[-1], "cpu")

    def test_web_docs_cover_all_nodes_and_example_workflows_are_paired(self):
        import json

        root = SOURCE.parent
        web_docs_dir = root / "docs/web/docs"
        ex_dir = root / "docs/example_workflows"
        api_dir = root / "ci/example_workflows_api"

        # Collect all 121 node IDs + classes across core_nodes and every optional provider module.
        core_nodes = load_module("loaders.core_nodes")
        catalog = load_module("loaders.catalog")
        dummy = type(
            "DummyLoader",
            (),
            {
                "INPUT_TYPES": classmethod(lambda _c: {"required": {}}),
                "RETURN_TYPES": ("MODEL",),
                "FUNCTION": "load",
                "load": lambda self: (),
            },
        )
        all_core_ids = (
            "ImageOnlyCheckpointLoader",
            "unCLIPCheckpointLoader",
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
            "LTXAVTextEncoderLoader",
            "AudioEncoderLoader",
            "LoadMoGeModel",
            "LoadBackgroundRemovalModel",
            "LTXVAudioVAELoader",
            "ModelPatchLoader",
            "LatentUpscaleModelLoader",
            "OpticalFlowLoader",
            "LoadDA3Model",
            "SAM3DBody_Loader",
            "UpscaleModelLoader",
            "FrameInterpolationModelLoader",
        )
        all_mappings = dict(core_nodes.build_core_node_mappings({k: dummy for k in all_core_ids}))
        for mod_name, fn_names in (
            ("providers.gguf", ("load_gguf_nodes",)),
            ("providers.wanvideo", ("load_wanvideo_nodes",)),
            ("providers.kandinsky_sr2", ("load_kandinsky_sr2_nodes",)),
            ("providers.llama_cpp", ("load_llama_cpp_nodes",)),
            ("providers.impact", ("load_impact_pack_nodes", "load_impact_subpack_nodes")),
            ("providers.vae_utils", ("load_vae_utils_nodes",)),
            ("providers.kjnodes", ("load_kjnodes_nodes",)),
            ("providers.ausboss", ("load_ausboss_nodes",)),
            (
                "providers.optional_packs",
                (
                    "load_ltx_nodes",
                    "load_florence_nodes",
                    "load_nf4_nodes",
                    "load_flux_controlnet_nodes",
                    "load_mmaudio_nodes",
                    "load_pulid_nodes",
                ),
            ),
        ):
            mod = load_module(mod_name)
            for fn_name in fn_names:
                all_mappings.update(getattr(mod, fn_name)())

        expected_nodes = set(all_mappings)
        doc_stems = {p.stem for p in web_docs_dir.glob("*.md")}
        self.assertEqual(len(expected_nodes), 123)
        self.assertEqual(doc_stems, expected_nodes)
        self.assertEqual(set(catalog.DISPLAY_NAMES), expected_nodes)

        display_mappings = catalog.build_display_name_mappings(all_mappings)
        self.assertEqual(set(display_mappings), expected_nodes)
        for node_id, label in display_mappings.items():
            self.assertNotEqual(label, node_id, f"Raw class ID leaked into display name: {node_id}")

        deprecated_ids = {
            nid for nid, cls in all_mappings.items() if getattr(cls, "DEPRECATED", False)
        }
        active_ids = expected_nodes - deprecated_ids
        self.assertEqual(len(deprecated_ids), 44)
        self.assertEqual(len(active_ids), 79)
        for nid in deprecated_ids:
            self.assertTrue(
                nid.endswith(("DisTorch2MultiGPU", "DisTorchMultiGPU")) or nid == "UNetLoaderLP",
                nid,
            )
            self.assertEqual(all_mappings[nid].CATEGORY, "multigpu/legacy", nid)

        allowed_categories = {
            "multigpu/core",
            "multigpu/specialty",
            "multigpu/utilities",
            "multigpu/ecosystem/gguf",
            "multigpu/ecosystem/wanvideo",
            "multigpu/ecosystem/kandinsky",
            "multigpu/ecosystem/llama_cpp",
            "multigpu/ecosystem/impact",
            "multigpu/ecosystem/vae_utils",
            "multigpu/ecosystem/kjnodes",
            "multigpu/ecosystem/ausboss",
            "multigpu/ecosystem/ltxvideo",
            "multigpu/ecosystem/florence2",
            "multigpu/ecosystem/nf4",
            "multigpu/ecosystem/xlabs",
            "multigpu/ecosystem/mmaudio",
            "multigpu/ecosystem/pulid",
        }
        for nid in active_ids:
            node_cls = all_mappings[nid]
            self.assertIn(node_cls.CATEGORY, allowed_categories, nid)
            self.assertIn(nid, getattr(node_cls, "SEARCH_ALIASES", []), nid)

        ui_ext = root / "docs/web/js/multigpu_ui.js"
        self.assertTrue(ui_ext.is_file())
        ui_source = ui_ext.read_text(encoding="utf-8")
        self.assertIn("ComfyUI.MultiGPU.ProgressiveUI", ui_source)
        self.assertIn("UNETLoaderPipelineMultiGPU", ui_source)
        self.assertIn("SECTION_LAYOUTS", ui_source)
        self.assertIn("MultiGPUDevicePlan", ui_source)
        self.assertIn("mgpu_pin_local", ui_source)

        # Verify markdown naming convention in docs/ (all lowercase except README.md).
        for md_file in (root / "docs").glob("*.md"):
            if md_file.name != "README.md":
                self.assertEqual(md_file.name, md_file.name.lower(), md_file.name)

        ui_workflows = sorted(ex_dir.glob("*.json"))
        self.assertGreaterEqual(len(ui_workflows), 7)
        for ui_wf in ui_workflows:
            canvas = json.loads(ui_wf.read_text(encoding="utf-8"))
            self.assertIn("nodes", canvas)
            self.assertIn("links", canvas)
            api_wf = api_dir / f"{ui_wf.stem}_api.json"
            self.assertTrue(api_wf.is_file(), f"Missing API workflow pair for {ui_wf.name}")
            api_graph = json.loads(api_wf.read_text(encoding="utf-8"))
            self.assertTrue(api_graph)
