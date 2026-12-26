"""Optional provider tests for Kandinsky-ImageSR-2.0 and ComfyUI-llama-cpp_vllm."""

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch
from test_regressions import SOURCE, load_module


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

        @contextmanager
        def allocation_scope(_patcher):
            yield

        donor_mem.allocation_scope = allocation_scope

        deep_guard: Any = ModuleType("mgpu_regression.runtime.dynamic_traversal")
        deep_guard.bind_deep_graph = Mock()

        self.node_registry: dict[str, Any] = {}
        nodes_mod: Any = ModuleType("nodes")
        nodes_mod.NODE_CLASS_MAPPINGS = self.node_registry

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
                "nodes": nodes_mod,
                "mgpu_regression": self.package,
                "mgpu_regression.runtime.devices": devices,
                "mgpu_regression.distorch.safetensors": distorch,
                "mgpu_regression.distorch.donor_memory": donor_mem,
                "mgpu_regression.runtime.dynamic_traversal": deep_guard,
                "comfy": comfy,
                "comfy.model_patcher": comfy.model_patcher,
                "comfy.model_management": comfy.model_management,
                "comfy.patcher_extension": patcher_ext,
            },
        )
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_kandinsky_sr2_lazy_registration_v3_unpacking_and_distorch2_split(self):
        # Load MultiGPU wrapper BEFORE KandinskyImageSR2Loader exists in NODE_CLASS_MAPPINGS
        # to simulate unsorted os.listdir custom_nodes initialization order.
        ksr = load_module("providers.kandinsky_sr2")
        nodes_map = ksr.load_kandinsky_sr2_nodes()
        self.assertEqual(
            set(nodes_map),
            {"KandinskyImageSR2LoaderMultiGPU", "KandinskyImageSR2LoaderDisTorch2MultiGPU"},
        )

        # Now register the V3 provider after MultiGPU wrapper creation.
        class FakeTransformer(torch.nn.Module):
            def forward(self, x):
                return x

        def make_patcher():
            base = SimpleNamespace(diffusion_model=FakeTransformer())
            static_clone: Any = SimpleNamespace(
                model=base,
                load_device=torch.device("cuda:0"),
                offload_device=torch.device("cpu"),
                is_dynamic=lambda: False,
                get_callbacks=lambda *_a: (),
                add_callback_with_key=Mock(),
                get_wrappers=lambda *_a: (),
                add_wrapper_with_key=Mock(),
            )
            return SimpleNamespace(
                model=base,
                load_device=torch.device("cuda:0"),
                offload_device=torch.device("cpu"),
                cached_patcher_init=None,
                patches={},
                loaded_size=lambda: 0,
                is_dynamic=lambda: True,
                get_clone_model_override=lambda: (base, ({}, {}, {}, set())),
                clone=lambda **_kw: static_clone,
                get_callbacks=lambda *_a: (),
                add_callback_with_key=Mock(),
                get_wrappers=lambda *_a: (),
                add_wrapper_with_key=Mock(),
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
                return SimpleNamespace(args=(make_patcher(),))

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
        # Build a realistic fake ComfyUI-llama-cpp_vllm module so inspect.getmodule resolves it.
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
                info = {
                    "clip_model_path": clip_model_path,
                    "verbose": verbose,
                    "use_gpu": use_gpu,
                    **kwargs,
                }
                handler_inits.append(info)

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
                {"device", "split_mode", "tensor_split", "n_cpu_moe"},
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

            # 1. Single-GPU pinning on cuda:1 (split_mode=auto, empty tensor_split -> split_mode=0).
            (cfg_gpu1,) = node.loadmodel(**base_kwargs, device="cuda:1")
            self.assertEqual(len(llama_inits), 1)
            self.assertEqual(llama_inits[-1]["main_gpu"], 1)
            self.assertEqual(llama_inits[-1]["split_mode"], 0)
            self.assertIsNone(llama_inits[-1]["tensor_split"])
            self.assertEqual(llama_inits[-1]["active_cuda"], 1)
            self.assertTrue(handler_inits[-1]["use_gpu"])

            # 2. Repeat call with identical placement hits cache without reloading Llama.
            node.loadmodel(**base_kwargs, device="cuda:1")
            self.assertEqual(len(llama_inits), 1)

            # 3. Lazy reload after unload_all_models() / force_offload=True preserves cuda:1 placement!
            FakeStorage.clean(all=True)
            FakeStorage.load_model(cfg_gpu1)
            self.assertEqual(len(llama_inits), 2)
            self.assertEqual(llama_inits[-1]["main_gpu"], 1)
            self.assertEqual(llama_inits[-1]["split_mode"], 0)
            self.assertEqual(llama_inits[-1]["active_cuda"], 1)

            # 4. Multi-GPU split + MoE CPU offload invalidates cache and passes tensor_split + cpu_moe.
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

            # 5. CPU placement forces n_gpu_layers=0 and chat_handler use_gpu=False.
            node.loadmodel(**base_kwargs, device="cpu")
            self.assertEqual(len(llama_inits), 4)
            self.assertEqual(llama_inits[-1]["n_gpu_layers"], 0)
            self.assertEqual(llama_inits[-1]["split_mode"], 0)
            self.assertFalse(handler_inits[-1]["use_gpu"])
            # Provider module attributes must be restored after every load.
            self.assertIs(fake_mod.Llama, FakeLlama)
            self.assertIs(fake_mod.Qwen3VLChatHandler, FakeQwen3VLChatHandler)

            # 6. Native llama_cpp_model_loader remains untouched (default main_gpu=0, split_mode=1).
            FakeStorage.clean(all=True)
            FakeNativeLoader().loadmodel(**base_kwargs)
            self.assertEqual(len(llama_inits), 5)
            self.assertEqual(llama_inits[-1]["main_gpu"], 0)
            self.assertEqual(llama_inits[-1]["split_mode"], 1)
            self.assertEqual(llama_inits[-1]["n_gpu_layers"], -1)

            with self.assertRaisesRegex(ValueError, "tensor_split"):
                node.loadmodel(**base_kwargs, device="cuda:0", tensor_split="0, 0")
