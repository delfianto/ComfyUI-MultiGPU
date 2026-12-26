"""CPU regressions; import individual modules without starting ComfyUI."""

import importlib.util
import os
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"


def load_module(name):
    root_pkg: Any = sys.modules.get("mgpu_regression")
    if root_pkg is None:
        root_pkg = ModuleType("mgpu_regression")
        root_pkg.__path__ = [str(SOURCE)]
        sys.modules["mgpu_regression"] = root_pkg
    elif not hasattr(root_pkg, "__path__"):
        root_pkg.__path__ = [str(SOURCE)]
    if name == "__init__":
        for sub in ("runtime", "distorch", "loaders", "providers"):
            existing = sys.modules.get(f"mgpu_regression.{sub}")
            if existing is not None and getattr(existing, "__file__", None) is None:
                del sys.modules[f"mgpu_regression.{sub}"]
    else:
        for sub in ("runtime", "distorch", "loaders", "providers"):
            sub_name = f"mgpu_regression.{sub}"
            if sub_name not in sys.modules:
                sub_pkg: Any = ModuleType(sub_name)
                sub_pkg.__path__ = [str(SOURCE / sub)]
                sys.modules[sub_name] = sub_pkg
    parts = name.split(".")
    rel_path = SOURCE.joinpath(*parts[:-1], f"{parts[-1]}.py")
    full_name = "mgpu_regression" if name == "__init__" else f"mgpu_regression.{name}"
    spec = importlib.util.spec_from_file_location(
        full_name,
        rel_path,
        submodule_search_locations=[str(SOURCE)] if name == "__init__" else None,
    )
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    if name == "__init__":
        module.__path__ = [str(SOURCE)]
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


class EntryPointTests(unittest.TestCase):
    def test_root_exports_nodes_frontend_and_historical_helpers(self):
        spec = importlib.util.spec_from_file_location(
            "mgpu_entry_regression", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        implementation: Any = ModuleType("mgpu_entry_regression.src")
        implementation.NODE_CLASS_MAPPINGS = {"ExampleNode": object()}
        implementation.NODE_DISPLAY_NAME_MAPPINGS = {"ExampleNode": "Example Node (MultiGPU)"}
        implementation.get_current_device = lambda: "cuda:1"
        with patch.dict(
            sys.modules,
            {"mgpu_entry_regression": module, "mgpu_entry_regression.src": implementation},
        ):
            spec.loader.exec_module(module)
        self.assertIs(module.NODE_CLASS_MAPPINGS, implementation.NODE_CLASS_MAPPINGS)
        self.assertIs(module.NODE_DISPLAY_NAME_MAPPINGS, implementation.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertEqual(module.get_current_device(), "cuda:1")
        self.assertEqual(module.WEB_DIRECTORY, "./docs/web")
        self.assertTrue((ROOT / module.WEB_DIRECTORY / "docs/CLIPLoaderMultiGPU.md").is_file())


class PeerTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module("runtime.p2p")
        self.registry = self.module.MultiGPUP2PRegistry()

    def test_same_device_needs_no_probe(self):
        with patch.object(self.module, "_get_libcudart", side_effect=AssertionError):
            self.assertTrue(self.registry.can_access_peer(1, 1))

    def test_torch_api_and_cache(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "can_device_access_peer", return_value=False) as probe,
        ):
            self.assertFalse(self.registry.can_access_peer(0, 1))
            self.assertFalse(self.registry.can_access_peer(0, 1))
            self.assertEqual(probe.call_count, 1)
            self.registry.clear_cache()
            self.registry.can_access_peer(0, 1)
            self.assertEqual(probe.call_count, 2)

    def test_failed_runtime_probe_is_nonfatal(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "can_device_access_peer", side_effect=RuntimeError("probe")),
            patch.object(self.module, "_get_libcudart", side_effect=OSError("missing library")),
        ):
            self.assertFalse(self.registry.can_access_peer(0, 1))

    def test_ctypes_success_and_cuda_error(self):
        def probe(result, _src, _dst):
            result._obj.value = 1
            return 0

        library = SimpleNamespace(cudaDeviceCanAccessPeer=Mock(side_effect=probe))
        with (
            patch.object(torch.cuda, "can_device_access_peer", None),
            patch.object(self.module, "_get_libcudart", return_value=library),
        ):
            self.assertTrue(self.registry._raw_can_access_peer(0, 1))
            library.cudaDeviceCanAccessPeer.side_effect = None
            library.cudaDeviceCanAccessPeer.return_value = 7
            self.assertFalse(self.registry._raw_can_access_peer(0, 1))

    def test_versioned_linux_runtime(self):
        library = SimpleNamespace()
        with (
            patch.object(self.module.ctypes.util, "find_library", return_value="libcudart.so.13"),
            patch.object(self.module.ctypes, "CDLL", return_value=library) as loader,
        ):
            self.assertIs(self.module._get_libcudart(), library)
            loader.assert_called_once_with("libcudart.so.13")

    def test_windows_runtime_candidates(self):
        host_platform = os.name
        windows = SimpleNamespace(name="nt", path=os.path)
        with (
            patch.object(self.module, "os", windows),
            patch.object(self.module.ctypes.util, "find_library", return_value=None),
            patch.object(self.module.glob, "glob", return_value=["torch/lib/cudart64_13.dll"]),
        ):
            self.assertEqual(self.module._cudart_candidates()[0], "torch/lib/cudart64_13.dll")
            self.assertEqual(os.name, host_platform)

    def test_missing_torch_file_keeps_runtime_fallbacks(self):
        windows = SimpleNamespace(name="nt", path=os.path)
        with (
            patch.object(self.module, "os", windows),
            patch.object(torch, "__file__", None),
            patch.object(self.module.ctypes.util, "find_library", return_value=None),
            patch.object(self.module.glob, "glob") as search,
        ):
            self.assertEqual(self.module._cudart_candidates()[0], "cudart64_13.dll")
            search.assert_not_called()


class MemoryTests(unittest.TestCase):
    def test_audio_layers_need_runtime_cast_support_and_lazy_bias_is_not_read(self):
        module = load_module("distorch.memory_math")
        self.assertFalse(module.supports_donor(torch.nn.Conv1d(2, 4, 3)))

        class AudioLayer(torch.nn.Module):
            comfy_cast_weights = False

            @property
            def bias(self):
                raise AssertionError("planner evaluated bias")

        self.assertTrue(module.supports_donor(AudioLayer()))

    def test_weight_norm_storage(self):
        module = load_module("distorch.memory_math")
        model = torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(3, 2))
        expected = (6 + 2 + 2) * 4  # direction, magnitude, bias
        self.assertEqual(module.model_parameter_bytes(model), expected)

    def test_tied_parameters_are_counted_once(self):
        module = load_module("distorch.memory_math")
        model = torch.nn.Module()
        model.left = torch.nn.Linear(3, 2, bias=False)
        model.right = torch.nn.Linear(3, 2, bias=False)
        model.right.weight = model.left.weight
        self.assertEqual(module.model_parameter_bytes(model), 6 * 4)

    def test_quantized_storage_uses_physical_bytes(self):
        module = load_module("distorch.memory_math")
        model = Mock(spec=torch.nn.Module)
        model.parameters.return_value = [
            SimpleNamespace(nbytes=8, numel=lambda: 8, element_size=lambda: 2)
        ]
        self.assertEqual(module.model_parameter_bytes(model), 8)


class ClipTests(unittest.TestCase):
    def setUp(self):
        self.device = "cuda:0"
        test = self

        class Clip:
            def __init__(self):
                self.patcher = SimpleNamespace(load_device="cuda:1")

            def encode_from_tokens(self, tokens):
                if tokens == "error":
                    raise ValueError("encoding failed")
                return test.device

            def encode_from_tokens_scheduled(self, tokens):
                return self.encode_from_tokens(tokens)

        class VAE:
            device = "cuda:1"

            def encode(self, value):
                return self.decode(value)

            def decode(self, value):
                if value == "error":
                    raise ValueError("VAE failed")
                return test.device

            encode_tiled = encode
            decode_tiled = decode

        self.vae_type = VAE
        comfy: Any = ModuleType("comfy")
        comfy.sd = ModuleType("comfy.sd")
        setattr(comfy.sd, "CLIP", Clip)
        setattr(comfy.sd, "VAE", VAE)
        self.clip_type = Clip
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.sd": comfy.sd}):
            self.module = load_module("runtime.routing")

    @contextmanager
    def guard(self, device, reason):
        _ = reason
        previous = self.device
        self.device = device
        try:
            yield
        finally:
            self.device = previous

    def test_guard_follows_codec_clones_without_touching_siblings(self):
        class Codec(self.clip_type):
            def clone(self):
                return Codec()

        first = Codec()
        untouched = Codec()
        original = Codec.encode_from_tokens
        self.module._guard_codec(first, self.guard)
        second = first.clone()
        self.assertEqual(second.encode_from_tokens("ok"), "cuda:1")
        self.assertEqual(untouched.encode_from_tokens("ok"), "cuda:0")
        self.assertIs(Codec.encode_from_tokens, original)

    def test_direct_and_scheduled_encoder_device(self):
        clip = self.clip_type()
        self.module._guard_codec(clip, self.guard)
        self.assertEqual(clip.encode_from_tokens("ok"), "cuda:1")
        self.assertEqual(clip.encode_from_tokens_scheduled("ok"), "cuda:1")
        self.assertEqual(self.device, "cuda:0")

    def test_exception_restores_device_and_patch_is_idempotent(self):
        clip = self.clip_type()
        original = self.clip_type.encode_from_tokens
        self.module._guard_codec(clip, self.guard)
        self.module._guard_codec(clip, self.guard)
        self.assertIs(original, self.clip_type.encode_from_tokens)
        with self.assertRaises(ValueError):
            clip.encode_from_tokens_scheduled("error")
        self.assertEqual(self.device, "cuda:0")

    def test_alternating_encoders_do_not_capture_another_patchers_device(self):
        first, second = self.clip_type(), self.clip_type()
        self.module._guard_codec(first, self.guard)
        self.module._guard_codec(second, self.guard)
        first.patcher.load_device = "cuda:0"
        second.patcher.load_device = "cuda:1"
        for _ in range(4):
            self.assertEqual(first.encode_from_tokens_scheduled("ok"), "cuda:0")
            self.assertEqual(second.encode_from_tokens_scheduled("ok"), "cuda:1")
            self.assertEqual(self.device, "cuda:0")
        # An offload/reassignment must be observed at the next encode call.
        second.patcher.load_device = "cpu"
        self.assertEqual(second.encode_from_tokens_scheduled("ok"), "cpu")
        self.assertEqual(self.device, "cuda:0")

    def test_vae_standard_tiled_and_exception_restoration(self):
        vae = self.vae_type()
        self.module._guard_codec(vae, self.guard)
        for method in (vae.encode, vae.decode, vae.encode_tiled, vae.decode_tiled):
            self.assertEqual(method("ok"), "cuda:1")
            self.assertEqual(self.device, "cuda:0")
        with self.assertRaises(ValueError):
            vae.encode_tiled("error")
        self.assertEqual(self.device, "cuda:0")


class CompatibilityTests(unittest.TestCase):
    def test_auto_and_empty_allocations_leave_placement_to_core(self):
        allocation = load_module("distorch.compatibility").fixed_allocation
        self.assertEqual(allocation("cuda:0", 12, "cpu", " AUTO "), "")
        self.assertEqual(allocation("cuda:0", 0, "cpu", ""), "")
        self.assertEqual(allocation("cuda:0", 4, "cpu", ""), "#cuda:0;4;cpu")
        self.assertEqual(allocation("cuda:0", 0, "cpu", "cpu,*"), "cpu,*#cuda:0")

    def test_only_pristine_vision_encoders_reuse_loaded_weights(self):
        convert = load_module("distorch.compatibility").static_patcher
        original = SimpleNamespace(
            model=object(),
            cached_patcher_init=None,
            patches={},
            loaded_size=Mock(return_value=0),
            get_clone_model_override=Mock(),
            clone=Mock(),
            get_non_dynamic_delegate=Mock(),
        )
        owner = SimpleNamespace(model=original.model, encode_image=Mock())
        self.assertIs(convert(owner, original), original.clone.return_value)
        original.clone.assert_called_once_with(
            disable_dynamic=True, model_override=original.get_clone_model_override.return_value
        )
        original.patches["weight"] = True
        self.assertIs(convert(owner, original), original.get_non_dynamic_delegate.return_value)
        original.patches.clear()
        original.loaded_size.return_value = 100
        self.assertIs(convert(owner, original), original.get_non_dynamic_delegate.return_value)

    def test_static_output_uses_native_reload_and_preserves_other_outputs(self):
        convert = load_module("distorch.compatibility").static_output
        delegate = SimpleNamespace(model=object())
        original = SimpleNamespace(
            model=object(), is_dynamic=lambda: True, get_non_dynamic_delegate=lambda: delegate
        )
        self.assertEqual(convert((original, 2)), (delegate, 2))
        for attr in ("first_stage_model", "cond_stage_model"):
            wrapped = SimpleNamespace(patcher=original, **{attr: original.model})
            self.assertIs(convert((wrapped,))[0].patcher, delegate)
            self.assertIs(getattr(wrapped, attr), delegate.model)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.registry = {}
        folder = ModuleType("folder_paths")
        nodes: Any = ModuleType("nodes")
        nodes.NODE_CLASS_MAPPINGS = self.registry
        device: Any = ModuleType("mgpu_regression.runtime.devices")
        device.get_device_list = lambda: ["cpu", "cuda:0", "cuda:1"]
        with patch.dict(
            sys.modules,
            {
                "folder_paths": folder,
                "nodes": nodes,
                "mgpu_regression.runtime.devices": device,
            },
        ):
            self.nodes = load_module("providers.optional_packs")
            self.wrappers = load_module("loaders.factories")

    def test_standard_clip_loaders_restore_selection_after_failure(self):
        state = SimpleNamespace(device="cuda:0")

        def load(self, **kwargs):
            self.kwargs = kwargs
            self.selected = state.device
            raise ValueError("provider load failure")

        provider = type("Provider", (), {"FUNCTION": "load", "load": load})
        package = SimpleNamespace(
            cuda_device_guard=lambda *_args, **_kwargs: nullcontext(),
            get_current_text_encoder_device=lambda: state.device,
            set_current_text_encoder_device=lambda device: setattr(state, "device", device),
        )
        for factory, workaround in [
            (self.wrappers.override_class_clip, True),
            (self.wrappers.override_class_clip_no_device, False),
        ]:
            with self.subTest(workaround=workaround):
                with patch.dict(sys.modules, {"mgpu_regression": package}):
                    node = factory(provider)()
                with self.assertRaisesRegex(ValueError, "provider load failure"):
                    node.override(device="cuda:1", future_option=True)
                self.assertEqual(node.selected, "cuda:1")
                self.assertEqual(state.device, "cuda:0")
                expected: dict[str, Any] = {"future_option": True}
                if workaround:
                    expected["device"] = "default"
                self.assertEqual(node.kwargs, expected)

    def test_florence_tracks_schema_and_keyword_arguments(self):
        for name in ("Florence2ModelLoader", "DownloadAndLoadFlorence2Model"):
            schema = {"required": {"model": (["new-model"],), "precision": (["bf16"],)}}
            upstream = Mock()
            upstream.INPUT_TYPES.return_value = schema
            self.registry[name] = upstream
            node = getattr(self.nodes, name)
            self.assertIs(node.INPUT_TYPES(), schema)
            node().loadmodel(model="new-model", precision="bf16", future_option=True)
            upstream.return_value.loadmodel.assert_called_once_with(
                model="new-model", precision="bf16", future_option=True
            )

    def test_florence_schema_initializes_provider_paths_and_preserves_argument_order(self):
        class Provider:
            @classmethod
            def INPUT_TYPES(cls):
                cls.model_paths = {"Florence-2-base": "/models/LLM/Florence-2-base"}
                return {"required": {"model": (list(cls.model_paths),), "precision": (["fp16"],)}}

            def loadmodel(
                self,
                model,
                precision,
                lora=None,
                convert_to_safetensors=False,
                attention=None,
                **kwargs,
            ):
                return (
                    self.model_paths[model],
                    precision,
                    lora,
                    convert_to_safetensors,
                    attention,
                    kwargs,
                )

        self.registry["Florence2ModelLoader"] = Provider
        shim = self.nodes.Florence2ModelLoader
        self.assertFalse(hasattr(Provider, "model_paths"))
        shim.INPUT_TYPES()
        self.assertEqual(
            shim().loadmodel(
                "Florence-2-base", "fp16", "adapter", True, attention="sdpa", future_option=42
            ),
            ("/models/LLM/Florence-2-base", "fp16", "adapter", True, "sdpa", {"future_option": 42}),
        )

    def test_ltx_passes_unet_and_vae_config(self):
        upstream = Mock()
        self.registry["LTXVLoader"] = upstream
        config = {"test_setting": 42}
        loader = self.nodes.LTXVLoader()
        loader._load_unet("cuda:0", "cpu", {}, 16, torch.float16, config=config)
        upstream.return_value._load_unet.assert_called_once_with(
            "cuda:0", "cpu", {}, 16, torch.float16, config=config
        )
        loader._load_vae({}, config=config)
        upstream.return_value._load_vae.assert_called_once_with({}, config=config)

    def test_schema_copy_does_not_mutate_or_deepcopy_upstream(self):
        class NonCopyable:
            def __deepcopy__(self, memo):
                raise AssertionError("Schema metadata must not be deep-copied")

        schema = {"required": {"model": ("MODEL",)}, "optional": {"metadata": NonCopyable()}}
        base = type("Base", (), {"INPUT_TYPES": classmethod(lambda cls: schema)})
        package = SimpleNamespace(
            cuda_device_guard=Mock(), get_current_device=Mock(), set_current_device=Mock()
        )
        with patch.dict(sys.modules, {"mgpu_regression": package}):
            wrapped = self.wrappers.override_class(base)
        actual = wrapped.INPUT_TYPES()
        self.assertNotIn("device", schema["optional"])
        self.assertIn("device", actual["optional"])
        self.assertIs(actual["optional"]["metadata"], schema["optional"]["metadata"])


if __name__ == "__main__":
    unittest.main()
