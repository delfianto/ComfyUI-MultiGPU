"""Mixed-storage reservation and donor-GPU eviction regressions."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_regressions import load_module


class DistributedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module("distorch.donor_memory")

    def tensor(self, device, size, pointer):
        return SimpleNamespace(
            device=device,
            untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: pointer, nbytes=lambda: size),
        )

    def model(self, parameters, buffers=()):
        return SimpleNamespace(parameters=lambda: iter(parameters), buffers=lambda: iter(buffers))

    def test_missing_plan_defers_partial_eviction_to_core_detach(self):
        patcher = SimpleNamespace(model=SimpleNamespace())
        self.assertEqual(self.module.fixed_partial_unload(patcher, "cpu", 100), 0)

    def test_partial_offload_skips_existing_donors_ties_and_adapters(self):
        device = torch.device("cuda:0")
        model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in range(5)))
        layers = list(model.children())
        moves = [Mock() for _ in layers]
        layers[3].weight = layers[4].weight
        blocks = []
        for index, layer in enumerate(layers):
            setattr(layer, "comfy_cast_weights", False)
            setattr(layer, "comfy_patched_weights", True)
            layer.to = moves[index]
            blocks.append((str(index), layer, "Linear", 24))
        plan = {"device_assignments": {"cuda:0": blocks}}
        patcher = SimpleNamespace(
            model=model,
            load_device=device,
            patches={"2.weight": []},
            weight_wrapper_patches={},
            _distorch_cached_assignments=plan,
        )
        # One layer is already on the CPU. Shared storage makes the real delta
        # smaller than the nominal bytes of the one eligible layer.
        sizes = iter((100, 80))
        setattr(
            self.module,
            "resident_storage_bytes",
            lambda m: {device: next(sizes) if m is model else (0 if m is layers[1] else 24)},
        )
        self.assertEqual(self.module.offload_compute_layers(patcher, "cpu", 16), 20)
        self.assertEqual(getattr(model, "model_loaded_weight_memory"), 80)
        moves[0].assert_called_once_with("cpu")
        for move in moves[1:]:
            move.assert_not_called()

    def test_root_layer_with_adapter_is_not_partially_evicted(self):
        device = torch.device("cuda:0")
        layer = torch.nn.Linear(2, 2)
        setattr(layer, "comfy_cast_weights", False)
        setattr(layer, "comfy_patched_weights", True)
        layer.to = Mock()
        plan = {"device_assignments": {"cuda:0": [("", layer, "Linear", 24)]}}
        patcher = SimpleNamespace(
            model=layer,
            load_device=device,
            patches={"weight": []},
            weight_wrapper_patches={},
            _distorch_cached_assignments=plan,
        )
        with patch.object(self.module, "resident_storage_bytes", return_value={device: 24}):
            self.assertEqual(self.module.offload_compute_layers(patcher, "cpu", 1), 0)
        layer.to.assert_not_called()

    def test_partial_offload_accepts_cast_capable_layer_without_bias_parameter(self):
        class LazyBiasCastLinear(torch.nn.Module):
            comfy_cast_weights = True
            comfy_patched_weights = True

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

            @property
            def bias(self):
                return None

        device = torch.device("cuda:0")
        model = torch.nn.Sequential(LazyBiasCastLinear(), LazyBiasCastLinear())
        layers = list(model.children())
        move_0 = Mock()
        move_1 = Mock()
        layers[0].to = move_0
        layers[1].to = move_1
        plan = {
            "device_assignments": {
                "cuda:0": [
                    ("0", layers[0], "LazyBiasCastLinear", 16),
                    ("1", layers[1], "LazyBiasCastLinear", 16),
                ]
            }
        }
        patcher = SimpleNamespace(
            model=model,
            load_device=device,
            patches={},
            weight_wrapper_patches={},
            _distorch_cached_assignments=plan,
        )
        sizes = iter((32, 16))
        with patch.object(
            self.module,
            "resident_storage_bytes",
            side_effect=lambda m: {device: next(sizes) if m is model else 16},
        ):
            self.assertEqual(self.module.offload_compute_layers(patcher, "cpu", 8), 16)
        move_1.assert_called_once_with("cpu")
        move_0.assert_not_called()
        self.assertTrue(layers[1].comfy_cast_weights)

    def test_planner_preserves_sub_megabyte_byte_quotas_and_logs_cross_gpu_p2p(self):
        mm = SimpleNamespace(
            get_total_memory=lambda dev: (
                16 * 1024**3 if str(dev).startswith("cuda:") else 64 * 1024**3
            )
        )
        comfy_mod = SimpleNamespace(
            float=SimpleNamespace(),
            model_management=mm,
            utils=SimpleNamespace(),
        )
        p2p = SimpleNamespace(can_access_peer=Mock(return_value=False))
        devices_mod = SimpleNamespace(get_device_list=lambda: ["cpu", "cuda:0", "cuda:1"])
        with patch.dict(
            sys.modules,
            {
                "comfy": comfy_mod,
                "comfy.float": comfy_mod.float,
                "comfy.model_management": mm,
                "comfy.utils": comfy_mod.utils,
                "mgpu_regression.runtime.devices": devices_mod,
                "mgpu_regression.runtime.p2p": SimpleNamespace(p2p_registry=p2p),
            },
        ):
            st = load_module("distorch.safetensors")

            class CastLeaf(torch.nn.Module):
                comfy_cast_weights = True
                bias = None

            leaf_a = CastLeaf()
            leaf_b = CastLeaf()
            block_bytes = 512 * 1024  # 0.5 MiB each (previously truncated to 0.0000 on 64 GiB RAM)
            load_list = Mock(
                return_value=[
                    (block_bytes, block_bytes, "embed_tokens", leaf_a, []),
                    (block_bytes, block_bytes, "layers.0", leaf_b, []),
                ]
            )

            class DummyPatcher:
                pass

            patcher = SimpleNamespace(_load_list=load_list, is_clip=True)
            clone = DummyPatcher()
            st._clone_placement(
                SimpleNamespace(_distorch_v2_meta={"full_allocation": "cpu,1#cpu"}, is_clip=True),
                clone,
            )
            self.assertTrue(getattr(clone, "is_clip", False))

            plan = st.analyze_safetensor_loading(patcher, "cuda:1,512k;cpu,*#cuda:0", is_clip=True)
            # _load_list() is fetched once instead of re-walking the module tree.
            load_list.assert_called_once_with()
            # Head block stays pinned on cuda:0 because is_clip=True; layers.0 fits in cuda:1's exact 512 KiB quota!
            self.assertEqual(plan["block_assignments"]["embed_tokens"], "cuda:0")
            self.assertEqual(plan["block_assignments"]["layers.0"], "cuda:1")
            p2p.can_access_peer.assert_called_once_with(0, 1)

    def test_diagnostics_bound_unique_callers_and_delegate_cache_clear(self):
        mm = Mock()
        modules = {
            "comfy": SimpleNamespace(model_management=mm),
            "comfy.model_management": mm,
            "server": Mock(),
            "psutil": Mock(),
        }
        with patch.dict(sys.modules, modules):
            memory = load_module("runtime.diagnostics")
            devices = load_module("runtime.devices")
            with (
                patch.object(memory, "logger"),
                patch.object(memory, "_capture_memory_snapshot", return_value={"cpu": (1, 2)}),
            ):
                for i in range(300):
                    memory.multigpu_memory_log(str(i), "sample")
                memory.multigpu_memory_log("print_summary", "")
                self.assertEqual(len(memory._MEMORY_HISTORY), 256)
                self.assertEqual(memory._MEMORY_HISTORY[0][0], "44")
            mm.soft_empty_cache.assert_not_called()
            with patch.object(devices.gc, "collect"):
                devices.soft_empty_cache_multigpu()
            mm.soft_empty_cache.assert_called_once_with()
            modules["server"].PromptServer.instance.prompt_queue.set_flag.assert_not_called()

    def test_real_tied_parameters_and_buffer_views_count_one_storage(self):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(torch.ones(8))
        model.register_buffer("alias", model.weight.detach()[:2])
        model.register_buffer("extra", torch.ones(3, dtype=torch.uint8))
        self.assertEqual(self.module.resident_storage_bytes(model), {torch.device("cpu"): 35})

    def test_packed_weights_include_scale_storage_without_dequantization(self):
        data = self.tensor("cuda:1", 8, 100)
        scale = self.tensor("cuda:1", 4, 200)
        quantized = SimpleNamespace(
            __tensor_flatten__=lambda: (["packed", "scale"], None),
            packed=data,
            scale=scale,
            numel=Mock(side_effect=AssertionError("must not evaluate logical weights")),
        )
        model = self.model([quantized, quantized], [scale, self.tensor("cpu", 2, 300)])
        self.assertEqual(
            self.module.resident_storage_bytes(model),
            {
                torch.device("cuda:1"): 12,
                torch.device("cpu"): 2,
            },
        )

    def test_plan_reserves_compute_and_donor_but_not_already_resident_storage(self):
        pending = self.model([self.tensor("cpu", 20, 1)])
        partial = self.model([self.tensor("cuda:1", 6, 2)], [self.tensor("cpu", 4, 3)])
        resident = self.model([self.tensor("cuda:0", 30, 4)])
        plan = {
            "device_assignments": {
                "cuda:0": [("a", pending, "Linear", 20), ("b", resident, "Linear", 30)],
                "cuda:1": [("c", partial, "Linear", 10)],
                "cpu": [],
            }
        }
        self.assertEqual(
            self.module.allocation_memory_required(plan),
            {
                torch.device("cuda:0"): 20,
                torch.device("cuda:1"): 4,
            },
        )

    def loaded(self, device, resident, freed, metadata=True):
        inner = self.model([self.tensor(resident, freed, id(freed))])
        loaded = SimpleNamespace(
            device=device, model=SimpleNamespace(model=inner), is_dead=lambda: False
        )

        if metadata:
            loaded.model._distorch_v2_meta = {"full_allocation": "#cuda:0;6;cuda:1"}

        def unload():
            self.free += freed
            return True

        loaded.model_unload = Mock(side_effect=unload)
        return loaded

    def management(self, loaded):
        self.free = 0
        return SimpleNamespace(
            current_loaded_models=loaded,
            get_free_memory=lambda _device: self.free,
            soft_empty_cache=Mock(),
        )

    def test_donor_residents_evict_after_core_and_stop_when_enough_memory_is_free(self):
        first = self.loaded("cuda:0", "cuda:1", 20)
        second = self.loaded("cuda:0", "cuda:1", 30)
        mm = self.management([first, second])
        core = Mock(return_value=[])
        free = self.module.preserve_distributed_eviction(core, mm)
        self.assertEqual(free(25, "cuda:1", for_dynamic=True, ram_required=99), [second])
        core.assert_called_once_with(25, "cuda:1", [], for_dynamic=True, ram_required=99)
        second.model_unload.assert_called_once_with()
        first.model_unload.assert_not_called()
        self.assertEqual(mm.current_loaded_models, [first])
        mm.soft_empty_cache.assert_called_once_with()

    def test_requested_models_and_unrelated_devices_are_never_evicted(self):
        protected = self.loaded("cuda:0", "cuda:1", 20)
        ordinary = self.loaded("cuda:0", "cuda:1", 30, metadata=False)
        other = self.loaded("cuda:0", "cpu", 40)
        native = self.loaded("cuda:1", "cuda:1", 50)
        dead = self.loaded("cuda:0", "cuda:1", 60)
        dead.is_dead = lambda: True
        mm = self.management([protected, ordinary, other, native, dead])
        free = self.module.preserve_distributed_eviction(Mock(return_value=[]), mm)
        self.assertEqual(free(100, "cuda:1", keep_loaded=iter([protected])), [])
        for loaded in mm.current_loaded_models:
            loaded.model_unload.assert_not_called()

    def test_core_results_arguments_and_non_gpu_requests_are_preserved(self):
        loaded = self.loaded("cuda:0", "cuda:1", 20)
        mm = self.management([loaded])
        sentinel = object()
        core = Mock(return_value=[sentinel])
        free = self.module.preserve_distributed_eviction(core, mm)
        for device in (None, "cpu"):
            self.assertEqual(free(100, device, [loaded], True, 10, 20), [sentinel])
            core.assert_called_with(100, device, [loaded], True, 10, 20)
        loaded.model_unload.assert_not_called()

    def test_sufficient_free_memory_and_failed_detach_keep_models_registered(self):
        loaded = self.loaded("cuda:0", "cuda:1", 20)
        mm = self.management([loaded])
        free = self.module.preserve_distributed_eviction(Mock(return_value=[]), mm)
        self.free = 100
        self.assertEqual(free(50, "cuda:1"), [])
        loaded.model_unload.assert_not_called()
        self.free = 0
        loaded.model_unload.return_value = False
        loaded.model_unload.side_effect = None
        self.assertEqual(free(50, "cuda:1"), [])
        self.assertEqual(mm.current_loaded_models, [loaded])


class QuantizedAllocationTests(unittest.TestCase):
    def test_only_cross_cuda_allocations_pause_allocation_recording(self):
        from contextlib import contextmanager

        module = load_module("distorch.donor_memory")
        active = True
        pauses = []

        @contextmanager
        def pause():
            nonlocal active
            previous = active
            active = False
            pauses.append(True)
            try:
                yield
            finally:
                active = previous

        def allocate(weight, args, kwargs):
            return (active, weight, args, kwargs)

        guarded = module.guard_quantized_empty_like(allocate, pause)
        for source, target, should_pause in [
            ("cuda:1", "cuda:0", True),
            ("cuda:0", "cuda:1", True),
            ("cuda:1", "cuda:1", False),
            ("cpu", "cuda:0", False),
            ("cuda:1", "cpu", False),
            ("cuda:0", None, False),
        ]:
            with self.subTest(source=source, target=target):
                weight = SimpleNamespace(device=source)
                options = {"device": target, "dtype": torch.bfloat16, "memory_format": "format"}
                result = guarded(weight, (weight,), options)
                self.assertEqual(result, (not should_pause, weight, (weight,), options))
                self.assertTrue(active)
        self.assertEqual(len(pauses), 2)

    def test_recording_resumes_after_allocation_failure(self):
        from contextlib import contextmanager

        module = load_module("distorch.donor_memory")
        events = []

        @contextmanager
        def pause():
            events.append("pause")
            try:
                yield
            finally:
                events.append("resume")

        guarded = module.guard_quantized_empty_like(
            Mock(side_effect=ValueError("allocation failure")), pause
        )
        with self.assertRaisesRegex(ValueError, "allocation failure"):
            guarded(SimpleNamespace(device="cuda:1"), (), {"device": torch.device("cuda:0")})
        self.assertEqual(events, ["pause", "resume"])
