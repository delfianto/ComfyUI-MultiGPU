"""Only fixed donor reservations and explicit ejection supplement core scheduling."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_regressions import load_module


class CoreLoadingContractTests(unittest.TestCase):
    def setUp(self):
        self.memory = load_module("distorch.donor_memory")
        self.active = SimpleNamespace(currently_used=True)
        self.mm = SimpleNamespace(
            free_memory=Mock(return_value=[]),
            get_free_memory=Mock(return_value=4096),
            get_total_memory=Mock(return_value=1024),
            minimum_inference_memory=Mock(return_value=10),
            current_loaded_models=[self.active],
        )
        self.patcher = SimpleNamespace(load_device="cuda:0", _distorch_v2_meta={})
        self.plan = {"device_assignments": {"cuda:0": [1], "cpu": [2]}}

    def test_cpu_donor_uses_only_native_budget(self):
        self.memory.reserve_devices(self.patcher, self.plan, self.mm)
        self.mm.free_memory.assert_not_called()

    def test_only_missing_gpu_donor_storage_needs_a_reservation(self):
        self.plan["device_assignments"]["cuda:1"] = [3]
        amounts = {torch.device("cuda:0"): 400, torch.device("cuda:1"): 100}
        original = self.mm.free_memory
        with patch.object(self.memory, "allocation_memory_required", return_value=amounts):
            self.memory.reserve_devices(self.patcher, self.plan, self.mm)
            amounts[torch.device("cuda:1")] = 0
            self.memory.reserve_devices(self.patcher, self.plan, self.mm)
        original.assert_called_once_with(100 * 1.1 + 10, torch.device("cuda:1"), [self.active])
        self.assertIs(self.mm.free_memory, original)

    def test_ejection_protects_active_models_and_skips_empty_devices(self):
        self.patcher._distorch_v2_meta["eject_models"] = True
        self.plan["device_assignments"]["cuda:1"] = []
        amounts = {torch.device("cuda:0"): 0, torch.device("cuda:1"): 0}
        with patch.object(self.memory, "allocation_memory_required", return_value=amounts):
            self.memory.reserve_devices(self.patcher, self.plan, self.mm)
        self.mm.free_memory.assert_called_once_with(1024, torch.device("cuda:0"), [self.active])
