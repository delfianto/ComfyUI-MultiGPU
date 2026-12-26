"""Bounded memory snapshot diagnostics for MultiGPU operations."""

import logging
from collections import deque
from datetime import UTC, datetime
from typing import Any

import comfy.model_management as mm
import psutil
import torch

logger: Any = logging.getLogger("MultiGPU")

# Bound the whole history, including callers that generate unique identifiers.
_MEMORY_HISTORY = deque(maxlen=256)


def _capture_memory_snapshot():
    """Capture memory snapshot for CPU and all devices."""
    from .devices import get_device_list

    snapshot = {}
    vm = psutil.virtual_memory()
    snapshot["cpu"] = (vm.used, vm.total)

    devices = [d for d in get_device_list() if d != "cpu"]
    for dev_str in devices:
        device = torch.device(dev_str)
        total = mm.get_total_memory(device)
        free_info = mm.get_free_memory(device, torch_free_too=True)
        system_free = free_info[0] if isinstance(free_info, tuple) else free_info
        used = max(0, total - system_free)
        snapshot[dev_str] = (used, total)

    return snapshot


def _log_snapshot(identifier, tag, ts, snapshot):
    timestamp = ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    label = f"{identifier}_{tag}".ljust(35)
    parts = [f"{dev}|{snapshot[dev][0] / 1024**3:.2f}" for dev in sorted(snapshot)]
    logger.mgpu_mm_log(f"{timestamp} {label} {' '.join(parts)}")


def multigpu_memory_log(identifier, tag):
    """Keep the most recent 256 explicit samples across all callers."""
    if identifier == "print_summary":
        previous = None
        for key, label, ts, snapshot in sorted(_MEMORY_HISTORY.copy(), key=lambda row: row[0]):
            if key != previous:
                logger.mgpu_mm_log(f"=== memory summary: {key} ===")
                previous = key
            _log_snapshot(key, label, ts, snapshot)
        return

    sample = (identifier, tag, datetime.now(UTC), _capture_memory_snapshot())
    _MEMORY_HISTORY.append(sample)
    _log_snapshot(*sample)
