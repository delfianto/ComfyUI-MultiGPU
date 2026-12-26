"""
Model Management Extensions for MultiGPU
Extends ComfyUI's model management with multi-device capabilities and lifecycle tracking.
"""

import logging
from collections import deque
from datetime import UTC, datetime
from typing import Any

import comfy.model_management as mm
import psutil
import server
import torch

logger: Any = logging.getLogger("MultiGPU")


# Bound the whole history, including callers that generate unique identifiers.
_MEMORY_HISTORY = deque(maxlen=256)


def _capture_memory_snapshot():
    """Capture memory snapshot for CPU and all devices"""
    # Import here to avoid circular dependency
    from .device_utils import get_device_list

    snapshot = {}

    # CPU
    vm = psutil.virtual_memory()
    snapshot["cpu"] = (vm.used, vm.total)

    # GPU devices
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


# ==========================================================================================
# Memory Management and Cleanup
# ==========================================================================================

CPU_MEMORY_THRESHOLD_PERCENT = 85.0
CPU_RESET_HYSTERESIS_PERCENT = 5.0
_last_cpu_usage_at_reset = 0.0


def trigger_executor_cache_reset(reason="policy", force=False):
    """Trigger PromptExecutor.reset() by setting 'free_memory' flag"""
    global _last_cpu_usage_at_reset

    prompt_server = server.PromptServer.instance
    if prompt_server is None:
        logger.debug("[MultiGPU_Memory_Management] PromptServer not initialized")
        return

    if prompt_server.prompt_queue.currently_running and not force:
        logger.debug(
            f"[MultiGPU_Memory_Management] Skipping reset during execution (reason: {reason})"
        )
        return

    multigpu_memory_log("executor_reset", f"pre-trigger ({reason})")
    logger.info(
        f"[MultiGPU_Memory_Management] Triggering PromptExecutor cache reset. Reason: {reason}"
    )

    prompt_server.prompt_queue.set_flag("free_memory", True)
    logger.debug("[MultiGPU_Memory_Management] 'free_memory' flag set")

    vm = psutil.virtual_memory()
    _last_cpu_usage_at_reset = vm.percent

    multigpu_memory_log("executor_reset", f"post-trigger ({reason})")


def check_cpu_memory_threshold(threshold_percent=CPU_MEMORY_THRESHOLD_PERCENT):
    """Check CPU memory and trigger reset if threshold exceeded"""
    if server.PromptServer.instance is None:
        return

    if server.PromptServer.instance.prompt_queue.currently_running:
        return

    vm = psutil.virtual_memory()
    current_usage = vm.percent

    if current_usage > threshold_percent:
        if current_usage > (_last_cpu_usage_at_reset + CPU_RESET_HYSTERESIS_PERCENT):
            logger.warning(
                f"[MultiGPU_Memory_Monitor] CPU usage ({current_usage:.1f}%) exceeds threshold ({threshold_percent:.1f}%)"
            )
            multigpu_memory_log("cpu_monitor", f"trigger:{current_usage:.1f}pct")
            trigger_executor_cache_reset(reason="cpu_threshold_exceeded", force=False)
        else:
            logger.debug(
                f"[MultiGPU_Memory_Monitor] CPU usage high ({current_usage:.1f}%) but within hysteresis"
            )
            multigpu_memory_log("cpu_monitor", f"skip_hysteresis:{current_usage:.1f}pct")


def force_full_system_cleanup(reason="manual", force=True):
    """Mirror ComfyUI-Manager 'Free model and node cache' by setting unload_models=True and free_memory=True flags."""
    vm = psutil.virtual_memory()
    pre_cpu = vm.used
    pre_models = len(mm.current_loaded_models)

    multigpu_memory_log("full_cleanup", f"start:{reason}")
    logger.mgpu_mm_log(
        f"[ManagerMatch] Requesting cleanup (reason={reason}) | pre_models={pre_models}, cpu_used_gib={pre_cpu / (1024**3):.2f}"
    )

    if server.PromptServer.instance is not None:
        pq = server.PromptServer.instance.prompt_queue
        if (not pq.currently_running) or force:
            pq.set_flag("unload_models", True)
            pq.set_flag("free_memory", True)
            logger.mgpu_mm_log("[ManagerMatch] Flags set: unload_models=True, free_memory=True")
        else:
            logger.mgpu_mm_log("[ManagerMatch] Skipped - execution active and force=False")

    vm = psutil.virtual_memory()
    post_cpu = vm.used
    post_models = len(mm.current_loaded_models)
    delta_cpu_mb = (post_cpu - pre_cpu) / (1024**2)

    multigpu_memory_log("full_cleanup", f"requested:{reason}")
    summary = f"[ManagerMatch] Cleanup requested (reason={reason}) | models {pre_models}->{post_models}, cpu_delta_mb={delta_cpu_mb:.2f}"
    logger.mgpu_mm_log(summary)
    return summary
