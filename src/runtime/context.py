"""Logging, task-local device ContextVars, CUDA device scopes and AIMDO readiness."""

import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from types import MethodType
from typing import Any

import comfy.memory_management
import comfy.model_management as mm
import torch

MGPU_MM_LOG = False
DEBUG_LOG = False

logger: Any = logging.getLogger("MultiGPU")
logger.propagate = False

FOCUS_LOG_LEVEL = logging.INFO + 5
logging.addLevelName(FOCUS_LOG_LEVEL, "FOCUS")

if not hasattr(logger, "focus"):

    def focus(self, message, *args, **kwargs):
        if self.isEnabledFor(FOCUS_LOG_LEVEL):
            self._log(FOCUS_LOG_LEVEL, message, args, **kwargs)

    logger.focus = MethodType(focus, logger)

if not logger.handlers:
    log_level = logging.DEBUG if DEBUG_LOG else logging.INFO
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(log_level)

    json_log_path = os.environ.get("MGPU_JSON_LOG_PATH")
    json_static_fields = {}
    if json_log_path:
        try:
            json_static_fields = json.loads(os.environ.get("MGPU_JSON_STATIC_FIELDS", "{}"))
        except json.JSONDecodeError:
            json_static_fields = {}

        level_aliases = {
            "CRITICAL": logging.CRITICAL,
            "ERROR": logging.ERROR,
            "WARNING": logging.WARNING,
            "FOCUS": FOCUS_LOG_LEVEL,
            "INFO": logging.INFO,
            "DEBUG": logging.DEBUG,
        }

        json_min_level = FOCUS_LOG_LEVEL
        configured_min_level = os.environ.get("MGPU_JSON_MIN_LEVEL")
        if configured_min_level:
            value = configured_min_level.strip()
            upper_value = value.upper()
            if upper_value in level_aliases:
                json_min_level = level_aliases[upper_value]
            else:
                try:
                    json_min_level = int(value)
                except ValueError:
                    json_min_level = FOCUS_LOG_LEVEL

        class JsonLineFileHandler(logging.Handler):
            def __init__(self, path, static_fields, min_level, overwrite):
                super().__init__()
                self.path = Path(path)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.static_fields = static_fields
                self.setLevel(min_level)
                if overwrite:
                    try:
                        with self.path.open("w", encoding="utf-8") as handle:
                            handle.write("")
                    except OSError:
                        pass

            def emit(self, record):
                message = record.getMessage()
                category = None
                if message.startswith("[") and "]" in message:
                    bracket_split = message.split("]", 1)
                    category = bracket_split[0].strip("[]")
                payload = {
                    "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    "level": record.levelname,
                    "name": record.name,
                    "message": message,
                }
                if category:
                    payload["event_category"] = category
                if hasattr(record, "mgpu_context") and isinstance(
                    getattr(record, "mgpu_context", None), dict
                ):
                    payload.update(getattr(record, "mgpu_context", {}))
                workflow_id = os.environ.get("MGPU_JSON_WORKFLOW")
                prompt_id = os.environ.get("MGPU_JSON_PROMPT")
                if workflow_id:
                    payload.setdefault("workflow_id", workflow_id)
                if prompt_id:
                    payload.setdefault("prompt_id", prompt_id)
                if self.static_fields:
                    payload.update(self.static_fields)
                try:
                    with self.path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
                except OSError:
                    pass

        overwrite_value = os.environ.get("MGPU_JSON_OVERWRITE", "true").strip().lower()
        overwrite_enabled = overwrite_value not in {"0", "false", "no"}

        logger.addHandler(
            JsonLineFileHandler(
                json_log_path, json_static_fields, json_min_level, overwrite_enabled
            )
        )


def mgpu_mm_log_method(self, msg):
    """Add MultiGPU model management logging method to logger instance."""
    if MGPU_MM_LOG:
        self.focus(
            f"[MultiGPU Model Management] {msg}",
            extra={"mgpu_context": {"component": "model_management"}},
        )


logger.mgpu_mm_log = MethodType(mgpu_mm_log_method, logger)

_default_compute = mm.get_torch_device()
_default_encoder = mm.text_encoder_device()
_default_offload = mm.unet_offload_device()
_current_device = ContextVar("multigpu.current_device", default=_default_compute)
_current_text_encoder_device = ContextVar(
    "multigpu.current_text_encoder_device", default=_default_encoder
)
_current_unet_offload_device = ContextVar(
    "multigpu.current_unet_offload_device", default=_default_offload
)
_aimdo_readiness_cache: dict[int, bool | None] = {}
_aimdo_readiness_warning_keys: set[tuple[int, str]] = set()


def set_current_device(device):
    """Set the current device context for MultiGPU operations."""
    _current_device.set(device)
    logger.debug(f"[MultiGPU Initialization] current_device set to: {device}")


def set_current_text_encoder_device(device):
    """Set the current text encoder device context for CLIP models."""
    _current_text_encoder_device.set(device)
    logger.debug(f"[MultiGPU Initialization] current_text_encoder_device set to: {device}")


def set_current_unet_offload_device(device):
    """Set the current UNet offload device context."""
    _current_unet_offload_device.set(device)
    logger.debug(f"[MultiGPU Initialization] current_unet_offload_device set to: {device}")


def get_current_device():
    """Get the current device context for MultiGPU operations at runtime."""
    return _current_device.get()


def get_current_text_encoder_device():
    """Get the current text encoder device context for CLIP models at runtime."""
    return _current_text_encoder_device.get()


def get_current_unet_offload_device():
    """Get the current UNet offload device context at runtime."""
    return _current_unet_offload_device.get()


def _coerce_torch_device(device: Any) -> torch.device | None:
    """Best-effort conversion to torch.device for guard and patch helpers."""
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    try:
        return torch.device(device)
    except (TypeError, RuntimeError, ValueError):
        return None


@contextmanager
def cuda_device_guard(device, reason="runtime"):
    """Temporarily switch the real CUDA current device for non-primary execution paths."""
    target_device = _coerce_torch_device(device)
    previous_device_index = None
    switched_device = False

    if (
        target_device is not None
        and target_device.type == "cuda"
        and target_device.index is not None
        and torch.cuda.is_available()
    ):
        previous_device_index = torch.cuda.current_device()
        if previous_device_index != target_device.index:
            logger.info(
                f"[MultiGPU CUDA Guard] Switching CUDA current device {previous_device_index} -> {target_device.index} ({reason})"
            )
            torch.cuda.set_device(target_device.index)
            switched_device = True

    try:
        yield target_device
    finally:
        if switched_device and previous_device_index is not None and target_device is not None:
            torch.cuda.set_device(previous_device_index)
            logger.info(
                f"[MultiGPU CUDA Guard] Restored CUDA current device {target_device.index} -> {previous_device_index} ({reason})"
            )


@contextmanager
def multigpu_runtime_device_guard(device, reason="runtime"):
    """Align MultiGPU logical device state with the real runtime device for inference."""
    original_device = get_current_device()
    target_device = _coerce_torch_device(device) or device
    if target_device is not None:
        set_current_device(target_device)
        logger.info(f"[MultiGPU Runtime] Using runtime device {target_device} ({reason})")
    try:
        with cuda_device_guard(target_device, reason=reason):
            yield _coerce_torch_device(target_device)
    finally:
        set_current_device(original_device)


def _aimdo_device_ready(device):
    """Return True/False for known aimdo readiness, or None when it cannot be probed."""
    if not getattr(comfy.memory_management, "aimdo_enabled", False):
        return False

    target_device = _coerce_torch_device(device)
    if target_device is None or target_device.type != "cuda" or target_device.index is None:
        return False
    if _aimdo_readiness_cache.get(target_device.index) is True:
        return True

    try:
        from comfy_aimdo import control as aimdo_control

        get_devctx = getattr(aimdo_control, "get_devctx", None)
        if not callable(get_devctx):
            warning_key = (target_device.index, "missing_get_devctx")
            if warning_key not in _aimdo_readiness_warning_keys:
                logger.warning(
                    "[MultiGPU] comfy_aimdo.control.get_devctx missing; device readiness is unverified"
                )
                _aimdo_readiness_warning_keys.add(warning_key)
            _aimdo_readiness_cache[target_device.index] = None
            return None
        if not get_devctx(target_device.index):
            return False
        _aimdo_readiness_cache[target_device.index] = True
        return True
    except RuntimeError as exc:
        if "not initialized" in str(exc).lower():
            _aimdo_readiness_cache[target_device.index] = False
            return False
        warning_key = (target_device.index, str(exc))
        if warning_key not in _aimdo_readiness_warning_keys:
            logger.warning(
                f"[MultiGPU] Unexpected comfy_aimdo readiness failure for {target_device}: {exc}"
            )
            _aimdo_readiness_warning_keys.add(warning_key)
        _aimdo_readiness_cache[target_device.index] = None
        return None
    except Exception as exc:
        warning_key = (target_device.index, str(exc))
        if warning_key not in _aimdo_readiness_warning_keys:
            logger.warning(
                f"[MultiGPU] Unexpected comfy_aimdo readiness failure for {target_device}: {exc}"
            )
            _aimdo_readiness_warning_keys.add(warning_key)
        _aimdo_readiness_cache[target_device.index] = None
        return None
