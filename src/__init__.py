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
import comfy.model_patcher
import folder_paths
import torch

from nodes import NODE_CLASS_MAPPINGS as GLOBAL_NODE_CLASS_MAPPINGS

from .device_utils import (
    get_device_list as get_device_list,
)
from .device_utils import (
    is_accelerator_available as is_accelerator_available,
)
from .device_utils import (
    soft_empty_cache_multigpu as soft_empty_cache_multigpu,
)
from .model_management_mgpu import (
    check_cpu_memory_threshold as check_cpu_memory_threshold,
)
from .model_management_mgpu import (
    force_full_system_cleanup as force_full_system_cleanup,
)
from .model_management_mgpu import (
    multigpu_memory_log as multigpu_memory_log,
)
from .model_management_mgpu import (
    trigger_executor_cache_reset as trigger_executor_cache_reset,
)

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
                    # Fail silently for JSON logging so primary logging continues.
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


def _normalize_module_name(module_name):
    """Normalize a custom node directory name for tolerant matching."""
    return "".join(char for char in os.path.basename(module_name).lower() if char.isalnum())


def check_module_exists(module_path):
    """Check if a custom node module exists in ComfyUI custom_nodes directory."""
    custom_nodes_paths = folder_paths.get_folder_paths("custom_nodes")
    normalized_module_path = _normalize_module_name(module_path)

    for custom_nodes_path in custom_nodes_paths:
        full_path = os.path.join(custom_nodes_path, module_path)
        logger.debug(f"[MultiGPU] Checking for module at {full_path}")
        if os.path.isdir(full_path):
            logger.debug(f"[MultiGPU] Found exact module match for {module_path} at {full_path}")
            return True

    for custom_nodes_path in custom_nodes_paths:
        try:
            with os.scandir(custom_nodes_path) as entries:
                for entry in entries:
                    if not entry.is_dir():
                        continue
                    if _normalize_module_name(entry.name) == normalized_module_path:
                        logger.debug(
                            f"[MultiGPU] Found normalized module match for {module_path} at {entry.path}"
                        )
                        return True
        except OSError:
            continue

    logger.debug(f"[MultiGPU] Module {module_path} not found - skipping")
    return False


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
_aimdo_readiness_cache = {}
_aimdo_readiness_warning_keys = set()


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


from .checkpoint_multigpu import (
    CheckpointLoaderAdvancedDisTorch2MultiGPU,
    CheckpointLoaderAdvancedMultiGPU,
)
from .clip_dynamic_load_list_guard import bind_deep_graph as bind_deep_graph
from .clip_runtime_device_guard import route_output as route_output
from .distorch_2 import (
    analyze_safetensor_loading as analyze_safetensor_loading,
)
from .distorch_2 import (
    calculate_safetensor_vvram_allocation as calculate_safetensor_vvram_allocation,
)
from .distorch_2 import (
    register_patched_safetensor_modelpatcher as register_patched_safetensor_modelpatcher,
)
from .nodes import (
    CheckpointLoaderNF4,
    CLIPLoaderGGUF,
    DeviceSelectorMultiGPU,
    DownloadAndLoadFlorence2Model,
    DualCLIPLoaderGGUF,
    Florence2ModelLoader,
    LoadFluxControlNet,
    LTXVLoader,
    MMAudioFeatureUtilsLoader,
    MMAudioModelLoader,
    MMAudioSampler,
    PulidEvaClipLoader,
    PulidInsightFaceLoader,
    PulidModelLoader,
    QuadrupleCLIPLoaderGGUF,
    TripleCLIPLoaderGGUF,
    UnetLoaderGGUF,
    UnetLoaderGGUFAdvanced,
    UNetLoaderLP,
)
from .wrappers import (
    override_class,
    override_class_clip,
    override_class_clip_no_device,
    override_class_offload,
    override_class_with_distorch_clip,
    override_class_with_distorch_clip_no_device,
    override_class_with_distorch_gguf,
    override_class_with_distorch_safetensor_v2,
    override_class_with_distorch_safetensor_v2_clip,
    override_class_with_distorch_safetensor_v2_clip_no_device,
)
from .wrappers import (
    override_class_with_distorch as override_class_with_distorch,
)
from .wrappers import (
    override_class_with_distorch_gguf_v2 as override_class_with_distorch_gguf_v2,
)


def _load_wanvideo_nodes():
    from .wanvideo import (
        DownloadAndLoadWav2VecModel,
        FantasyTalkingModelLoader,
        LoadWanVideoClipTextEncoder,
        LoadWanVideoT5TextEncoder,
        WanVideoBlockSwap,
        WanVideoClipVisionEncode,
        WanVideoControlnetLoader,
        WanVideoDecode,
        WanVideoEncode,
        WanVideoImageToVideoEncode,
        WanVideoModelLoader,
        WanVideoSampler,
        WanVideoTextEncode,
        WanVideoTextEncodeCached,
        WanVideoTextEncodeSingle,
        WanVideoTinyVAELoader,
        WanVideoUni3C_ControlnetLoader,
        WanVideoVACEEncode,
        WanVideoVAELoader,
        Wav2VecModelLoader,
    )

    return {
        "LoadWanVideoT5TextEncoderMultiGPU": LoadWanVideoT5TextEncoder,
        "WanVideoTextEncodeMultiGPU": WanVideoTextEncode,
        "WanVideoTextEncodeCachedMultiGPU": WanVideoTextEncodeCached,
        "WanVideoTextEncodeSingleMultiGPU": WanVideoTextEncodeSingle,
        "WanVideoVAELoaderMultiGPU": WanVideoVAELoader,
        "WanVideoTinyVAELoaderMultiGPU": WanVideoTinyVAELoader,
        "WanVideoBlockSwapMultiGPU": WanVideoBlockSwap,
        "WanVideoImageToVideoEncodeMultiGPU": WanVideoImageToVideoEncode,
        "WanVideoDecodeMultiGPU": WanVideoDecode,
        "WanVideoModelLoaderMultiGPU": WanVideoModelLoader,
        "WanVideoSamplerMultiGPU": WanVideoSampler,
        "WanVideoVACEEncodeMultiGPU": WanVideoVACEEncode,
        "WanVideoEncodeMultiGPU": WanVideoEncode,
        "LoadWanVideoClipTextEncoderMultiGPU": LoadWanVideoClipTextEncoder,
        "WanVideoClipVisionEncodeMultiGPU": WanVideoClipVisionEncode,
        "WanVideoControlnetLoaderMultiGPU": WanVideoControlnetLoader,
        "FantasyTalkingModelLoaderMultiGPU": FantasyTalkingModelLoader,
        "Wav2VecModelLoaderMultiGPU": Wav2VecModelLoader,
        "WanVideoUni3C_ControlnetLoaderMultiGPU": WanVideoUni3C_ControlnetLoader,
        "DownloadAndLoadWav2VecModelMultiGPU": DownloadAndLoadWav2VecModel,
    }


NODE_CLASS_MAPPINGS = {
    "CheckpointLoaderAdvancedMultiGPU": CheckpointLoaderAdvancedMultiGPU,
    "CheckpointLoaderAdvancedDisTorch2MultiGPU": CheckpointLoaderAdvancedDisTorch2MultiGPU,
    "DeviceSelectorMultiGPU": DeviceSelectorMultiGPU,
    "UNetLoaderLP": UNetLoaderLP,
}


# These checkpoint variants also return vision components. Preserve the exact
# core output order. Only the diffusion model gets fixed placement.
for checkpoint_id in ("ImageOnlyCheckpointLoader", "unCLIPCheckpointLoader"):
    checkpoint_loader = GLOBAL_NODE_CLASS_MAPPINGS.get(checkpoint_id)
    if checkpoint_loader is not None:
        NODE_CLASS_MAPPINGS[checkpoint_id + "MultiGPU"] = override_class(checkpoint_loader)
        NODE_CLASS_MAPPINGS[checkpoint_id + "DisTorch2MultiGPU"] = (
            override_class_with_distorch_safetensor_v2(checkpoint_loader)
        )

NODE_CLASS_MAPPINGS["UNETLoaderMultiGPU"] = override_class(GLOBAL_NODE_CLASS_MAPPINGS["UNETLoader"])
NODE_CLASS_MAPPINGS["VAELoaderMultiGPU"] = override_class(GLOBAL_NODE_CLASS_MAPPINGS["VAELoader"])
NODE_CLASS_MAPPINGS["CLIPLoaderMultiGPU"] = override_class_clip(
    GLOBAL_NODE_CLASS_MAPPINGS["CLIPLoader"]
)
NODE_CLASS_MAPPINGS["DualCLIPLoaderMultiGPU"] = override_class_clip(
    GLOBAL_NODE_CLASS_MAPPINGS["DualCLIPLoader"]
)
NODE_CLASS_MAPPINGS["TripleCLIPLoaderMultiGPU"] = override_class_clip_no_device(
    GLOBAL_NODE_CLASS_MAPPINGS["TripleCLIPLoader"]
)
NODE_CLASS_MAPPINGS["QuadrupleCLIPLoaderMultiGPU"] = override_class_clip_no_device(
    GLOBAL_NODE_CLASS_MAPPINGS["QuadrupleCLIPLoader"]
)
NODE_CLASS_MAPPINGS["CLIPVisionLoaderMultiGPU"] = override_class_clip_no_device(
    GLOBAL_NODE_CLASS_MAPPINGS["CLIPVisionLoader"]
)
NODE_CLASS_MAPPINGS["CheckpointLoaderSimpleMultiGPU"] = override_class(
    GLOBAL_NODE_CLASS_MAPPINGS["CheckpointLoaderSimple"]
)
NODE_CLASS_MAPPINGS["ControlNetLoaderMultiGPU"] = override_class(
    GLOBAL_NODE_CLASS_MAPPINGS["ControlNetLoader"]
)
NODE_CLASS_MAPPINGS["DiffusersLoaderMultiGPU"] = override_class(
    GLOBAL_NODE_CLASS_MAPPINGS["DiffusersLoader"]
)
NODE_CLASS_MAPPINGS["DiffControlNetLoaderMultiGPU"] = override_class(
    GLOBAL_NODE_CLASS_MAPPINGS["DiffControlNetLoader"]
)
NODE_CLASS_MAPPINGS["UNETLoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
    GLOBAL_NODE_CLASS_MAPPINGS["UNETLoader"]
)
NODE_CLASS_MAPPINGS["VAELoaderDisTorch2MultiGPU"] = override_class_with_distorch_safetensor_v2(
    GLOBAL_NODE_CLASS_MAPPINGS["VAELoader"]
)
NODE_CLASS_MAPPINGS["CLIPLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2_clip(GLOBAL_NODE_CLASS_MAPPINGS["CLIPLoader"])
)
NODE_CLASS_MAPPINGS["DualCLIPLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2_clip(GLOBAL_NODE_CLASS_MAPPINGS["DualCLIPLoader"])
)
NODE_CLASS_MAPPINGS["TripleCLIPLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2_clip_no_device(
        GLOBAL_NODE_CLASS_MAPPINGS["TripleCLIPLoader"]
    )
)
NODE_CLASS_MAPPINGS["QuadrupleCLIPLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2_clip_no_device(
        GLOBAL_NODE_CLASS_MAPPINGS["QuadrupleCLIPLoader"]
    )
)
NODE_CLASS_MAPPINGS["CLIPVisionLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2_clip_no_device(
        GLOBAL_NODE_CLASS_MAPPINGS["CLIPVisionLoader"]
    )
)
NODE_CLASS_MAPPINGS["CheckpointLoaderSimpleDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2(GLOBAL_NODE_CLASS_MAPPINGS["CheckpointLoaderSimple"])
)
NODE_CLASS_MAPPINGS["ControlNetLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2(GLOBAL_NODE_CLASS_MAPPINGS["ControlNetLoader"])
)
NODE_CLASS_MAPPINGS["DiffusersLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2(GLOBAL_NODE_CLASS_MAPPINGS["DiffusersLoader"])
)
NODE_CLASS_MAPPINGS["DiffControlNetLoaderDisTorch2MultiGPU"] = (
    override_class_with_distorch_safetensor_v2(GLOBAL_NODE_CLASS_MAPPINGS["DiffControlNetLoader"])
)


def _register_optional_core_loaders():
    ltx_av_encoder = GLOBAL_NODE_CLASS_MAPPINGS.get("LTXAVTextEncoderLoader")
    if ltx_av_encoder is not None:
        NODE_CLASS_MAPPINGS["LTXAVTextEncoderLoaderMultiGPU"] = override_class_clip(ltx_av_encoder)
        NODE_CLASS_MAPPINGS["LTXAVTextEncoderLoaderDisTorch2MultiGPU"] = (
            override_class_with_distorch_safetensor_v2_clip(ltx_av_encoder)
        )

    for loader_id in ("AudioEncoderLoader", "LoadMoGeModel", "LoadBackgroundRemovalModel"):
        loader = GLOBAL_NODE_CLASS_MAPPINGS.get(loader_id)
        if loader is not None:
            NODE_CLASS_MAPPINGS[loader_id + "MultiGPU"] = override_class_clip_no_device(loader)
            NODE_CLASS_MAPPINGS[loader_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2_clip_no_device(loader)
            )

    for loader_id, direct_model in (
        ("LTXVAudioVAELoader", False),
        ("ModelPatchLoader", False),
        ("LatentUpscaleModelLoader", True),
        ("OpticalFlowLoader", True),
        ("LoadDA3Model", True),
        ("SAM3DBody_Loader", True),
    ):
        loader = GLOBAL_NODE_CLASS_MAPPINGS.get(loader_id)
        if loader is not None:
            NODE_CLASS_MAPPINGS[loader_id + "MultiGPU"] = override_class(
                loader, direct_model=direct_model
            )
            NODE_CLASS_MAPPINGS[loader_id + "DisTorch2MultiGPU"] = (
                override_class_with_distorch_safetensor_v2(loader, direct_model=direct_model)
            )

    # Pure torch.nn descriptors have no cast-capable layers to split across donors.
    for loader_id in ("UpscaleModelLoader", "FrameInterpolationModelLoader"):
        loader = GLOBAL_NODE_CLASS_MAPPINGS.get(loader_id)
        if loader is not None:
            NODE_CLASS_MAPPINGS[loader_id + "MultiGPU"] = override_class(loader)


_register_optional_core_loaders()

logger.info("[MultiGPU] Initiating custom_node Registration. . .")
dash_line = "-" * 47
fmt_reg = "{:<30}{:>5}{:>10}"
logger.info(dash_line)
logger.info(fmt_reg.format("custom_node", "Found", "Nodes"))
logger.info(dash_line)

registration_data = []


def register_and_count(module_names, node_map):
    """Register MultiGPU node wrappers for detected custom node modules."""
    found = False
    for name in module_names:
        if check_module_exists(name):
            found = True
            break

    count = 0
    if found:
        try:
            resolved_node_map = node_map() if callable(node_map) else node_map
        except Exception as exc:
            logger.warning(f"[MultiGPU] Failed to register nodes for {module_names[0]}: {exc}")
            resolved_node_map = {}

        if not isinstance(resolved_node_map, dict):
            raise TypeError("Node provider must return a mapping")
        initial_len = len(NODE_CLASS_MAPPINGS)
        for key, value in resolved_node_map.items():
            NODE_CLASS_MAPPINGS[key] = value
        count = len(NODE_CLASS_MAPPINGS) - initial_len

    registration_data.append(
        {"name": module_names[0], "found": "Y" if found else "N", "count": count}
    )
    return found


ltx_nodes = {"LTXVLoaderMultiGPU": override_class(LTXVLoader)}
register_and_count(["ComfyUI-LTXVideo", "comfyui-ltxvideo"], ltx_nodes)

florence_nodes = {
    "Florence2ModelLoaderMultiGPU": override_class_offload(Florence2ModelLoader, text_encoder=True),
    "DownloadAndLoadFlorence2ModelMultiGPU": override_class_offload(
        DownloadAndLoadFlorence2Model, text_encoder=True
    ),
}
register_and_count(["ComfyUI-Florence2", "comfyui-florence2"], florence_nodes)

nf4_nodes = {"CheckpointLoaderNF4MultiGPU": override_class(CheckpointLoaderNF4)}
register_and_count(["ComfyUI_bitsandbytes_NF4", "comfyui_bitsandbytes_nf4"], nf4_nodes)

flux_controlnet_nodes = {"LoadFluxControlNetMultiGPU": override_class(LoadFluxControlNet)}
register_and_count(["x-flux-comfyui"], flux_controlnet_nodes)

mmaudio_nodes = {
    "MMAudioModelLoaderMultiGPU": override_class(MMAudioModelLoader),
    "MMAudioFeatureUtilsLoaderMultiGPU": override_class(MMAudioFeatureUtilsLoader),
    "MMAudioSamplerMultiGPU": override_class(MMAudioSampler),
}
register_and_count(["ComfyUI-MMAudio", "comfyui-mmaudio"], mmaudio_nodes)

gguf_nodes = {
    "UnetLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_gguf(UnetLoaderGGUF),
    "UnetLoaderGGUFAdvancedDisTorchMultiGPU": override_class_with_distorch_gguf(
        UnetLoaderGGUFAdvanced
    ),
    "CLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip(CLIPLoaderGGUF),
    "DualCLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip(DualCLIPLoaderGGUF),
    "TripleCLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip_no_device(
        TripleCLIPLoaderGGUF
    ),
    "QuadrupleCLIPLoaderGGUFDisTorchMultiGPU": override_class_with_distorch_clip_no_device(
        QuadrupleCLIPLoaderGGUF
    ),
    "UnetLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(UnetLoaderGGUF),
    "UnetLoaderGGUFAdvancedDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2(
        UnetLoaderGGUFAdvanced
    ),
    "CLIPLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2_clip(
        CLIPLoaderGGUF
    ),
    "DualCLIPLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2_clip(
        DualCLIPLoaderGGUF
    ),
    "TripleCLIPLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2_clip_no_device(
        TripleCLIPLoaderGGUF
    ),
    "QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU": override_class_with_distorch_safetensor_v2_clip_no_device(
        QuadrupleCLIPLoaderGGUF
    ),
    "UnetLoaderGGUFMultiGPU": override_class(UnetLoaderGGUF),
    "UnetLoaderGGUFAdvancedMultiGPU": override_class(UnetLoaderGGUFAdvanced),
    "CLIPLoaderGGUFMultiGPU": override_class_clip(CLIPLoaderGGUF),
    "DualCLIPLoaderGGUFMultiGPU": override_class_clip(DualCLIPLoaderGGUF),
    "TripleCLIPLoaderGGUFMultiGPU": override_class_clip_no_device(TripleCLIPLoaderGGUF),
    "QuadrupleCLIPLoaderGGUFMultiGPU": override_class_clip_no_device(QuadrupleCLIPLoaderGGUF),
}
register_and_count(
    ["ComfyUI-GGUF", "comfyui-gguf", "ComfyUI-GGUF-Loader", "comfyui-gguf-loader"], gguf_nodes
)

pulid_nodes = {
    "PulidModelLoaderMultiGPU": override_class(PulidModelLoader),
    "PulidInsightFaceLoaderMultiGPU": override_class(PulidInsightFaceLoader),
    "PulidEvaClipLoaderMultiGPU": override_class(PulidEvaClipLoader),
}
register_and_count(["PuLID_ComfyUI", "pulid_comfyui"], pulid_nodes)

register_and_count(["ComfyUI-WanVideoWrapper", "comfyui-wanvideowrapper"], _load_wanvideo_nodes)

for item in registration_data:
    logger.info(fmt_reg.format(item["name"], item["found"], str(item["count"])))
logger.info(dash_line)

logger.info(
    f"[MultiGPU] Registration complete. Final mappings: {', '.join(NODE_CLASS_MAPPINGS.keys())}"
)
