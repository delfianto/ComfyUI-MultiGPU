"""ComfyUI-MultiGPU package facade and node registration entry point."""

from nodes import NODE_CLASS_MAPPINGS as GLOBAL_NODE_CLASS_MAPPINGS

from .distorch import (
    analyze_safetensor_loading as analyze_safetensor_loading,
)
from .distorch import (
    calculate_safetensor_vvram_allocation as calculate_safetensor_vvram_allocation,
)
from .distorch import (
    register_patched_safetensor_modelpatcher as register_patched_safetensor_modelpatcher,
)
from .loaders import (
    CheckpointLoaderAdvancedDisTorch2MultiGPU as CheckpointLoaderAdvancedDisTorch2MultiGPU,
)
from .loaders import (
    CheckpointLoaderAdvancedMultiGPU as CheckpointLoaderAdvancedMultiGPU,
)
from .loaders import (
    DeviceSelectorMultiGPU as DeviceSelectorMultiGPU,
)
from .loaders import (
    DistributeModelDisTorch2 as DistributeModelDisTorch2,
)
from .loaders import (
    MultiGPUDevicePlan as MultiGPUDevicePlan,
)
from .loaders import (
    UNetLoaderLP as UNetLoaderLP,
)
from .loaders import (
    UNETLoaderPipelineMultiGPU as UNETLoaderPipelineMultiGPU,
)
from .loaders import (
    build_core_node_mappings,
    build_display_name_mappings,
)
from .loaders import (
    override_class as override_class,
)
from .loaders import (
    override_class_clip as override_class_clip,
)
from .loaders import (
    override_class_clip_no_device as override_class_clip_no_device,
)
from .loaders import (
    override_class_offload as override_class_offload,
)
from .loaders import (
    override_class_with_distorch as override_class_with_distorch,
)
from .loaders import (
    override_class_with_distorch_clip as override_class_with_distorch_clip,
)
from .loaders import (
    override_class_with_distorch_clip_no_device as override_class_with_distorch_clip_no_device,
)
from .loaders import (
    override_class_with_distorch_gguf as override_class_with_distorch_gguf,
)
from .loaders import (
    override_class_with_distorch_safetensor_v2 as override_class_with_distorch_safetensor_v2,
)
from .loaders import (
    override_class_with_distorch_safetensor_v2_clip as override_class_with_distorch_safetensor_v2_clip,
)
from .loaders import (
    override_class_with_distorch_safetensor_v2_clip_no_device as override_class_with_distorch_safetensor_v2_clip_no_device,
)
from .providers import (
    check_module_exists as check_module_exists,
)
from .providers import (
    register_and_count as _register_provider_map,
)
from .providers import (
    register_optional_providers,
)
from .runtime import (
    DEBUG_LOG as DEBUG_LOG,
)
from .runtime import (
    FOCUS_LOG_LEVEL as FOCUS_LOG_LEVEL,
)
from .runtime import (
    MGPU_MM_LOG as MGPU_MM_LOG,
)
from .runtime import (
    _aimdo_device_ready as _aimdo_device_ready,
)
from .runtime import (
    _coerce_torch_device as _coerce_torch_device,
)
from .runtime import (
    bind_deep_graph as bind_deep_graph,
)
from .runtime import (
    cuda_device_guard as cuda_device_guard,
)
from .runtime import (
    get_current_device as get_current_device,
)
from .runtime import (
    get_current_text_encoder_device as get_current_text_encoder_device,
)
from .runtime import (
    get_current_unet_offload_device as get_current_unet_offload_device,
)
from .runtime import (
    get_device_list as get_device_list,
)
from .runtime import (
    is_accelerator_available as is_accelerator_available,
)
from .runtime import (
    logger as logger,
)
from .runtime import (
    multigpu_memory_log as multigpu_memory_log,
)
from .runtime import (
    multigpu_runtime_device_guard as multigpu_runtime_device_guard,
)
from .runtime import (
    route_output as route_output,
)
from .runtime import (
    set_current_device as set_current_device,
)
from .runtime import (
    set_current_text_encoder_device as set_current_text_encoder_device,
)
from .runtime import (
    set_current_unet_offload_device as set_current_unet_offload_device,
)
from .runtime import (
    soft_empty_cache_multigpu as soft_empty_cache_multigpu,
)

NODE_CLASS_MAPPINGS = build_core_node_mappings(GLOBAL_NODE_CLASS_MAPPINGS)
registration_data = register_optional_providers(NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS = build_display_name_mappings(NODE_CLASS_MAPPINGS)


def register_and_count(module_names, node_map):
    """Register MultiGPU node wrappers into NODE_CLASS_MAPPINGS."""
    result = _register_provider_map(NODE_CLASS_MAPPINGS, registration_data, module_names, node_map)
    NODE_DISPLAY_NAME_MAPPINGS.update(build_display_name_mappings(NODE_CLASS_MAPPINGS))
    return result
