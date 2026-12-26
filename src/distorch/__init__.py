"""DisTorch2 fixed layer splitting, donor memory accounting and LoRA policies."""

from .compatibility import (
    OFFLOAD_MODES as OFFLOAD_MODES,
)
from .compatibility import (
    PLAN_ROLES as PLAN_ROLES,
)
from .compatibility import (
    fixed_allocation as fixed_allocation,
)
from .compatibility import (
    is_pristine_patcher as is_pristine_patcher,
)
from .compatibility import (
    offload_mode_input as offload_mode_input,
)
from .compatibility import (
    plan_socket_input as plan_socket_input,
)
from .compatibility import (
    resolve_offload_allocation as resolve_offload_allocation,
)
from .compatibility import (
    resolve_plan_role as resolve_plan_role,
)
from .compatibility import (
    static_output as static_output,
)
from .compatibility import (
    static_patcher as static_patcher,
)
from .donor_memory import (
    allocation_memory_required as allocation_memory_required,
)
from .donor_memory import (
    allocation_scope as allocation_scope,
)
from .donor_memory import (
    fixed_partial_unload as fixed_partial_unload,
)
from .donor_memory import (
    guard_quantized_empty_like as guard_quantized_empty_like,
)
from .donor_memory import (
    offload_compute_layers as offload_compute_layers,
)
from .donor_memory import (
    preserve_distributed_eviction as preserve_distributed_eviction,
)
from .donor_memory import (
    reserve_devices as reserve_devices,
)
from .donor_memory import (
    resident_storage_bytes as resident_storage_bytes,
)
from .lora_policy import (
    MODES as MODES,
)
from .lora_policy import (
    attach_functions as attach_functions,
)
from .lora_policy import (
    layer_patches as layer_patches,
)
from .lora_policy import (
    lora_mode_input as lora_mode_input,
)
from .lora_policy import (
    resolve_mode as resolve_mode,
)
from .memory_math import (
    model_parameter_bytes as model_parameter_bytes,
)
from .memory_math import (
    supports_donor as supports_donor,
)
from .safetensors import (
    analyze_safetensor_loading as analyze_safetensor_loading,
)
from .safetensors import (
    calculate_safetensor_vvram_allocation as calculate_safetensor_vvram_allocation,
)
from .safetensors import (
    placement_plan as placement_plan,
)
from .safetensors import (
    register_patched_safetensor_modelpatcher as register_patched_safetensor_modelpatcher,
)
