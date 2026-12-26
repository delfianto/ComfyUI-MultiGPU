# DiffusionModelLoaderKJDisTorch2MultiGPU

Wraps `ComfyUI-KJNodes` `DiffusionModelLoaderKJ` (weight/compute dtype overrides, cuBLAS linear, SageAttention, and extra VACE/connector state-dict merging) with MultiGPU placement. Includes DisTorch2 distributed layer sharding across compute and donor devices.

- **Category**: `multigpu/distorch_2`
- **Upstream / source**: `ComfyUI-KJNodes` (`src/providers/kjnodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Diffusion model from `models/diffusion_models`. |
| `weight_dtype` | `COMBO` | Storage dtype (`default`, `fp8_e4m3fn`, `fp8_e4m3fn_fast`, `fp8_e5m2`, `fp16`, `bf16`, `fp32`). |
| `compute_dtype` | `COMBO` | Compute dtype (`default`, `fp16`, `bf16`, `fp32`). |
| `patch_cublaslinear` | `BOOLEAN` | Enable cuBLAS linear ops. |
| `sage_attention` | `COMBO` | SageAttention override mode. |
| `enable_fp16_accumulation` | `BOOLEAN` | Toggle CUDA matmul FP16 accumulation. |
| `extra_state_dict` | `STRING` | Optional path to an auxiliary state dict to merge. |
| `compute_device` | `COMBO` | Primary execution device for activations and resident layers (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Amount of model storage in GiB to offload onto `donor_device` (default `0.0` for automatic ComfyUI placement / DynamicVRAM; range `0.0` to `128.0`). |
| `donor_device` | `COMBO` | Device that stores offloaded layers (`cpu` by default, or another GPU such as `cuda:1`). |
| `expert_mode_allocations` | `STRING` | Optional byte/ratio allocation string (e.g. `cuda:0,6gb;cpu,*`) or `auto` with `cpu` donor for native DynamicVRAM. |
| `eject_models` | `BOOLEAN` | Evict inactive resident models before loading this split (default `False`). |
| `lora_mode` | `COMBO` | Adapter policy for fixed splits: `auto` (default), `merged`, `runtime`, or `native`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed KJNodes diffusion `ModelPatcher`. |

## DisTorch2 Distributed Layer Allocation

DisTorch2 splits cast-capable linear and convolutional layers across `compute_device` and one or more donor devices (`cpu` RAM or a secondary GPU) so weights exceed single-card VRAM without unloading the pipeline.

- **Standard slider**: Set `compute_device` (e.g. `cuda:0`), `donor_device` (`cpu` or `cuda:1`), and `virtual_vram_gb` (e.g. `4.0`) to offload that budget of model layers onto the donor.
- **Native DynamicVRAM default**: Leaving `virtual_vram_gb` at `0.0` with an empty `expert_mode_allocations` string (or setting `donor_device` to `cpu` and `expert_mode_allocations` to `auto`) delegates placement and `comfy-aimdo` DynamicVRAM completely to ComfyUI.
- **Expert allocations**: Specify exact byte or percentage splits across devices, such as `cuda:0,8gb;cpu,*` or `cuda:0,60%;cuda:1,40%`.
- **LoRA policies (`lora_mode`)**: `auto` (default) uses runtime hooks for quantized INT4/INT8 ConvRot and FP8 base weights while merging FP16/BF16; `merged` merges at load time; `runtime` evaluates adapters per forward pass; `native` follows ComfyUI static low-VRAM policy.
