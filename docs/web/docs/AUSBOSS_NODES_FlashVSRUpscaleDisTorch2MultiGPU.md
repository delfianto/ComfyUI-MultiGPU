# AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU

Runs FlashVSR 1.3B video super-resolution (`ausboss-nodes`) with DisTorch2 layer sharding across `compute_device` and `donor_device`.

- **Category**: `multigpu/distorch_2`
- **Upstream / source**: `ausboss-nodes` (`src/providers/ausboss.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `frames` | `IMAGE` | Input video frame batch (`BHWC`). |
| `model` | `COMBO` | FlashVSR checkpoint from `models/diffusion_models`. |
| `scale` | `FLOAT` | Spatial upscale factor (`1.0` to `4.0`). |
| `color_match` | `BOOLEAN` | Preserve source frame color statistics. |
| `vae` | `VAE` | Optional Wan 2.1 VAE. |
| `compute_device` | `COMBO` | Primary compute GPU (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Donor budget in GiB (default `0.0` for automatic placement). |
| `donor_device` | `COMBO` | Donor storage device (default `cpu`). |
| `expert_mode_allocations` | `STRING` | Optional DisTorch2 allocation string. |
| `eject_models` | `BOOLEAN` | Evict inactive models before loading split (default `False`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `frames` | `IMAGE` | Upscaled video frame batch (`BHWC`). |

## DisTorch2 Distributed Layer Allocation

DisTorch2 splits cast-capable linear and convolutional layers across `compute_device` and one or more donor devices (`cpu` RAM or a secondary GPU) so weights exceed single-card VRAM without unloading the pipeline.

- **Standard slider**: Set `compute_device` (e.g. `cuda:0`), `donor_device` (`cpu` or `cuda:1`), and `virtual_vram_gb` (e.g. `4.0`) to offload that budget of model layers onto the donor.
- **Native DynamicVRAM default**: Leaving `virtual_vram_gb` at `0.0` with an empty `expert_mode_allocations` string (or setting `donor_device` to `cpu` and `expert_mode_allocations` to `auto`) delegates placement and `comfy-aimdo` DynamicVRAM completely to ComfyUI.
- **Expert allocations**: Specify exact byte or percentage splits across devices, such as `cuda:0,8gb;cpu,*` or `cuda:0,60%;cuda:1,40%`.
- **LoRA policies (`lora_mode`)**: `auto` (default) uses runtime hooks for quantized INT4/INT8 ConvRot and FP8 base weights while merging FP16/BF16; `merged` merges at load time; `runtime` evaluates adapters per forward pass; `native` follows ComfyUI static low-VRAM policy.
