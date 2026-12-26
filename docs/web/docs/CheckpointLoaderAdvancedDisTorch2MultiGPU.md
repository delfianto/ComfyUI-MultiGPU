# CheckpointLoaderAdvancedDisTorch2MultiGPU

Loads a unified checkpoint via native ComfyUI detection while applying independent DisTorch2 donor splits to `MODEL` and `CLIP` and independent placement to `VAE`.

- **Category**: `multigpu/distorch_2`
- **Upstream / source**: ComfyUI core `comfy.sd` (`src/loaders/checkpoints.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | Checkpoint filename from `models/checkpoints`. |
| `unet_compute_device` | `COMBO` | Compute device for diffusion `MODEL`. |
| `unet_virtual_vram_gb` | `FLOAT` | Virtual VRAM budget in GiB for `MODEL` (default `0.0` for automatic placement). |
| `unet_donor_device` | `COMBO` | Donor device for offloaded `MODEL` layers (default `cpu`). |
| `clip_compute_device` | `COMBO` | Compute device for `CLIP` (default `cpu`). |
| `clip_virtual_vram_gb` | `FLOAT` | Virtual VRAM budget in GiB for `CLIP` (default `0.0` for automatic placement). |
| `clip_donor_device` | `COMBO` | Donor device for offloaded `CLIP` layers (default `cpu`). |
| `vae_device` | `COMBO` | Execution device for `VAE`. |
| `unet_expert_mode_allocations` | `STRING` | Optional expert allocation string or `auto` for `MODEL`. |
| `clip_expert_mode_allocations` | `STRING` | Optional expert allocation string or `auto` for `CLIP`. |
| `high_precision_loras` | `BOOLEAN` | Keep FP32 intermediate precision during LoRA weight math (default `True`). |
| `eject_models` | `BOOLEAN` | Evict inactive models before loading fixed splits (default `False`). |
| `lora_mode` | `COMBO` | LoRA policy (`auto` default, `merged`, `runtime`, `native`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Distributed diffusion `ModelPatcher`. |
| `CLIP` | `CLIP` | Distributed or placed `CLIP` encoder. |
| `VAE` | `VAE` | Placed `VAE` codec. |

## DisTorch2 Distributed Layer Allocation

DisTorch2 splits cast-capable linear and convolutional layers across `compute_device` and one or more donor devices (`cpu` RAM or a secondary GPU) so weights exceed single-card VRAM without unloading the pipeline.

- **Standard slider**: Set `compute_device` (e.g. `cuda:0`), `donor_device` (`cpu` or `cuda:1`), and `virtual_vram_gb` (e.g. `4.0`) to offload that budget of model layers onto the donor.
- **Native DynamicVRAM default**: Leaving `virtual_vram_gb` at `0.0` with an empty `expert_mode_allocations` string (or setting `donor_device` to `cpu` and `expert_mode_allocations` to `auto`) delegates placement and `comfy-aimdo` DynamicVRAM completely to ComfyUI.
- **Expert allocations**: Specify exact byte or percentage splits across devices, such as `cuda:0,8gb;cpu,*` or `cuda:0,60%;cuda:1,40%`.
- **LoRA policies (`lora_mode`)**: `auto` (default) uses runtime hooks for quantized INT4/INT8 ConvRot and FP8 base weights while merging FP16/BF16; `merged` merges at load time; `runtime` evaluates adapters per forward pass; `native` follows ComfyUI static low-VRAM policy.
