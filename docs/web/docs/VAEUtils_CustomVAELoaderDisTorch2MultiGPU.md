# VAEUtils_CustomVAELoaderDisTorch2MultiGPU

Wraps `ComfyUI-VAE-Utils` custom VAE loader (FP32 override, packed 3D Wan upscale VAE patching, and `disable_offload` pinning) while synchronizing `offload_device` with the selected GPU. Includes DisTorch2 distributed layer sharding across compute and donor devices.

- **Category**: `multigpu/distorch_2`
- **Upstream / source**: `ComfyUI-VAE-Utils` (`src/providers/vae_utils.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae_name` | `COMBO` | VAE checkpoint from `models/vae`. |
| `disable_offload` | `BOOLEAN` | Keep VAE pinned on `load_device` across runs (synced to selected GPU unless DisTorch2 split is active). |
| `precision` | `COMBO` | `auto` or `fp32`. |
| `compute_device` | `COMBO` | Primary execution device for activations and resident layers (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Amount of model storage in GiB to offload onto `donor_device` (default `0.0` for automatic ComfyUI placement / DynamicVRAM; range `0.0` to `128.0`). |
| `donor_device` | `COMBO` | Device that stores offloaded layers (`cpu` by default, or another GPU such as `cuda:1`). |
| `expert_mode_allocations` | `STRING` | Optional byte/ratio allocation string (e.g. `cuda:0,6gb;cpu,*`) or `auto` with `cpu` donor for native DynamicVRAM. |
| `eject_models` | `BOOLEAN` | Evict inactive resident models before loading this split (default `False`). |
| `lora_mode` | `COMBO` | Adapter policy for fixed splits: `auto` (default), `merged`, `runtime`, or `native`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `VAE` | `VAE` | Routed and offload-synced `VAE` codec. |

## DisTorch2 Distributed Layer Allocation

DisTorch2 splits cast-capable linear and convolutional layers across `compute_device` and one or more donor devices (`cpu` RAM or a secondary GPU) so weights exceed single-card VRAM without unloading the pipeline.

- **Standard slider**: Set `compute_device` (e.g. `cuda:0`), `donor_device` (`cpu` or `cuda:1`), and `virtual_vram_gb` (e.g. `4.0`) to offload that budget of model layers onto the donor.
- **Native DynamicVRAM default**: Leaving `virtual_vram_gb` at `0.0` with an empty `expert_mode_allocations` string (or setting `donor_device` to `cpu` and `expert_mode_allocations` to `auto`) delegates placement and `comfy-aimdo` DynamicVRAM completely to ComfyUI.
- **Expert allocations**: Specify exact byte or percentage splits across devices, such as `cuda:0,8gb;cpu,*` or `cuda:0,60%;cuda:1,40%`.
- **LoRA policies (`lora_mode`)**: `auto` (default) uses runtime hooks for quantized INT4/INT8 ConvRot and FP8 base weights while merging FP16/BF16; `merged` merges at load time; `runtime` evaluates adapters per forward pass; `native` follows ComfyUI static low-VRAM policy.
