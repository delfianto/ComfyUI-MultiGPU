# VAEUtils_CustomVAELoaderMultiGPU

Wraps `ComfyUI-VAE-Utils` custom VAE loader (FP32 override, packed 3D Wan upscale VAE patching, and `disable_offload` pinning) while synchronizing `offload_device` with the selected GPU.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-VAE-Utils` (`src/providers/vae_utils.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae_name` | `COMBO` | VAE checkpoint from `models/vae`. |
| `disable_offload` | `BOOLEAN` | Keep VAE pinned on `load_device` across runs (synced to selected GPU unless DisTorch2 split is active). |
| `precision` | `COMBO` | `auto` or `fp32`. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `VAE` | `VAE` | Routed and offload-synced `VAE` codec. |
