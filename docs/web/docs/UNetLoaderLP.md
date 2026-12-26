# UNetLoaderLP

Loads a diffusion model from `models/diffusion_models` (`unet`) with `_distorch_high_precision_loras = False` to minimize host RAM footprint for CPU-offloaded LoRA patches.

- **Category**: `loaders`
- **Upstream / source**: ComfyUI core `UNETLoader` (`src/loaders/core_nodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `unet_name` | `COMBO` | Diffusion checkpoint filename from `models/diffusion_models` or `models/unet`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Loaded `ModelPatcher` flagged for low-precision LoRA CPU storage. |
