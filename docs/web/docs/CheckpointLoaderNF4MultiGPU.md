# CheckpointLoaderNF4MultiGPU

Loads bitsandbytes NF4 checkpoints with MultiGPU `device` routing.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI_bitsandbytes_NF4` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | NF4 checkpoint filename. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | NF4 model. |
| `CLIP` | `CLIP` | CLIP encoder. |
| `VAE` | `VAE` | VAE. |
