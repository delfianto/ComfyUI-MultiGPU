# AUSBOSS_NODES_FlashVSRUpscaleMultiGPU

Runs the fused 1.3B Wan 2.1 FlashVSR video super-resolution node (`ausboss-nodes`) on a chosen GPU or CPU (`float32` fallback on CPU) without evicting models on another GPU.

- **Category**: `multigpu/ausboss`
- **Upstream / source**: `ausboss-nodes` (`src/providers/ausboss.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `frames` | `IMAGE` | Input video frame batch (`BHWC`). |
| `model` | `COMBO` | FlashVSR checkpoint from `models/diffusion_models`. |
| `scale` | `FLOAT` | Spatial upscale factor (`1.0` to `4.0`). |
| `color_match` | `BOOLEAN` | Preserve source frame color statistics. |
| `vae` | `VAE` | Optional Wan 2.1 VAE for full-decoder output. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `frames` | `IMAGE` | Upscaled video frame batch (`BHWC`). |
