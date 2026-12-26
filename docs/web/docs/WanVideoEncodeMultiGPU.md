# WanVideoEncodeMultiGPU

Encodes video frames into Wan latents on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae` | `WANVAE` | Wan VAE. |
| `load_device` | `COMBO` | Execution device. |
| `image` | `IMAGE` | Source frames. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `samples` | `LATENT` | Encoded video latents. |
