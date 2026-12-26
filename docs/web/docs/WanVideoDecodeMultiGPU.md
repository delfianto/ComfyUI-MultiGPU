# WanVideoDecodeMultiGPU

Decodes Wan video latents into RGB frames on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae` | `WANVAE` | Wan VAE. |
| `load_device` | `COMBO` | Execution device. |
| `samples` | `LATENT` | Latent video tensor. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `images` | `IMAGE` | Decoded video frames. |
