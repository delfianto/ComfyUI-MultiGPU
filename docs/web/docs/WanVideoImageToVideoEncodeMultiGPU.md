# WanVideoImageToVideoEncodeMultiGPU

Builds Wan image-to-video latent conditioning on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `width` | `INT` | Frame width. |
| `height` | `INT` | Frame height. |
| `num_frames` | `INT` | Frame count. |
| `vae` | `WANVAE` | Optional Wan VAE. |
| `load_device` | `COMBO` | Execution device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `image_embeds` | `WANVIDIMAGE_EMBEDS` | Encoded I2V conditioning. |
