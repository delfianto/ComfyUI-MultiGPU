# WanVideoVACEEncodeMultiGPU

Encodes Wan VACE reference/control frames and masks on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae` | `WANVAE` | Wan VAE. |
| `load_device` | `COMBO` | Execution device. |
| `width` | `INT` | Frame width. |
| `height` | `INT` | Frame height. |
| `num_frames` | `INT` | Frame count. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `vace_embeds` | `WANVIDIMAGE_EMBEDS` | Encoded VACE embeddings. |
