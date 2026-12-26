# WanVideoClipVisionEncodeMultiGPU

Encodes reference images with CLIP Vision for `WanVideoWrapper` on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_vision` | `CLIP_VISION` | CLIP Vision model. |
| `load_device` | `COMBO` | Execution device. |
| `image_1` | `IMAGE` | Primary reference image. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `image_embeds` | `WANVIDIMAGE_CLIPEMBEDS` | CLIP Vision embeddings. |
