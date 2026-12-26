# CLIPVisionLoaderMultiGPU

Loads standalone CLIP Vision encoders (`models/clip_vision`) with automatic CPU float32 promotion when placed on `cpu`.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `CLIPVisionLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name` | `COMBO` | CLIP Vision checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP_VISION` | `CLIP_VISION` | Routed `CLIPVisionModel` wrapper. |
