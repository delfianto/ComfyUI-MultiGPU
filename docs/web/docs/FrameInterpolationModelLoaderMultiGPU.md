# FrameInterpolationModelLoaderMultiGPU

Loads native RIFE `IFNet` video frame interpolation models (`models/frame_interpolation`) onto a specific GPU or CPU.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_frame_interpolation`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Frame interpolation checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `INTERP_MODEL` | `INTERP_MODEL` | Placed RIFE interpolation model. |
