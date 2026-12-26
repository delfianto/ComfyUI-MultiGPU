# UpscaleModelLoaderMultiGPU

Loads Spandrel pixel super-resolution models (`models/upscale_models`, ESRGAN/HAT/SwinIR/DAT) onto a specific GPU or CPU.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_upscale_model`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Upscale model filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `UPSCALE_MODEL` | `UPSCALE_MODEL` | Placed Spandrel descriptor. |
