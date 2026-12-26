# WanVideoModelLoaderMultiGPU

Loads `WanVideoWrapper` transformer checkpoints onto `compute_device` (preserving legacy `vace_model` -> `extra_model` aliasing).

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | WanVideo diffusion checkpoint. |
| `base_precision` | `COMBO` | Base model precision. |
| `quantization` | `COMBO` | Provider quantization mode. |
| `load_device` | `COMBO` | `main_device` or `offload_device`. |
| `compute_device` | `COMBO` | Target MultiGPU execution device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `model` | `WANVIDEOMODEL` | Loaded WanVideo model. |
| `compute_device` | `MULTIGPUDEVICE` | Selected compute device handle. |
