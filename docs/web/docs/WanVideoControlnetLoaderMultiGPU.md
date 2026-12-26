# WanVideoControlnetLoaderMultiGPU

Loads a `WanVideoWrapper` ControlNet model onto `device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | ControlNet checkpoint. |
| `base_precision` | `COMBO` | Precision. |
| `quantization` | `COMBO` | Quantization. |
| `load_device` | `COMBO` | Provider slot. |
| `device` | `COMBO` | Target MultiGPU device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `controlnet` | `WANVIDEOCONTROLNET` | Loaded Wan ControlNet. |
