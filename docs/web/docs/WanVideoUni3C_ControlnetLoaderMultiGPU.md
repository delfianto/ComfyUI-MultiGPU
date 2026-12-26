# WanVideoUni3C_ControlnetLoaderMultiGPU

Loads a `WanVideoWrapper` Uni3C 3D ControlNet onto `device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | Uni3C checkpoint. |
| `base_precision` | `COMBO` | Precision. |
| `quantization` | `COMBO` | Quantization. |
| `load_device` | `COMBO` | Provider slot. |
| `device` | `COMBO` | Target MultiGPU device. |
| `attention_mode` | `COMBO` | Attention backend. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `controlnet` | `WANVIDEOCONTROLNET` | Loaded Uni3C ControlNet. |
