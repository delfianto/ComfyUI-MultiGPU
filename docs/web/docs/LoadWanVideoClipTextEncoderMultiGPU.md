# LoadWanVideoClipTextEncoderMultiGPU

Loads the CLIP Vision / text encoder for `WanVideoWrapper` paired with `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Encoder filename. |
| `precision` | `COMBO` | Precision. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `wan_clip_vision` | `CLIP_VISION` | Loaded encoder. |
| `load_device` | `MULTIGPUDEVICE` | Selected device. |
