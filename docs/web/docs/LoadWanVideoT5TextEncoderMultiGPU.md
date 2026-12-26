# LoadWanVideoT5TextEncoderMultiGPU

Loads the UMT5 text encoder for `WanVideoWrapper` paired with a `load_device` handle.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | UMT5 checkpoint filename. |
| `precision` | `COMBO` | Encoder precision. |
| `device` | `COMBO` | Target encoder device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `wan_t5_model` | `WANTEXTENCODER` | Loaded UMT5 encoder. |
| `load_device` | `MULTIGPUDEVICE` | Selected device. |
