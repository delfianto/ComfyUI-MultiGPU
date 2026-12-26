# DeviceSelectorMultiGPU

Outputs a reusable `MULTIGPUDEVICE` selection so multiple MultiGPU loaders and codecs can share one central device switch.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI-MultiGPU utility (`src/loaders/core_nodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `device` | `COMBO` | Selected device identifier (`cpu`, `cuda:0`, `cuda:1`, ...). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `device` | `MULTIGPUDEVICE` | Device handle wireable into MultiGPU loader device inputs. |
