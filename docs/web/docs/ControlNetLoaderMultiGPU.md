# ControlNetLoaderMultiGPU

Loads ControlNet weights (`models/controlnet`) onto a target device.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `ControlNetLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `control_net_name` | `COMBO` | ControlNet filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CONTROL_NET` | `CONTROL_NET` | Placed ControlNet adapter. |
