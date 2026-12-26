# DiffControlNetLoaderMultiGPU

Loads model-dependent DiffControlNet weights (`models/controlnet`).

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `DiffControlNetLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `MODEL` | Base diffusion model. |
| `control_net_name` | `COMBO` | DiffControlNet filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CONTROL_NET` | `CONTROL_NET` | Placed DiffControlNet adapter. |
