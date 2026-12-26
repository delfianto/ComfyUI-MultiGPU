# LoadDA3ModelMultiGPU

Loads Depth Anything 3 geometry estimation models (`models/geometry_estimation`) with direct-call tensor routing.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_depth_anything_3`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | DA3 checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `DA3_MODEL` | `DA3_MODEL` | Routed Depth Anything 3 patcher. |
