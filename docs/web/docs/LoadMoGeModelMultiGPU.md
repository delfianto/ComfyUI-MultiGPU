# LoadMoGeModelMultiGPU

Loads MoGe monocular 3D geometry models (`models/geometry_estimation`) with guarded `infer` execution.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_moge`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | MoGe checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MOGE_MODEL` | `MOGE_MODEL` | Routed MoGe wrapper. |
