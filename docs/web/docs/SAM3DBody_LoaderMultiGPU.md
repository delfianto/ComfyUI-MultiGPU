# SAM3DBody_LoaderMultiGPU

Loads SAM 3D human body mesh/pose reconstruction models (`models/detection`) with direct-call tensor translation.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_sam3d_body`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_file` | `COMBO` | SAM3D Body checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `SAM3D_BODY_MODEL` | `SAM3D_BODY_MODEL` | Routed SAM3D Body patcher. |
