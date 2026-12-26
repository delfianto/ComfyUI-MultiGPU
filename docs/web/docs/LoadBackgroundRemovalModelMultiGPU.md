# LoadBackgroundRemovalModelMultiGPU

Loads native background-removal segmentation models (`models/background_removal`).

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_bg_removal`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Background-removal model filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `BG_REMOVAL_MODEL` | `BG_REMOVAL_MODEL` | Routed segmentation model. |
