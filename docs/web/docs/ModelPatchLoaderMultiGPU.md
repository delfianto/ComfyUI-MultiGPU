# ModelPatchLoaderMultiGPU

Loads block-wise ControlNet, DiffSynth, FunControl, SUPIR, or Z-Image model patches (`models/model_patches`).

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_model_patch`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `name` | `COMBO` | Model patch filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL_PATCH` | `MODEL_PATCH` | Routed model patch patcher. |
