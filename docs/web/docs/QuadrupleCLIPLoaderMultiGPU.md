# QuadrupleCLIPLoaderMultiGPU

Loads four text encoders simultaneously (HiDream multi-encoder pipelines).

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_hidream`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name1` | `COMBO` | Encoder 1. |
| `clip_name2` | `COMBO` | Encoder 2. |
| `clip_name3` | `COMBO` | Encoder 3. |
| `clip_name4` | `COMBO` | Encoder 4. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed quadruple `CLIP` encoder. |
