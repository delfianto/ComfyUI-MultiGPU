# TripleCLIPLoaderMultiGPU

Loads three text encoders simultaneously (SD3 / SD3.5 CLIP-L + CLIP-G + T5-XXL).

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_sd3`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name1` | `COMBO` | First encoder. |
| `clip_name2` | `COMBO` | Second encoder. |
| `clip_name3` | `COMBO` | Third encoder. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed triple `CLIP` encoder. |
