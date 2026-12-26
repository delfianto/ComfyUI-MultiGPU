# DualCLIPLoaderMultiGPU

Loads paired text encoders (e.g. CLIP-L + T5-XXL or CLIP-L +CLIP-G) with unified device placement.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `DualCLIPLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name1` | `COMBO` | First encoder filename. |
| `clip_name2` | `COMBO` | Second encoder filename. |
| `type` | `COMBO` | Dual-encoder architecture type. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed dual `CLIP` encoder. |
