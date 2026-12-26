# DualCLIPLoaderGGUFMultiGPU

Loads paired GGUF/safetensors text encoders via `ComfyUI-GGUF`.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name1` | `COMBO` | First encoder. |
| `clip_name2` | `COMBO` | Second encoder. |
| `type` | `COMBO` | Dual-encoder type. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed dual GGUF `CLIP` encoder. |
