# CLIPLoaderGGUFMultiGPU

Loads single GGUF or safetensors text encoders via `ComfyUI-GGUF`.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name` | `COMBO` | Encoder filename from `models/text_encoders` / `models/clip`. |
| `type` | `COMBO` | Encoder architecture family. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed GGUF `CLIP` encoder. |
