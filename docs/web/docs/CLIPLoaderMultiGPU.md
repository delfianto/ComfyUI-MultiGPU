# CLIPLoaderMultiGPU

Loads single text/VLM encoders (`models/text_encoders` / `models/clip`) across SD, Flux, Wan, Qwen Image, MOSS Image, Krea2, Fibo2, MiniMax, LTXV, and Ideogram.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `CLIPLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name` | `COMBO` | Text encoder filename. |
| `type` | `COMBO` | Architecture tokenizer/encoder family. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed `CLIP` text encoder. |
