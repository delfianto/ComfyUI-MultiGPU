# WanVideoTextEncodeSingleMultiGPU

Encodes a single prompt string with UMT5 on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `prompt` | `STRING` | Prompt text. |
| `t5` | `WANTEXTENCODER` | UMT5 encoder. |
| `load_device` | `COMBO` | Execution device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `text_embeds` | `WANVIDEOTEXTEMBEDS` | Encoded single-prompt embeddings. |
