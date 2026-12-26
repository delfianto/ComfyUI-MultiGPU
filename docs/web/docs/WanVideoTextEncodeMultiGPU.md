# WanVideoTextEncodeMultiGPU

Encodes positive and negative prompts with UMT5 on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `positive_prompt` | `STRING` | Positive prompt. |
| `negative_prompt` | `STRING` | Negative prompt. |
| `t5` | `WANTEXTENCODER` | UMT5 encoder. |
| `load_device` | `COMBO` | Execution device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `text_embeds` | `WANVIDEOTEXTEMBEDS` | Encoded prompt embeddings. |
