# WanVideoTextEncodeCachedMultiGPU

Loads and encodes UMT5 prompts with disk/memory caching on `load_device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | UMT5 filename. |
| `precision` | `COMBO` | Precision. |
| `positive_prompt` | `STRING` | Positive prompt. |
| `negative_prompt` | `STRING` | Negative prompt. |
| `load_device` | `COMBO` | Execution device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `text_embeds` | `WANVIDEOTEXTEMBEDS` | Positive/negative embeddings. |
| `negative_text_embeds` | `WANVIDEOTEXTEMBEDS` | Negative embeddings. |
| `positive_prompt` | `STRING` | Resolved prompt text. |
