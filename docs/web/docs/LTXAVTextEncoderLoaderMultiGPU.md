# LTXAVTextEncoderLoaderMultiGPU

Loads LTX-2 / 2.5 audio-video Gemma text encoders and projection weights via V3 normalization.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_lt_audio`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `text_encoder` | `COMBO` | Text encoder filename from `models/text_encoders`. |
| `ckpt_name` | `COMBO` | LTX checkpoint supplying projection weights. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed LTXAV text encoder. |
