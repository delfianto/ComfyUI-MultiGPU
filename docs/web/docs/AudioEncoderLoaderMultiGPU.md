# AudioEncoderLoaderMultiGPU

Loads native audio feature encoders (`models/audio_encoders`) with guarded `encode_audio` / `generate_abc` device scopes.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_audio_encoder`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `audio_encoder_name` | `COMBO` | Audio encoder filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `AUDIO_ENCODER` | `AUDIO_ENCODER` | Routed audio encoder. |
