# LatentUpscaleModelLoaderMultiGPU

Loads latent super-resolution models (`models/latent_upscale_models`) with automatic direct-call tensor translation.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_hunyuan`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Latent upscaler filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `LATENT_UPSCALE_MODEL` | `LATENT_UPSCALE_MODEL` | Routed latent upscaler. |
