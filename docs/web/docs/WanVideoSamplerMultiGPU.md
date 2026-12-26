# WanVideoSamplerMultiGPU

Runs `WanVideoSampler` with scoped module-local `compute_device` and `swap_device` overrides.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `WANVIDEOMODEL` | WanVideo model. |
| `compute_device` | `COMBO` | Target compute GPU. |
| `image_embeds` | `WANVIDIMAGE_EMBEDS` | Conditioning image/latent embeddings. |
| `steps` | `INT` | Sampling step count. |
| `cfg` | `FLOAT` | Classifier-free guidance scale. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `samples` | `LATENT` | Sampled video latents. |
| `denoised_samples` | `LATENT` | Denoised latent output. |
