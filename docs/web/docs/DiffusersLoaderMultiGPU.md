# DiffusersLoaderMultiGPU

Loads local HuggingFace Diffusers directory checkpoints (`models/diffusers`).

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `DiffusersLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_path` | `COMBO` | Diffusers folder path. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Diffusion model. |
| `CLIP` | `CLIP` | Text encoder. |
| `VAE` | `VAE` | VAE. |
