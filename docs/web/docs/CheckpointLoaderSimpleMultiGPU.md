# CheckpointLoaderSimpleMultiGPU

Loads standard single-file checkpoints (`models/checkpoints`) onto a chosen target device.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `CheckpointLoaderSimple`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | Checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Diffusion model. |
| `CLIP` | `CLIP` | Text encoder. |
| `VAE` | `VAE` | Autoencoder. |
