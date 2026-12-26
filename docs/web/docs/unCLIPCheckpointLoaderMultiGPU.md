# unCLIPCheckpointLoaderMultiGPU

Loads unCLIP checkpoints returning `(MODEL, CLIP, VAE, CLIP_VISION)`.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `unCLIPCheckpointLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | unCLIP checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Diffusion model. |
| `CLIP` | `CLIP` | Text encoder. |
| `VAE` | `VAE` | VAE. |
| `CLIP_VISION` | `CLIP_VISION` | Vision encoder. |
