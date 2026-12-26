# ImageOnlyCheckpointLoaderMultiGPU

Loads image-to-video / SVD checkpoints returning `(MODEL, CLIP_VISION, VAE)`.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_video_model`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | Video checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Video diffusion model. |
| `CLIP_VISION` | `CLIP_VISION` | Embedded vision encoder. |
| `VAE` | `VAE` | Video/image VAE. |
