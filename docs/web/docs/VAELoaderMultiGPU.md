# VAELoaderMultiGPU

Loads image, 3D video, or audio autoencoders from `models/vae` with guarded encode/decode/tiled device contexts.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `VAELoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae_name` | `COMBO` | VAE filename or `taesd` approximation. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `VAE` | `VAE` | Routed `VAE` instance. |
