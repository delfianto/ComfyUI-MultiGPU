# WanVideoVAELoaderMultiGPU

Loads a `WanVideoWrapper` 3D VAE paired with a `load_device` handle.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Wan VAE filename. |
| `load_device` | `COMBO` | Target device for VAE encode/decode. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `vae` | `WANVAE` | Loaded Wan VAE. |
| `load_device` | `MULTIGPUDEVICE` | Selected VAE device. |
