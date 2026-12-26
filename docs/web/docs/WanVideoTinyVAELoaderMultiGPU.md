# WanVideoTinyVAELoaderMultiGPU

Loads a `WanVideoWrapper` Tiny AutoEncoder (`TAEW`) paired with a `load_device` handle.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Tiny VAE filename. |
| `load_device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `vae` | `WANVAE` | Loaded Tiny Wan VAE. |
| `load_device` | `MULTIGPUDEVICE` | Selected device. |
