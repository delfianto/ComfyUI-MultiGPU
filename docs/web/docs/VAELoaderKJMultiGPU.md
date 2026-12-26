# VAELoaderKJMultiGPU

Wraps `VAELoaderKJ` from `ComfyUI-KJNodes` (supporting standard VAEs, audio VAEs, and video TAEs such as `taehv` and `lighttaew2_2`), upgrading its binary `[main_device, cpu]` selector to all visible GPUs.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-KJNodes` (`src/providers/kjnodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae_name` | `COMBO` | VAE or Tiny AutoEncoder filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |
| `weight_dtype` | `COMBO` | VAE dtype (`bf16`, `fp16`, `fp32`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `VAE` | `VAE` | Routed `VAE` instance. |
