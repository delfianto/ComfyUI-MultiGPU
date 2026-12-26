# LTXVLoaderMultiGPU

Legacy `ComfyUI-LTXVideo` unified checkpoint loader with `device` selection. Prefer native ComfyUI 0.50 `UNETLoaderDisTorch2MultiGPU` + `LTXAVTextEncoderLoaderMultiGPU` for LTX-2 / 2.5.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-LTXVideo` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | LTXV checkpoint. |
| `dtype` | `COMBO` | `bfloat16` or `float32`. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `model` | `MODEL` | LTXV model. |
| `vae` | `VAE` | LTXV VAE. |
