# MMAudioFeatureUtilsLoaderMultiGPU

Loads `ComfyUI-MMAudio` VAE, Synchformer, CLIP, and optional BigVGAN vocoder onto `device`.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-MMAudio` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `vae_model` | `COMBO` | MMAudio VAE. |
| `synchformer_model` | `COMBO` | Synchformer weights. |
| `clip_model` | `COMBO` | MMAudio CLIP weights. |
| `mode` | `COMBO` | `16k` or `44k`. |
| `precision` | `COMBO` | Precision. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `mmaudio_featureutils` | `MMAUDIO_FEATUREUTILS` | Placed feature utilities bundle. |
