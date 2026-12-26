# CheckpointLoaderAdvancedMultiGPU

Loads a unified checkpoint through `comfy.sd.load_checkpoint_guess_config` while placing `MODEL`, `CLIP`, and `VAE` onto independent target devices.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `comfy.sd` (`src/loaders/checkpoints.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | Checkpoint filename from `models/checkpoints`. |
| `unet_device` | `COMBO` | Target device for the diffusion `MODEL`. |
| `clip_device` | `COMBO` | Target device for the `CLIP` text encoder. |
| `vae_device` | `COMBO` | Target device for the `VAE` encoder/decoder. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Diffusion `ModelPatcher` routed to `unet_device`. |
| `CLIP` | `CLIP` | Text encoder routed to `clip_device`. |
| `VAE` | `VAE` | Autoencoder routed to `vae_device`. |
