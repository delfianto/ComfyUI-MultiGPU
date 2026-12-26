# CheckpointLoaderKJMultiGPU

Wraps `CheckpointLoaderKJ` (`ComfyUI-KJNodes`) and routes `MODEL`, `CLIP`, and `VAE` together to `device` by default, with optional independent `clip_device` and `vae_device` overrides.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-KJNodes` (`src/providers/kjnodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | Checkpoint filename from `models/checkpoints`. |
| `weight_dtype` | `COMBO` | Weight precision override. |
| `compute_dtype` | `COMBO` | Compute dtype override. |
| `patch_cublaslinear` | `BOOLEAN` | Enable cuBLAS linear ops. |
| `sage_attention` | `COMBO` | SageAttention backend selection. |
| `enable_fp16_accumulation` | `BOOLEAN` | Toggle FP16 matmul accumulation. |
| `device` | `COMBO` | Primary target device for `MODEL` (and default for `CLIP`/`VAE`). |
| `clip_device` | `COMBO` | `same as model` (default) or an explicit device (`cpu`, `cuda:0`, `cuda:1`). |
| `vae_device` | `COMBO` | `same as model` (default) or an explicit device (`cpu`, `cuda:0`, `cuda:1`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed diffusion `ModelPatcher`. |
| `CLIP` | `CLIP` | Routed `CLIP` encoder. |
| `VAE` | `VAE` | Routed `VAE` codec. |
