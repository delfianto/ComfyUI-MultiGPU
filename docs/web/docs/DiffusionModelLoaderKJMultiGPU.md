# DiffusionModelLoaderKJMultiGPU

Wraps `ComfyUI-KJNodes` `DiffusionModelLoaderKJ` (weight/compute dtype overrides, cuBLAS linear, SageAttention, and extra VACE/connector state-dict merging) with MultiGPU placement.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-KJNodes` (`src/providers/kjnodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Diffusion model from `models/diffusion_models`. |
| `weight_dtype` | `COMBO` | Storage dtype (`default`, `fp8_e4m3fn`, `fp8_e4m3fn_fast`, `fp8_e5m2`, `fp16`, `bf16`, `fp32`). |
| `compute_dtype` | `COMBO` | Compute dtype (`default`, `fp16`, `bf16`, `fp32`). |
| `patch_cublaslinear` | `BOOLEAN` | Enable cuBLAS linear ops. |
| `sage_attention` | `COMBO` | SageAttention override mode. |
| `enable_fp16_accumulation` | `BOOLEAN` | Toggle CUDA matmul FP16 accumulation. |
| `extra_state_dict` | `STRING` | Optional path to an auxiliary state dict to merge. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed KJNodes diffusion `ModelPatcher`. |
