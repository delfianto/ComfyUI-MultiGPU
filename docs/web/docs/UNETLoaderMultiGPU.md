# UNETLoaderMultiGPU

Loads standalone diffusion models (`models/diffusion_models`) including FP16, BF16, FP8, and INT4/INT8 ConvRot safetensors.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI core `UNETLoader`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `unet_name` | `COMBO` | Diffusion model filename. |
| `weight_dtype` | `COMBO` | Weight precision policy (`default`, `fp8_e4m3fn`, `fp8_e4m3fn_fast`, `fp8_e5m2`). |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed diffusion `ModelPatcher`. |
