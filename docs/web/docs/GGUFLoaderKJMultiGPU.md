# GGUFLoaderKJMultiGPU

Wraps V3 `GGUFLoaderKJ` from `ComfyUI-KJNodes` (GGUF + optional extra VACE/LTX-2 connector merge and attention override) with GPU selection and DisTorch2 splitting.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-KJNodes` (`src/providers/kjnodes.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Primary `.gguf` diffusion model. |
| `extra_model_name` | `COMBO` | Optional secondary `.gguf` or connector model (`none` by default). |
| `dequant_dtype` | `COMBO` | Dequantization dtype. |
| `patch_dtype` | `COMBO` | LoRA patch dtype. |
| `patch_on_device` | `BOOLEAN` | Apply patches on GPU. |
| `enable_fp16_accumulation` | `BOOLEAN` | Toggle CUDA FP16 accumulation. |
| `attention_override` | `COMBO` | Attention backend (`none`, `sdpa`, `sageattn`, `xformers`, `flashattn`). |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed `GGUFModelPatcher`. |
