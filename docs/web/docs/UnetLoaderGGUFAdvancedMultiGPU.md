# UnetLoaderGGUFAdvancedMultiGPU

Loads GGUF diffusion models with explicit dequantization, LoRA patch dtype, and on-device patching controls.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `unet_name` | `COMBO` | GGUF diffusion filename. |
| `dequant_dtype` | `COMBO` | Dequantization compute dtype (`default`, `target`, `float32`, `float16`, `bfloat16`). |
| `patch_dtype` | `COMBO` | LoRA patch calculation dtype. |
| `patch_on_device` | `BOOLEAN` | Apply LoRA patches directly on the target GPU instead of offload RAM. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed `GGUFModelPatcher`. |
