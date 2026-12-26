# UnetLoaderGGUFAdvancedDisTorchMultiGPU

Legacy v1 DisTorch wrapper for `UnetLoaderGGUFAdvanced` retained for saved-workflow compatibility. Use `UnetLoaderGGUFAdvancedDisTorch2MultiGPU` in new graphs.

- **Category**: `multigpu/legacy`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `unet_name` | `COMBO` | GGUF diffusion filename. |
| `dequant_dtype` | `COMBO` | Dequantization compute dtype (`default`, `target`, `float32`, `float16`, `bfloat16`). |
| `patch_dtype` | `COMBO` | LoRA patch calculation dtype. |
| `patch_on_device` | `BOOLEAN` | Apply LoRA patches directly on the target GPU instead of offload RAM. |
| `device` | `COMBO` | Target compute device (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Legacy virtual VRAM budget in GiB (`0.0` to `24.0`). |
| `use_other_vram` | `BOOLEAN` | Borrow VRAM from other visible GPUs before spilling to host RAM. |
| `expert_mode_allocations` | `STRING` | Optional expert allocation string. Prefer `*DisTorch2MultiGPU` in new workflows. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed `GGUFModelPatcher`. |
