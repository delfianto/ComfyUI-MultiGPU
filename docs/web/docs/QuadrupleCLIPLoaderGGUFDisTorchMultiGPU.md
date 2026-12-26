# QuadrupleCLIPLoaderGGUFDisTorchMultiGPU

Legacy v1 DisTorch wrapper for `QuadrupleCLIPLoaderGGUF` retained for saved-workflow compatibility. Use `QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU` in new graphs.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name1` | `COMBO` | Encoder 1. |
| `clip_name2` | `COMBO` | Encoder 2. |
| `clip_name3` | `COMBO` | Encoder 3. |
| `clip_name4` | `COMBO` | Encoder 4. |
| `device` | `COMBO` | Target compute device (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Legacy virtual VRAM budget in GiB (`0.0` to `24.0`). |
| `use_other_vram` | `BOOLEAN` | Borrow VRAM from other visible GPUs before spilling to host RAM. |
| `expert_mode_allocations` | `STRING` | Optional expert allocation string. Prefer `*DisTorch2MultiGPU` in new workflows. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed quadruple GGUF `CLIP` encoder. |
