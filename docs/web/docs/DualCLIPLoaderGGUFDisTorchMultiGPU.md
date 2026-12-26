# DualCLIPLoaderGGUFDisTorchMultiGPU

Legacy v1 DisTorch wrapper for `DualCLIPLoaderGGUF` retained for saved-workflow compatibility. Use `DualCLIPLoaderGGUFDisTorch2MultiGPU` in new graphs.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name1` | `COMBO` | First encoder. |
| `clip_name2` | `COMBO` | Second encoder. |
| `type` | `COMBO` | Dual-encoder type. |
| `device` | `COMBO` | Target compute device (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Legacy virtual VRAM budget in GiB (`0.0` to `24.0`). |
| `use_other_vram` | `BOOLEAN` | Borrow VRAM from other visible GPUs before spilling to host RAM. |
| `expert_mode_allocations` | `STRING` | Optional expert allocation string. Prefer `*DisTorch2MultiGPU` in new workflows. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed dual GGUF `CLIP` encoder. |
