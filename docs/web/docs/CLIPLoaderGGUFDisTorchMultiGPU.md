# CLIPLoaderGGUFDisTorchMultiGPU

Legacy v1 DisTorch wrapper for `CLIPLoaderGGUF` retained for saved-workflow compatibility. Use `CLIPLoaderGGUFDisTorch2MultiGPU` in new graphs.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `clip_name` | `COMBO` | Encoder filename from `models/text_encoders` / `models/clip`. |
| `type` | `COMBO` | Encoder architecture family. |
| `device` | `COMBO` | Target compute device (`cuda:0`, `cuda:1`, `cpu`). |
| `virtual_vram_gb` | `FLOAT` | Legacy virtual VRAM budget in GiB (`0.0` to `24.0`). |
| `use_other_vram` | `BOOLEAN` | Borrow VRAM from other visible GPUs before spilling to host RAM. |
| `expert_mode_allocations` | `STRING` | Optional expert allocation string. Prefer `*DisTorch2MultiGPU` in new workflows. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `CLIP` | `CLIP` | Routed GGUF `CLIP` encoder. |
