# SAMLoaderMultiGPU

Loads Segment Anything (`SAM`), `SAM2`, `SAM3`, or `EfficientSAM` models via `ComfyUI-Impact-Pack` while routing model residency and mask prediction to a specific GPU (`cuda:0`, `cuda:1`) or `cpu`.

- **Category**: `multigpu/impact`
- **Upstream / source**: `ComfyUI-Impact-Pack` (`src/providers/impact.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | SAM / SAM2 / SAM3 checkpoint from `models/sams` or `models/checkpoints`. |
| `device_mode` | `COMBO` | `AUTO` (on-demand VRAM), `Prefer GPU` (keep resident), or `CPU` (overridden automatically when `device=cpu`). |
| `device` | `COMBO` | Target GPU (`cuda:0`, `cuda:1`) or `cpu`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `SAM_MODEL` | `SAM_MODEL` | Device-scoped SAM / SAM2 / SAM3 wrapper. |
