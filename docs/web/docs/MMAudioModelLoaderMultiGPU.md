# MMAudioModelLoaderMultiGPU

Loads `ComfyUI-MMAudio` synthesis weights (`models/mmaudio`) onto `device`.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-MMAudio` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `mmaudio_model` | `COMBO` | MMAudio model filename. |
| `base_precision` | `COMBO` | `fp16`, `fp32`, or `bf16`. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `mmaudio_model` | `MMAUDIO_MODEL` | Placed MMAudio model. |
