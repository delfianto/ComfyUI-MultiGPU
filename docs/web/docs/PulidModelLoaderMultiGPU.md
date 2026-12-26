# PulidModelLoaderMultiGPU

Loads PuLID identity adapter weights (`models/pulid`) onto `device`.

- **Category**: `multigpu`
- **Upstream / source**: `PuLID_ComfyUI` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `pulid_file` | `COMBO` | PuLID checkpoint. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `PULID` | `PULID` | Placed PuLID model. |
