# LoadFluxControlNetMultiGPU

Loads XLabs FLUX ControlNet weights onto `device`.

- **Category**: `multigpu`
- **Upstream / source**: `x-flux-comfyui` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Base FLUX variant. |
| `controlnet_path` | `COMBO` | XLabs ControlNet checkpoint. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `ControlNet` | `FluxControlNet` | Placed XLabs ControlNet. |
