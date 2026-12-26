# FantasyTalkingModelLoaderMultiGPU

Loads FantasyTalking audio-driven portrait weights onto `device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | FantasyTalking checkpoint. |
| `base_precision` | `COMBO` | Precision. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `model` | `FANTASYTALKINGMODEL` | Loaded FantasyTalking model. |
