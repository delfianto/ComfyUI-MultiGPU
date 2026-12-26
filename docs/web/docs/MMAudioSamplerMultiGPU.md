# MMAudioSamplerMultiGPU

Runs `ComfyUI-MMAudio` video-to-audio / text-to-audio sampling on `device`.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-MMAudio` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `mmaudio_model` | `MMAUDIO_MODEL` | MMAudio model. |
| `feature_utils` | `MMAUDIO_FEATUREUTILS` | Feature utilities. |
| `duration` | `FLOAT` | Duration in seconds. |
| `steps` | `INT` | Sampling steps. |
| `cfg` | `FLOAT` | Guidance strength. |
| `seed` | `INT` | Random seed. |
| `prompt` | `STRING` | Positive prompt. |
| `negative_prompt` | `STRING` | Negative prompt. |
| `device` | `COMBO` | Target execution device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `audio` | `AUDIO` | Synthesized audio waveform. |
