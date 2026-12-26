# DownloadAndLoadWav2VecModelMultiGPU

Downloads and loads HuggingFace Wav2Vec weights onto `device`.

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | HuggingFace repo ID. |
| `base_precision` | `COMBO` | Precision. |
| `load_device` | `COMBO` | Provider slot. |
| `device` | `COMBO` | Target device. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `wav2vec_model` | `WAV2VECMODEL` | Loaded Wav2Vec model. |
