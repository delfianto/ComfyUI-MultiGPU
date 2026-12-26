# PulidInsightFaceLoaderMultiGPU

Loads InsightFace `antelopev2` (`PuLID_ComfyUI`) while pinning `onnxruntime` `CUDAExecutionProvider` `device_id` and `FaceAnalysis.prepare(ctx_id)` to the chosen GPU or CPU.

- **Category**: `multigpu`
- **Upstream / source**: `PuLID_ComfyUI` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `provider` | `COMBO` | ONNX execution backend (`CUDA`, `CPU`, `ROCM`, `CoreML`). |
| `device` | `COMBO` | Target GPU (`cuda:0`, `cuda:1`) or `cpu`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `FACEANALYSIS` | `FACEANALYSIS` | Device-pinned InsightFace analyzer. |
