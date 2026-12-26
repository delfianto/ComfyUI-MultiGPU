# ONNXDetectorProviderMultiGPU

Loads ONNX object/face detectors (`models/onnx`) via `ComfyUI-Impact-Pack` and routes `onnxruntime.InferenceSession` to `CUDAExecutionProvider` (`device_id`) or `CPUExecutionProvider`.

- **Category**: `multigpu/impact`
- **Upstream / source**: `ComfyUI-Impact-Pack` (`src/providers/impact.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | ONNX model filename from `models/onnx`. |
| `device` | `COMBO` | Target GPU (`cuda:0`, `cuda:1`) or `cpu`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `BBOX_DETECTOR` | `BBOX_DETECTOR` | Device-pinned ONNX bounding-box detector. |
