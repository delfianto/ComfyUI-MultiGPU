# UltralyticsDetectorProviderMultiGPU

Loads Ultralytics YOLO bounding-box and segmentation detectors (`models/ultralytics/bbox` and `segm`) and pins every `FaceDetailer` / SEGS detection pass to the selected GPU or CPU without touching global state.

- **Category**: `multigpu/impact`
- **Upstream / source**: `ComfyUI-Impact-Subpack` (`src/providers/impact.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | YOLO model under `bbox/` or `segm/`. |
| `device` | `COMBO` | Execution device for YOLO inference (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `BBOX_DETECTOR` | `BBOX_DETECTOR` | Device-pinned Ultralytics bounding-box detector. |
| `SEGM_DETECTOR` | `SEGM_DETECTOR` | Device-pinned Ultralytics segmentation detector (or `NO_SEGM_DETECTOR` for bbox models). |
