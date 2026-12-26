# OpticalFlowLoaderMultiGPU

Loads RAFT optical flow models (`models/optical_flow`) with direct-call cross-device tensor translation.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_void`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Optical flow checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `OPTICAL_FLOW` | `OPTICAL_FLOW` | Routed optical flow model. |
