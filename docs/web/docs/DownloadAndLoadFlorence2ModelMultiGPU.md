# DownloadAndLoadFlorence2ModelMultiGPU

Downloads (if absent) and loads `Florence-2` models onto `device` with `offload_device` control.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-Florence2` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | Florence-2 HuggingFace repo ID. |
| `precision` | `COMBO` | `fp16`, `bf16`, or `fp32`. |
| `attention` | `COMBO` | Attention backend. |
| `device` | `COMBO` | Execution device. |
| `offload_device` | `COMBO` | Idle offload device (default `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `florence2_model` | `FL2MODEL` | Placed Florence-2 pipeline dict. |
