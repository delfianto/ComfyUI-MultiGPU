# Florence2ModelLoaderMultiGPU

Loads local `Florence-2` vision-language models (`models/LLM`) onto `device` with explicit `offload_device` selection.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-Florence2` (`src/providers/optional_packs.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | Local Florence-2 directory. |
| `precision` | `COMBO` | `fp16`, `bf16`, or `fp32`. |
| `attention` | `COMBO` | Attention backend. |
| `device` | `COMBO` | Execution device. |
| `offload_device` | `COMBO` | Idle offload device (default `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `florence2_model` | `FL2MODEL` | Placed Florence-2 pipeline dict. |
