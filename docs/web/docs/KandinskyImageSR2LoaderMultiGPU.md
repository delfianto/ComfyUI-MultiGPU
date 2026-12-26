# KandinskyImageSR2LoaderMultiGPU

Loads Kandinsky ImageSR 2.0 diffusion super-resolution models with lazy V3 schema delegation and direct-call tensor routing.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-Kandinsky-ImageSR2` (`src/providers/kandinsky_sr2.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model_name` | `COMBO` | Kandinsky ImageSR 2.0 checkpoint. |
| `compute_dtype` | `COMBO` | Inference dtype (`auto`, `bfloat16`, `float16`). |
| `fast_gelu_fusion` | `BOOLEAN` | Enable fused fast GELU. |
| `exact_mode` | `BOOLEAN` | Disable approximations for reference parity. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed Kandinsky ImageSR 2.0 patcher. |
