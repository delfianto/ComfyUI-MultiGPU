# UnetLoaderGGUFMultiGPU

Loads GGUF-quantized diffusion models via `ComfyUI-GGUF` with dynamic upstream schema delegation.

- **Category**: `multigpu`
- **Upstream / source**: `ComfyUI-GGUF` (`src/providers/gguf.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `unet_name` | `COMBO` | GGUF diffusion filename from `models/diffusion_models` / `models/unet`. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `MODEL` | `MODEL` | Routed `GGUFModelPatcher`. |
