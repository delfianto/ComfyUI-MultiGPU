# LTXVAudioVAELoaderMultiGPU

Loads LTX-2 / 2.5 audio VAE weights onto a target GPU or CPU.

- **Category**: `multigpu`
- **Upstream / source**: ComfyUI `comfy_extras.nodes_lt_audio`

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `ckpt_name` | `COMBO` | Audio VAE checkpoint filename. |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `VAE` | `VAE` | Routed LTX audio VAE. |
