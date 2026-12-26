# AUSBOSS_NODES_LaMaInpaintMultiGPU

Runs TorchScript `big-lama.pt` object and watermark inpainting (`ausboss-nodes`) on a chosen GPU or CPU, offloading back to CPU after each batch.

- **Category**: `multigpu/ausboss`
- **Upstream / source**: `ausboss-nodes` (`src/providers/ausboss.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `image` | `IMAGE` | Input image or video frame batch (`BHWC`). |
| `mask` | `MASK` | Inpaint mask (`BHW`, white regions are replaced). |
| `model` | `COMBO` | LaMa checkpoint from `models/lama`. |
| `preview` | `BOOLEAN` | Stream preview frames to the node UI (default `True`). |
| `device` | `COMBO` | Target execution device (`cuda:0`, `cuda:1`, `cpu`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `image` | `IMAGE` | Inpainted `BHWC` batch. |
