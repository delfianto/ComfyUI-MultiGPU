# WanVideoBlockSwapMultiGPU

Configures `WanVideoWrapper` transformer block swapping with an explicit `swap_device` (`cpu` or secondary GPU).

- **Category**: `multigpu/WanVideoWrapper`
- **Upstream / source**: `ComfyUI-WanVideoWrapper` (`src/providers/wanvideo.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `blocks_to_swap` | `INT` | Number of transformer blocks to swap. |
| `offload_img_emb` | `BOOLEAN` | Offload image embeddings. |
| `offload_txt_emb` | `BOOLEAN` | Offload text embeddings. |
| `swap_device` | `COMBO` | Target offload/swap device (`cpu`, `cuda:1`, ...). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `block_swap_args` | `BLOCKSWAPARGS` | Block-swap configuration dictionary. |
