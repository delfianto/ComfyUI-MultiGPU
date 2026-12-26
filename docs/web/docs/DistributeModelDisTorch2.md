# Distribute Model / CLIP / VAE (DisTorch2) (`DistributeModelDisTorch2`)

**Category:** `multigpu/utilities`

Composable post-loader device placement and DisTorch2 layer sharding hub for `MODEL`, `CLIP`, and `VAE` outputs produced by unwrapped or stock ComfyUI loaders.

## Key controls

- **`device` + `unet_offload_mode`**: Target compute device and optional DisTorch2 sharding (`auto`, `virtual_vram`, `expert`) for `model`.
- **`clip_device` + `clip_offload_mode`**: Target device (`same as model` or an independent GPU/CPU) and optional DisTorch2 sharding for `clip`.
- **`vae_device` + `vae_offload_mode`**: Target device (`same as model` or an independent GPU/CPU) and optional DisTorch2 sharding for `vae`.
- **`plan` (`MULTIGPU_PLAN`, optional)**: Connects to `MultiGPU Hardware Settings` (`MultiGPUDevicePlan`) to inherit `unet`, `clip`, and `vae` placement automatically.
