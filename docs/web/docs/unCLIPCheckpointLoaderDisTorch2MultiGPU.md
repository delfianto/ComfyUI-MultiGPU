# unCLIPCheckpointLoaderDisTorch2MultiGPU

Select a checkpoint with `ckpt_name`. Choose `compute_device` and a donor budget for the diffusion model. Set `expert_mode_allocations` to `auto` with a CPU donor to use native placement. Fixed splits also accept `lora_mode`.

The native loader returns MODEL, CLIP, VAE, CLIP_VISION in that order. A checkpoint without embedded vision weights returns an empty CLIP_VISION output.
