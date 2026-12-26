# unCLIPCheckpointLoaderMultiGPU

Select a checkpoint with `ckpt_name`. Choose the compute device with `device`.

The native loader returns MODEL, CLIP, VAE, CLIP_VISION in that order. A checkpoint without embedded vision weights returns an empty CLIP_VISION output.
