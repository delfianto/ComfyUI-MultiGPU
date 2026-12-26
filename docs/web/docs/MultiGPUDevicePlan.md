# MultiGPU Hardware Settings (`MultiGPUDevicePlan`)

**Category:** `multigpu/utilities`

Centralized GPU/CPU placement and DisTorch2 sharding dashboard for large workflows. Configure all four model roles (`unet`, `clip`, `vae`, and `aux`) in one block instead of hunting across individual loader nodes.

## How it works

1. **Zero-wire canvas sync (`auto_sync_canvas = True`)**:
   - Changing any role device or offload setting automatically updates all matching unpinned `*MultiGPU` nodes on the canvas in place.
   - To **override an individual loader**, simply change `device` or `offload_mode` directly on that loader (or right-click it and choose **Pin Local MultiGPU Override**). Future edits on `MultiGPU Hardware Settings` preserve pinned overrides until you right-click **Unpin Local MultiGPU Override** (or **Reset Local Overrides & Sync All** on the settings card).
2. **Optional `plan` (`MULTIGPU_PLAN`) link socket**:
   - Connect `plan` to the optional `plan` socket on any `*MultiGPU` loader or `DistributeModelDisTorch2` (or broadcast it with `Anything Everywhere`) to drive runtime placement from a single node ID in API scripts and subgraphs.

## Role mapping

| Role | Target nodes |
| --- | --- |
| `unet` | Diffusion UNets, GGUF UNets, simple/image-only/unCLIP checkpoints, KJ/LTXV/NF4/MMAudio models & samplers |
| `clip` | Single through quadruple CLIP / GGUF text encoders, LTXAV text encoder, Florence2, `llama.cpp` VLM |
| `vae` | Image, video, and audio VAEs (`VAELoader`, `LTXVAudioVAELoader`, `VAE-Utils`, `VAELoaderKJ`, `WanVideoVAE*`) |
| `aux` | CLIP Vision, ControlNet, ModelPatch, FaceDetailer YOLO/SAM/ONNX, Kandinsky ImageSR 2.0, FlashVSR, LaMa, upscalers, optical flow, depth/3D |
| Multi-role | `CheckpointLoaderAdvancedMultiGPU`, `CheckpointLoaderKJMultiGPU`, and `DistributeModelDisTorch2` pull `unet`, `clip`, and `vae` simultaneously |
