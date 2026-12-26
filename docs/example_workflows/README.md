# Example Workflows

[Main README](../../README.md) · [Usage and node catalog](../README.md) · [Architecture deep dive](../architecture.md)

Clean reference canvases for **ComfyUI 0.50+** in LiteGraph UI format (`docs/example_workflows/*.json`), paired with matching API prompt graphs in `ci/example_workflows_api/*_api.json`. Replace the placeholder checkpoint filenames in each loader with weights present in your local `models/` folder before queueing.

| Workflow canvas | Matching API prompt | Pipeline & MultiGPU nodes demonstrated |
| --- | --- | --- |
| `modern_txt2img_distorch2.json` | `ci/example_workflows_api/modern_txt2img_distorch2_api.json` | Split-component modern diffusion (Krea2, MOSS Image, Fibo2, Qwen Image 2.1, Anima) using `UNETLoaderDisTorch2MultiGPU` (`lora_mode=auto`), `CLIPLoaderMultiGPU` on `cpu` / secondary GPU, and `VAELoaderMultiGPU`. |
| `checkpoint_advanced_split.json` | `ci/example_workflows_api/checkpoint_advanced_split_api.json` | Single-file checkpoint (`SDXL` / `SD 1.5`) loaded via `CheckpointLoaderAdvancedMultiGPU` with independent `unet_device`, `clip_device`, and `vae_device` placement. |
| `checkpoint_advanced_distorch2.json` | `ci/example_workflows_api/checkpoint_advanced_distorch2_api.json` | Distributed checkpoint via `CheckpointLoaderAdvancedDisTorch2MultiGPU` combining a fixed UNet CPU donor budget with `clip_expert_mode_allocations=auto`. |
| `gguf_txt2img_distorch2.json` | `ci/example_workflows_api/gguf_txt2img_distorch2_api.json` | Quantized `ComfyUI-GGUF` pipeline pairing `UnetLoaderGGUFDisTorch2MultiGPU`, `CLIPLoaderGGUFMultiGPU`, and `VAELoaderMultiGPU`. |
| `impact_detailer_and_sr2_multigpu.json` | `ci/example_workflows_api/impact_detailer_and_sr2_multigpu_api.json` | Ecosystem auxiliary offload showcasing `UltralyticsDetectorProviderMultiGPU`, `SAMLoaderMultiGPU`, `KandinskyImageSR2LoaderDisTorch2MultiGPU`, `VAEUtils_CustomVAELoaderMultiGPU`, and `llama_cpp_model_loaderMultiGPU`. |
| `ltxav_video_audio_distorch2.json` | `ci/example_workflows_api/ltxav_video_audio_distorch2_api.json` | Native ComfyUI 0.50 V3 audio-video loader placement with `UNETLoaderDisTorch2MultiGPU`, `LTXAVTextEncoderLoaderDisTorch2MultiGPU`, `VAELoaderMultiGPU`, `LTXVAudioVAELoaderMultiGPU`, and `LatentUpscaleModelLoaderMultiGPU`. |
| `WanVideoWrapper_t2v_multigpu.json` | `ci/example_workflows_api/WanVideoWrapper_t2v_multigpu_api.json` | `ComfyUI-WanVideoWrapper` pipeline connecting `WanVideoBlockSwapMultiGPU`, `WanVideoModelLoaderMultiGPU`, `LoadWanVideoT5TextEncoderMultiGPU`, `WanVideoTextEncodeMultiGPU`, `WanVideoVAELoaderMultiGPU`, `WanVideoImageToVideoEncodeMultiGPU`, `WanVideoSamplerMultiGPU`, and `WanVideoDecodeMultiGPU`. |
