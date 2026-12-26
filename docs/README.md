# ComfyUI-MultiGPU Usage and Node Reference

[Main README](../README.md) · [Architecture deep dive](architecture.md) · [Maintenance and validation](maintenance.md) · [Hardware quirks](quirks.md) · [Example workflows](example_workflows/README.md)

ComfyUI-MultiGPU adds explicit GPU/CPU placement and **DisTorch2** distributed layer storage to ComfyUI 0.50+ loaders and ecosystem custom nodes. Workflow steps still execute sequentially, while keeping heavy diffusion transformers, VLM/CLIP text encoders, VAEs, upscalers, and auxiliary detectors distributed across your available GPUs and host RAM so you avoid repeated model thrashing and maximize free VRAM for latent computation.

---

## 1. Choosing Between Standard `MultiGPU` and `DisTorch2`

| Variant | Added controls | When to use |
| --- | --- | --- |
| `*MultiGPU` | `device` (`cpu`, `cuda:0`, `cuda:1`, ...) | The component fits comfortably on a single target device (for example pinning a VAE, CLIP Vision, YOLO/SAM detector, LaMa inpainter, or upscaler to `cuda:1` or `cpu`, or running a quantized UNet with native DynamicVRAM on `cuda:0`). |
| `*DisTorch2MultiGPU` | `compute_device`, `virtual_vram_gb`, `donor_device`, `expert_mode_allocations`, `lora_mode`, `eject_models` | A large diffusion model or VLM text encoder exceeds free VRAM on `compute_device` and you want deterministic layer sharding across `donor_device` (`cpu` or `cuda:1`), or fine-grained LoRA patching control. |

### Automatic DynamicVRAM default inside DisTorch2

New `*DisTorch2MultiGPU` nodes default to `virtual_vram_gb = 0.0`, `eject_models = False`, and `lora_mode = "auto"` so ComfyUI's native loader and DynamicVRAM (`comfy-aimdo`) manage placement automatically out of the box. To hand full control back to native DynamicVRAM on an already-configured DisTorch2 node without rewiring the graph:

- Leave `virtual_vram_gb` at `0.0` with an empty `expert_mode_allocations` string, **or**
- Set `donor_device` to `cpu` and `expert_mode_allocations` to `auto`.

---

## 2. DisTorch2 Allocation Controls

### Virtual VRAM slider (standard mode)

Set `compute_device` (for example `cuda:0`), choose a `donor_device` (`cpu` or `cuda:1`), and set `virtual_vram_gb` (for example `4.0`). DisTorch2 moves approximately `4.0 GiB` of cast-capable linear/conv layers onto `donor_device` while keeping embeddings, norms, heads, and the remaining layers on `compute_device`. During the forward pass, donor weights cast/stream per layer without keeping the full model resident on `compute_device`.

### `expert_mode_allocations` syntax

When non-empty (and not `auto`), `expert_mode_allocations` overrides `virtual_vram_gb` and distributes layers across any number of devices using semicolon-separated `<device>,<spec>` entries:

1. **Byte budgets (recommended)** — exact `gb`/`g` or `mb`/`m` targets per device, with `*` receiving the remainder (defaults to `cpu` if omitted):
   - `cuda:0,8gb;cpu,*` — keep 8 GiB on `cuda:0`, place the rest in host RAM.
   - `cuda:0,6gb;cuda:1,6gb;cpu,*` — split across two GPUs first, spill any remainder to RAM.
2. **Percentage ratios** — relative share of total model bytes (like `llama.cpp` `tensor_split`):
   - `cuda:0,70%;cpu,30%` — 70% of model bytes on `cuda:0`, 30% on `cpu`.
   - `cuda:0,50%;cuda:1,50%` — even 1:1 split across two GPUs.
3. **Device capacity fractions (legacy)** — fraction of each device's total physical memory:
   - `cuda:0,0.5;cpu,0.25` — use up to 50% of `cuda:0` VRAM and 25% of system RAM.

### `lora_mode` policies (fixed splits)

| Mode | Behavior |
| --- | --- |
| `auto` *(default)* | Uses `runtime` automatically for packed quantized (`QuantizedTensor` INT4/INT8 ConvRot) and FP8 base weights (avoiding lossy re-quantization), while merging standard FP16/BF16 layers. |
| `merged` | Merges LoRA deltas into base weights once during model load. Fastest per-step inference on unquantized weights. |
| `runtime` | Keeps base weights untouched and evaluates LoRA adapter deltas dynamically on each forward pass for eligible layers. |
| `native` | Delegates resident merging vs offloaded runtime evaluation to ComfyUI's native static low-VRAM adapter policy. |

---

## 3. Complete Node Catalog

Every node below includes a matching in-app help page under `docs/web/docs/<NodeClassName>.md` (accessible via the **Help** icon on any node inside ComfyUI).

### Core ComfyUI loaders & utilities

| Standard MultiGPU | DisTorch2 / Utility | Purpose |
| --- | --- | --- |
| [DeviceSelectorMultiGPU](web/docs/DeviceSelectorMultiGPU.md) | [UNetLoaderLP](web/docs/UNetLoaderLP.md) | Reusable `MULTIGPUDEVICE` link source; low-precision CPU-LoRA UNet loader. |
| [UNETLoaderMultiGPU](web/docs/UNETLoaderMultiGPU.md) | [UNETLoaderDisTorch2MultiGPU](web/docs/UNETLoaderDisTorch2MultiGPU.md) | Diffusion models (`models/diffusion_models`, FP16/BF16/FP8/INT8 ConvRot). |
| [CLIPLoaderMultiGPU](web/docs/CLIPLoaderMultiGPU.md) | [CLIPLoaderDisTorch2MultiGPU](web/docs/CLIPLoaderDisTorch2MultiGPU.md) | Single text encoders (Qwen3-VL, Qwen3.5, Gemma, UMT5, T5, CLIP). |
| [DualCLIPLoaderMultiGPU](web/docs/DualCLIPLoaderMultiGPU.md) | [DualCLIPLoaderDisTorch2MultiGPU](web/docs/DualCLIPLoaderDisTorch2MultiGPU.md) | Dual text encoders (FLUX, SDXL, SD3, Hunyuan). |
| [TripleCLIPLoaderMultiGPU](web/docs/TripleCLIPLoaderMultiGPU.md) | [TripleCLIPLoaderDisTorch2MultiGPU](web/docs/TripleCLIPLoaderDisTorch2MultiGPU.md) | Triple text encoders (SD3 / SD3.5). |
| [QuadrupleCLIPLoaderMultiGPU](web/docs/QuadrupleCLIPLoaderMultiGPU.md) | [QuadrupleCLIPLoaderDisTorch2MultiGPU](web/docs/QuadrupleCLIPLoaderDisTorch2MultiGPU.md) | Quadruple text encoders (HiDream). |
| [VAELoaderMultiGPU](web/docs/VAELoaderMultiGPU.md) | [VAELoaderDisTorch2MultiGPU](web/docs/VAELoaderDisTorch2MultiGPU.md) | Image and 3D video VAEs. |
| [CLIPVisionLoaderMultiGPU](web/docs/CLIPVisionLoaderMultiGPU.md) | [CLIPVisionLoaderDisTorch2MultiGPU](web/docs/CLIPVisionLoaderDisTorch2MultiGPU.md) | Standalone CLIP Vision encoders. |
| [CheckpointLoaderAdvancedMultiGPU](web/docs/CheckpointLoaderAdvancedMultiGPU.md) | [CheckpointLoaderAdvancedDisTorch2MultiGPU](web/docs/CheckpointLoaderAdvancedDisTorch2MultiGPU.md) | Independent per-component (`MODEL`, `CLIP`, `VAE`) checkpoint placement & splitting. |
| [CheckpointLoaderSimpleMultiGPU](web/docs/CheckpointLoaderSimpleMultiGPU.md) | [CheckpointLoaderSimpleDisTorch2MultiGPU](web/docs/CheckpointLoaderSimpleDisTorch2MultiGPU.md) | Single-file checkpoints. |
| [ImageOnlyCheckpointLoaderMultiGPU](web/docs/ImageOnlyCheckpointLoaderMultiGPU.md) | [ImageOnlyCheckpointLoaderDisTorch2MultiGPU](web/docs/ImageOnlyCheckpointLoaderDisTorch2MultiGPU.md) | Video/SVD checkpoints returning `(MODEL, CLIP_VISION, VAE)`. |
| [unCLIPCheckpointLoaderMultiGPU](web/docs/unCLIPCheckpointLoaderMultiGPU.md) | [unCLIPCheckpointLoaderDisTorch2MultiGPU](web/docs/unCLIPCheckpointLoaderDisTorch2MultiGPU.md) | unCLIP checkpoints returning `(MODEL, CLIP, VAE, CLIP_VISION)`. |
| [ControlNetLoaderMultiGPU](web/docs/ControlNetLoaderMultiGPU.md) | [ControlNetLoaderDisTorch2MultiGPU](web/docs/ControlNetLoaderDisTorch2MultiGPU.md) | Standard ControlNet weights. |
| [DiffControlNetLoaderMultiGPU](web/docs/DiffControlNetLoaderMultiGPU.md) | [DiffControlNetLoaderDisTorch2MultiGPU](web/docs/DiffControlNetLoaderDisTorch2MultiGPU.md) | Model-dependent DiffControlNet weights. |
| [DiffusersLoaderMultiGPU](web/docs/DiffusersLoaderMultiGPU.md) | [DiffusersLoaderDisTorch2MultiGPU](web/docs/DiffusersLoaderDisTorch2MultiGPU.md) | Local Diffusers directory checkpoints. |

### ComfyUI 0.50 `comfy_extras` audio, video & specialty loaders

| Standard MultiGPU | DisTorch2 | Purpose |
| --- | --- | --- |
| [LTXAVTextEncoderLoaderMultiGPU](web/docs/LTXAVTextEncoderLoaderMultiGPU.md) | [LTXAVTextEncoderLoaderDisTorch2MultiGPU](web/docs/LTXAVTextEncoderLoaderDisTorch2MultiGPU.md) | LTX-2 / 2.5 audio-video text encoder + connector loader. |
| [LTXVAudioVAELoaderMultiGPU](web/docs/LTXVAudioVAELoaderMultiGPU.md) | [LTXVAudioVAELoaderDisTorch2MultiGPU](web/docs/LTXVAudioVAELoaderDisTorch2MultiGPU.md) | LTX audio VAE loader. |
| [AudioEncoderLoaderMultiGPU](web/docs/AudioEncoderLoaderMultiGPU.md) | [AudioEncoderLoaderDisTorch2MultiGPU](web/docs/AudioEncoderLoaderDisTorch2MultiGPU.md) | Native audio feature encoders (wav2vec / Whisper / SheetSage). |
| [ModelPatchLoaderMultiGPU](web/docs/ModelPatchLoaderMultiGPU.md) | [ModelPatchLoaderDisTorch2MultiGPU](web/docs/ModelPatchLoaderDisTorch2MultiGPU.md) | Block-wise ControlNet, DiffSynth, FunControl, SUPIR & Z-Image model patches. |
| [LatentUpscaleModelLoaderMultiGPU](web/docs/LatentUpscaleModelLoaderMultiGPU.md) | [LatentUpscaleModelLoaderDisTorch2MultiGPU](web/docs/LatentUpscaleModelLoaderDisTorch2MultiGPU.md) | Spatial/temporal latent upscalers (HunyuanVideo 1.5, LTX). |
| [OpticalFlowLoaderMultiGPU](web/docs/OpticalFlowLoaderMultiGPU.md) | [OpticalFlowLoaderDisTorch2MultiGPU](web/docs/OpticalFlowLoaderDisTorch2MultiGPU.md) | Native RAFT optical flow models (`comfy_extras.nodes_void`). |
| [LoadDA3ModelMultiGPU](web/docs/LoadDA3ModelMultiGPU.md) | [LoadDA3ModelDisTorch2MultiGPU](web/docs/LoadDA3ModelDisTorch2MultiGPU.md) | Depth Anything 3 geometry estimation models. |
| [LoadMoGeModelMultiGPU](web/docs/LoadMoGeModelMultiGPU.md) | [LoadMoGeModelDisTorch2MultiGPU](web/docs/LoadMoGeModelDisTorch2MultiGPU.md) | MoGe monocular 3D geometry estimation models. |
| [LoadBackgroundRemovalModelMultiGPU](web/docs/LoadBackgroundRemovalModelMultiGPU.md) | [LoadBackgroundRemovalModelDisTorch2MultiGPU](web/docs/LoadBackgroundRemovalModelDisTorch2MultiGPU.md) | Native BiRefNet / background segmentation models. |
| [SAM3DBody_LoaderMultiGPU](web/docs/SAM3DBody_LoaderMultiGPU.md) | [SAM3DBody_LoaderDisTorch2MultiGPU](web/docs/SAM3DBody_LoaderDisTorch2MultiGPU.md) | SAM 3D human body mesh & pose reconstruction models. |
| [UpscaleModelLoaderMultiGPU](web/docs/UpscaleModelLoaderMultiGPU.md) | — *(pure `torch.nn`)* | Spandrel ESRGAN / SwinIR / HAT / DAT pixel upscalers. |
| [FrameInterpolationModelLoaderMultiGPU](web/docs/FrameInterpolationModelLoaderMultiGPU.md) | — *(pure `torch.nn`)* | Native RIFE `IFNet` video frame interpolation models. |

### Ecosystem custom-node providers (registered automatically when installed)

#### `ComfyUI-GGUF` / `ComfyUI-GGUF-Loader`
- [UnetLoaderGGUFMultiGPU](web/docs/UnetLoaderGGUFMultiGPU.md) / [UnetLoaderGGUFDisTorch2MultiGPU](web/docs/UnetLoaderGGUFDisTorch2MultiGPU.md) / [UnetLoaderGGUFDisTorchMultiGPU](web/docs/UnetLoaderGGUFDisTorchMultiGPU.md)
- [UnetLoaderGGUFAdvancedMultiGPU](web/docs/UnetLoaderGGUFAdvancedMultiGPU.md) / [UnetLoaderGGUFAdvancedDisTorch2MultiGPU](web/docs/UnetLoaderGGUFAdvancedDisTorch2MultiGPU.md) / [UnetLoaderGGUFAdvancedDisTorchMultiGPU](web/docs/UnetLoaderGGUFAdvancedDisTorchMultiGPU.md)
- [CLIPLoaderGGUFMultiGPU](web/docs/CLIPLoaderGGUFMultiGPU.md) / [CLIPLoaderGGUFDisTorch2MultiGPU](web/docs/CLIPLoaderGGUFDisTorch2MultiGPU.md) / [CLIPLoaderGGUFDisTorchMultiGPU](web/docs/CLIPLoaderGGUFDisTorchMultiGPU.md)
- [DualCLIPLoaderGGUFMultiGPU](web/docs/DualCLIPLoaderGGUFMultiGPU.md) / [DualCLIPLoaderGGUFDisTorch2MultiGPU](web/docs/DualCLIPLoaderGGUFDisTorch2MultiGPU.md) / [DualCLIPLoaderGGUFDisTorchMultiGPU](web/docs/DualCLIPLoaderGGUFDisTorchMultiGPU.md)
- [TripleCLIPLoaderGGUFMultiGPU](web/docs/TripleCLIPLoaderGGUFMultiGPU.md) / [TripleCLIPLoaderGGUFDisTorch2MultiGPU](web/docs/TripleCLIPLoaderGGUFDisTorch2MultiGPU.md) / [TripleCLIPLoaderGGUFDisTorchMultiGPU](web/docs/TripleCLIPLoaderGGUFDisTorchMultiGPU.md)
- [QuadrupleCLIPLoaderGGUFMultiGPU](web/docs/QuadrupleCLIPLoaderGGUFMultiGPU.md) / [QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU](web/docs/QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU.md) / [QuadrupleCLIPLoaderGGUFDisTorchMultiGPU](web/docs/QuadrupleCLIPLoaderGGUFDisTorchMultiGPU.md)

#### `ComfyUI-llama-cpp_vllm`
- [llama_cpp_model_loaderMultiGPU](web/docs/llama_cpp_model_loaderMultiGPU.md) — adds `device`, `split_mode` (`auto`, `none`, `layer`, `row`, `tensor`), `tensor_split`, and `n_cpu_moe` preserved across lazy `LLAMA_CPP_STORAGE` reloads.

#### `ComfyUI-Kandinsky-ImageSR2`
- [KandinskyImageSR2LoaderMultiGPU](web/docs/KandinskyImageSR2LoaderMultiGPU.md) / [KandinskyImageSR2LoaderDisTorch2MultiGPU](web/docs/KandinskyImageSR2LoaderDisTorch2MultiGPU.md)

#### `ComfyUI-Impact-Pack` & `ComfyUI-Impact-Subpack`
- [UltralyticsDetectorProviderMultiGPU](web/docs/UltralyticsDetectorProviderMultiGPU.md) — pins Ultralytics YOLO bbox/segmentation `FaceDetailer` passes to `device`.
- [SAMLoaderMultiGPU](web/docs/SAMLoaderMultiGPU.md) — pins classic SAM, SAM2, SAM3, and EfficientSAM loading and inference to `device`.
- [ONNXDetectorProviderMultiGPU](web/docs/ONNXDetectorProviderMultiGPU.md) — routes `onnxruntime.InferenceSession` to `CUDAExecutionProvider` (`device_id`) or `CPUExecutionProvider`.

#### `ComfyUI-VAE-Utils`
- [VAEUtils_CustomVAELoaderMultiGPU](web/docs/VAEUtils_CustomVAELoaderMultiGPU.md) / [VAEUtils_CustomVAELoaderDisTorch2MultiGPU](web/docs/VAEUtils_CustomVAELoaderDisTorch2MultiGPU.md) — preserves FP32 override, Wan 3D upscale VAE patching, and `disable_offload` synchronization on the target GPU.

#### `ComfyUI-KJNodes`
- [DiffusionModelLoaderKJMultiGPU](web/docs/DiffusionModelLoaderKJMultiGPU.md) / [DiffusionModelLoaderKJDisTorch2MultiGPU](web/docs/DiffusionModelLoaderKJDisTorch2MultiGPU.md)
- [GGUFLoaderKJMultiGPU](web/docs/GGUFLoaderKJMultiGPU.md) / [GGUFLoaderKJDisTorch2MultiGPU](web/docs/GGUFLoaderKJDisTorch2MultiGPU.md)
- [VAELoaderKJMultiGPU](web/docs/VAELoaderKJMultiGPU.md) / [VAELoaderKJDisTorch2MultiGPU](web/docs/VAELoaderKJDisTorch2MultiGPU.md)
- [CheckpointLoaderKJMultiGPU](web/docs/CheckpointLoaderKJMultiGPU.md) / [CheckpointLoaderKJDisTorch2MultiGPU](web/docs/CheckpointLoaderKJDisTorch2MultiGPU.md) — includes optional `clip_device` and `vae_device` overrides (`same as model` by default).

#### `ausboss-nodes`
- [AUSBOSS_NODES_FlashVSRUpscaleMultiGPU](web/docs/AUSBOSS_NODES_FlashVSRUpscaleMultiGPU.md) / [AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU](web/docs/AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU.md) — GPU/CPU placement and DisTorch2 layer sharding for the fused 1.3B FlashVSR video upscaler.
- [AUSBOSS_NODES_LaMaInpaintMultiGPU](web/docs/AUSBOSS_NODES_LaMaInpaintMultiGPU.md) — GPU/CPU placement for TorchScript LaMa batch object/watermark removal.

#### `ComfyUI-WanVideoWrapper`
- [WanVideoModelLoaderMultiGPU](web/docs/WanVideoModelLoaderMultiGPU.md), [WanVideoSamplerMultiGPU](web/docs/WanVideoSamplerMultiGPU.md), [WanVideoBlockSwapMultiGPU](web/docs/WanVideoBlockSwapMultiGPU.md), [WanVideoVAELoaderMultiGPU](web/docs/WanVideoVAELoaderMultiGPU.md), [WanVideoTinyVAELoaderMultiGPU](web/docs/WanVideoTinyVAELoaderMultiGPU.md), [WanVideoEncodeMultiGPU](web/docs/WanVideoEncodeMultiGPU.md), [WanVideoDecodeMultiGPU](web/docs/WanVideoDecodeMultiGPU.md), [WanVideoImageToVideoEncodeMultiGPU](web/docs/WanVideoImageToVideoEncodeMultiGPU.md), [WanVideoVACEEncodeMultiGPU](web/docs/WanVideoVACEEncodeMultiGPU.md), [WanVideoClipVisionEncodeMultiGPU](web/docs/WanVideoClipVisionEncodeMultiGPU.md), [LoadWanVideoT5TextEncoderMultiGPU](web/docs/LoadWanVideoT5TextEncoderMultiGPU.md), [LoadWanVideoClipTextEncoderMultiGPU](web/docs/LoadWanVideoClipTextEncoderMultiGPU.md), [WanVideoTextEncodeMultiGPU](web/docs/WanVideoTextEncodeMultiGPU.md), [WanVideoTextEncodeCachedMultiGPU](web/docs/WanVideoTextEncodeCachedMultiGPU.md), [WanVideoTextEncodeSingleMultiGPU](web/docs/WanVideoTextEncodeSingleMultiGPU.md), [WanVideoControlnetLoaderMultiGPU](web/docs/WanVideoControlnetLoaderMultiGPU.md), [WanVideoUni3C_ControlnetLoaderMultiGPU](web/docs/WanVideoUni3C_ControlnetLoaderMultiGPU.md), [FantasyTalkingModelLoaderMultiGPU](web/docs/FantasyTalkingModelLoaderMultiGPU.md), [Wav2VecModelLoaderMultiGPU](web/docs/Wav2VecModelLoaderMultiGPU.md), [DownloadAndLoadWav2VecModelMultiGPU](web/docs/DownloadAndLoadWav2VecModelMultiGPU.md)

#### Other optional packs (`Florence2`, `MMAudio`, `PuLID`, `LTXVideo`, `NF4`, `XLabs`)
- [Florence2ModelLoaderMultiGPU](web/docs/Florence2ModelLoaderMultiGPU.md), [DownloadAndLoadFlorence2ModelMultiGPU](web/docs/DownloadAndLoadFlorence2ModelMultiGPU.md)
- [MMAudioModelLoaderMultiGPU](web/docs/MMAudioModelLoaderMultiGPU.md), [MMAudioFeatureUtilsLoaderMultiGPU](web/docs/MMAudioFeatureUtilsLoaderMultiGPU.md), [MMAudioSamplerMultiGPU](web/docs/MMAudioSamplerMultiGPU.md)
- [PulidModelLoaderMultiGPU](web/docs/PulidModelLoaderMultiGPU.md), [PulidInsightFaceLoaderMultiGPU](web/docs/PulidInsightFaceLoaderMultiGPU.md), [PulidEvaClipLoaderMultiGPU](web/docs/PulidEvaClipLoaderMultiGPU.md)
- [LTXVLoaderMultiGPU](web/docs/LTXVLoaderMultiGPU.md), [CheckpointLoaderNF4MultiGPU](web/docs/CheckpointLoaderNF4MultiGPU.md), [LoadFluxControlNetMultiGPU](web/docs/LoadFluxControlNetMultiGPU.md)
