# ComfyUI-MultiGPU Usage and Node Reference

[Main README](../README.md) · [Architecture deep dive](architecture.md) · [Maintenance and validation](maintenance.md) · [Hardware quirks](quirks.md) · [Example workflows](example_workflows/README.md)

ComfyUI-MultiGPU adds explicit GPU/CPU placement and **DisTorch2** distributed layer storage to ComfyUI 0.50+ loaders and ecosystem custom nodes. Workflow steps still execute sequentially, while keeping heavy diffusion transformers, VLM/CLIP text encoders, VAEs, upscalers, and auxiliary detectors distributed across your available GPUs and host RAM so you avoid repeated model thrashing and maximize free VRAM for latent computation.

---

## 1. Unified `*MultiGPU` Loaders and `offload_mode`

Every `ModelPatcher`-backed `*MultiGPU` loader now combines single-device placement and DisTorch2 layer sharding in a single node. You no longer need to delete a `*MultiGPU` loader and rewire links to a separate `*DisTorch2MultiGPU` node when a model outgrows a single GPU.

| `offload_mode` | Visible widgets | Behavior |
| --- | --- | --- |
| `auto` *(default)* | `device` only *(sharding widgets hidden on canvas)* | Places the model on `device` (`cuda:0`, `cuda:1`, `cpu`) and preserves ComfyUI 0.50's native DynamicVRAM (`comfy-aimdo`) path with zero DisTorch2 overhead. |
| `virtual_vram` | `device`, `virtual_vram_gb`, `donor_device`, `eject_models` *(+ `lora_mode` on `MODEL`/`CLIP` loaders)* | Offloads `virtual_vram_gb` GiB of cast-capable linear/conv layers from `device` onto `donor_device` (`cpu` or `cuda:1`). |
| `expert` | `device`, `expert_mode_allocations`, `eject_models` *(+ `lora_mode` on `MODEL`/`CLIP` loaders)* | Splits layers across any number of GPUs and CPU RAM using an explicit byte, percentage, or capacity-fraction string. |

- **`UNETLoaderPipelineMultiGPU` (`Load Pipeline (MultiGPU)`, `multigpu/core`)** unifies Diffusion Weight (`.safetensors` + `.gguf`), 1-to-4 Text Encoders (`.safetensors` + `.gguf`), VAE, and `aux_device` canvas sync into **one visually sectioned initial card** outputting `(MODEL, CLIP, VAE, plan)`, with pill headers, vertical breathing gaps, click-to-fold hardware rows, inline DisTorch2 sharding drawers, and per-component memoization.
- **`MultiGPUDevicePlan` (`MultiGPU Hardware Settings`, `multigpu/utilities`)** centralizes `unet`, `clip`, `vae`, and `aux` device + offload settings into **one master card** for large graphs. With `auto_sync_canvas = True`, edits on the master card update matching unpinned `*MultiGPU` loaders across the canvas with zero wires; manually changing a widget on an individual loader automatically pins its local override (`mgpu_pin_local`, toggleable via right-click). Its `plan` (`MULTIGPU_PLAN`) output can also be wired to the optional `plan` socket on loaders for headless API pipelines or `Anything Everywhere` broadcasts.
- **`CheckpointLoaderAdvancedMultiGPU`** provides independent `unet_device`, `clip_device`, and `vae_device` selectors plus independent `unet_offload_mode` and `clip_offload_mode` sections.
- **`DistributeModelDisTorch2` (`multigpu/utilities`)** accepts `MODEL`, `CLIP`, and/or `VAE` outputs from any stock or unwrapped third-party loader and applies independent per-component device routing (`device`, `clip_device`, `vae_device`) and DisTorch2 sharding post-load.
- **Backward compatibility (`multigpu/legacy`)**: All 44 historical `*DisTorch2MultiGPU`, `*DisTorchMultiGPU` (v1), and `UNetLoaderLP` classes remain registered with `DEPRECATED = True` so ComfyUI hides them from add-node menus while loading and executing existing workflows without modification.

---

## 2. DisTorch2 Allocation Controls

### Virtual VRAM slider (`offload_mode = "virtual_vram"`)

Select `device` (for example `cuda:0`), switch `offload_mode` to `virtual_vram`, choose a `donor_device` (`cpu` or `cuda:1`), and set `virtual_vram_gb` (for example `4.0`). DisTorch2 moves approximately `4.0 GiB` of cast-capable linear/conv layers onto `donor_device` while keeping embeddings, norms, heads, and the remaining layers on `device`. During the forward pass, donor weights cast/stream per layer without keeping the full model resident on `device`.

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

Every node below exports a clean human-readable display name (`NODE_DISPLAY_NAME_MAPPINGS` in `src/loaders/catalog.py`) and includes a matching in-app help page under `docs/web/docs/<NodeClassName>.md` (accessible via the **Help** icon on any node inside ComfyUI). Legacy `*DisTorch2MultiGPU`, `*DisTorchMultiGPU`, and `UNetLoaderLP` aliases are grouped under `multigpu/legacy` (`DEPRECATED = True`).

### Utilities (`multigpu/utilities`)

| Active Node | Legacy Alias (`multigpu/legacy`) | Purpose |
| --- | --- | --- |
| [MultiGPUDevicePlan](web/docs/MultiGPUDevicePlan.md) | — | Centralized workflow-wide GPU/CPU & DisTorch2 dashboard (`unet`, `clip`, `vae`, `aux`) with zero-wire canvas sync, per-node pin overrides, and `MULTIGPU_PLAN` output. |
| [DeviceSelectorMultiGPU](web/docs/DeviceSelectorMultiGPU.md) | [UNetLoaderLP](web/docs/UNetLoaderLP.md) | Reusable `MULTIGPUDEVICE` link source; legacy low-precision CPU-LoRA UNet loader. |
| [DistributeModelDisTorch2](web/docs/DistributeModelDisTorch2.md) | — | Post-loader independent per-component (`MODEL`, `CLIP`, `VAE`) device placement and DisTorch2 layer sharding hub. |

### Core ComfyUI loaders (`multigpu/core`)

| Unified MultiGPU Loader | Legacy DisTorch2 Alias (`multigpu/legacy`) | Purpose |
| --- | --- | --- |
| [UNETLoaderPipelineMultiGPU](web/docs/UNETLoaderPipelineMultiGPU.md) | — | All-in-one sectioned loader for Diffusion (`.safetensors`/`.gguf`), 1–4 Text Encoders, VAE, and auxiliary GPU sync. |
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

### ComfyUI 0.50 `comfy_extras` audio, video & specialty loaders (`multigpu/specialty`)

| Unified MultiGPU Loader | Legacy DisTorch2 Alias (`multigpu/legacy`) | Purpose |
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

### Ecosystem custom-node providers (`multigpu/ecosystem/<pack>`, registered automatically when installed)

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
