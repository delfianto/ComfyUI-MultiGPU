# ComfyUI-MultiGPU

Personal fork of the archived [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU), redesigned around **ComfyUI 0.50+** native model scheduling, DynamicVRAM (`comfy-aimdo`), V3 `io.ComfyNode` loaders, and modern quantized diffusion, video, audio, VLM, and post-processing pipelines.

## Highlights

- **Native ComfyUI 0.50 integration without global monkey-patching**: Core selectors (`get_torch_device`, `text_encoder_device`), `load_models_gpu`, `soft_empty_cache`, and `ModelPatcher` class methods keep their original identities. Placement uses task-local `ContextVar` scopes, instance callbacks, and native patcher retargeting.
- **Unified single-loader UI with progressive disclosure**: Every `ModelPatcher`-backed `*MultiGPU` loader now unifies single-device placement (`device`) and DisTorch2 layer sharding (`offload_mode`: `auto`, `virtual_vram`, or `expert`) in one compact node. In the default `auto` mode, the frontend extension (`docs/web/js/multigpu_ui.js`) collapses sharding sliders into a compact native-sized card while preserving ComfyUI's AIMDO DynamicVRAM path; switching `offload_mode` reveals `virtual_vram_gb` / `donor_device` or `expert_mode_allocations` in place without rewiring links.
- **Sectioned All-in-One `Load Pipeline (MultiGPU)` + `MultiGPU Hardware Settings`**: Adds **Load Pipeline (MultiGPU)** (`UNETLoaderPipelineMultiGPU`) under `multigpu/core` — unifying Diffusion Weight (`.safetensors` + `.gguf`), 1-to-4 Text Encoders (`.safetensors` + `.gguf`), VAE, per-section collapsible hardware/DisTorch2 settings, and wireless `aux_device` canvas sync in **one visually sectioned initial card** outputting `(MODEL, CLIP, VAE, plan)` (with per-component memoization and click-to-fold section headers). Also includes **MultiGPU Hardware Settings** (`MultiGPUDevicePlan`) and **Distribute Model / CLIP / VAE (DisTorch2)** (`DistributeModelDisTorch2`) under `multigpu/utilities`, exports human-readable `NODE_DISPLAY_NAME_MAPPINGS` + `SEARCH_ALIASES` across all 123 nodes, and marks the 44 redundant `*DisTorch2MultiGPU` / `*DisTorchMultiGPU` / `UNetLoaderLP` classes `DEPRECATED = True` under `multigpu/legacy`.
- **Full ComfyUI 0.50 core and `comfy_extras` coverage (55 nodes: 30 active + 25 legacy aliases)**: `UNETLoaderPipelineMultiGPU`, diffusion UNets, single through quadruple CLIPs, VAEs, advanced/simple/image-only/unCLIP checkpoints, ControlNets, LTXAV text & audio VAEs, native audio encoders, model patches, latent & spatial upscalers, RAFT optical flow, RIFE frame interpolation, Depth Anything 3, MoGe, background removal, SAM3D Body, `MultiGPUDevicePlan`, `DeviceSelectorMultiGPU`, and `DistributeModelDisTorch2`.
- **Ecosystem custom-node providers (68 optional nodes: 49 active + 19 legacy aliases across 15 packs)**: Dynamic schema-delegating adapters for `ComfyUI-GGUF`, `ComfyUI-llama-cpp_vllm`, `ComfyUI-Kandinsky-ImageSR2`, `ComfyUI-Impact-Pack`, `ComfyUI-Impact-Subpack`, `ComfyUI-VAE-Utils`, `ComfyUI-KJNodes`, `ausboss-nodes` (FlashVSR 1.3B & LaMa), `ComfyUI-WanVideoWrapper`, `ComfyUI-Florence2`, `ComfyUI-MMAudio`, `PuLID_ComfyUI`, and legacy packs (`ComfyUI-LTXVideo`, `ComfyUI_bitsandbytes_NF4`, `x-flux-comfyui`).

## Scope and disclaimer

This fork is maintained for my Linux / rootless-Docker ComfyUI setup (`RTX 4080 16 GB` primary compute with CPU donor RAM and `comfy-aimdo`, plus prior dual-GPU validation with a secondary `RTX 3060 12 GB`). Older ComfyUI releases and Windows-specific issues are outside scope.

## Installation

Clone into ComfyUI's `custom_nodes` directory and restart ComfyUI:

```sh
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/delfianto/ComfyUI-MultiGPU.git
```

Keep only one MultiGPU checkout in `custom_nodes/` so duplicate node names or legacy patches cannot conflict. Optional ecosystem nodes register automatically when their corresponding custom-node directory is present.

## Quickstart placement modes

| Use case | Recommended node & settings |
| --- | --- |
| Load Diffusion + Text Encoder(s) + VAE + GPU/offload settings in one clean initial block | Use `UNETLoaderPipelineMultiGPU` (**Load Pipeline (MultiGPU)**, `multigpu/core`) — visually divided into **Weight**, **Text Encoder**, **VAE**, and **Sync & Auxiliary** sections with click-to-fold headers and inline sharding drawers. |
| Control GPU & offload assignments for an entire large workflow in one place | Drop `MultiGPUDevicePlan` (**MultiGPU Hardware Settings**, `multigpu/utilities`) on the canvas (`auto_sync_canvas = True`); edit any individual loader directly to pin a local override, or wire its `plan` output in API workflows. |
| Pin a UNet, encoder, VAE, or detector to another GPU or CPU (native DynamicVRAM) | Use `*MultiGPU` (`UNETLoaderMultiGPU`, `CLIPLoaderMultiGPU`, `VAELoaderMultiGPU`, `UltralyticsDetectorProviderMultiGPU`, `SAMLoaderMultiGPU`), pick `device` (`cuda:0`, `cuda:1`, `cpu`), and leave `offload_mode` on `auto`. |
| Place checkpoint UNet, CLIP, and VAE on separate devices (with optional sharding) | Use `CheckpointLoaderAdvancedMultiGPU` (or `CheckpointLoaderKJMultiGPU`) to pick `unet_device`, `clip_device`, and `vae_device` independently, and set `unet_offload_mode` / `clip_offload_mode` if sharding is needed. |
| Offload excess UNet or large VLM/CLIP layers to RAM or GPU 2 | On the same `*MultiGPU` loader, switch `offload_mode` to `virtual_vram`, pick `donor_device` (`cpu` or `cuda:1`), and set `virtual_vram_gb` (e.g. `4.0`). |
| Exact multi-device sharding | Switch `offload_mode` to `expert` and set `expert_mode_allocations` in bytes (`cuda:0,6gb;cpu,*`) or ratios (`cuda:0,60%;cuda:1,40%`). |
| Route or shard `MODEL` / `CLIP` / `VAE` from an unwrapped third-party loader | Insert `DistributeModelDisTorch2` (`multigpu/utilities`) after the loader and select `device` + `offload_mode`. |
| Pin `llama.cpp` GGUF VLMs or split MoE layers | Use `llama_cpp_model_loaderMultiGPU` with `device`, `split_mode`, `tensor_split`, and `n_cpu_moe`. |

## Node family summary

| Menu category | Active | Legacy (hidden) | Source module |
| --- | ---: | ---: | --- |
| `multigpu/core` & `multigpu/specialty` & `multigpu/utilities` | 30 | 25 | `src/loaders/pipeline.py`, `src/loaders/core_nodes.py`, `src/loaders/checkpoints.py` |
| `multigpu/ecosystem/gguf` (`ComfyUI-GGUF` / `ComfyUI-GGUF-Loader`) | 6 | 12 | `src/providers/gguf.py` |
| `multigpu/ecosystem/wanvideo` (`ComfyUI-WanVideoWrapper`) | 20 | 0 | `src/providers/wanvideo.py` |
| `multigpu/ecosystem/kjnodes` (`ComfyUI-KJNodes`) | 4 | 4 | `src/providers/kjnodes.py` |
| `multigpu/ecosystem/impact` (`Impact-Pack` & `Impact-Subpack`) | 3 | 0 | `src/providers/impact.py` |
| `multigpu/ecosystem/ausboss` (`ausboss-nodes` FlashVSR & LaMa) | 2 | 1 | `src/providers/ausboss.py` |
| `multigpu/ecosystem/kandinsky` (`ComfyUI-Kandinsky-ImageSR2`) | 1 | 1 | `src/providers/kandinsky_sr2.py` |
| `multigpu/ecosystem/vae_utils` (`ComfyUI-VAE-Utils`) | 1 | 1 | `src/providers/vae_utils.py` |
| `multigpu/ecosystem/llama_cpp` (`ComfyUI-llama-cpp_vllm`) | 1 | 0 | `src/providers/llama_cpp.py` |
| `multigpu/ecosystem/{florence2,mmaudio,pulid,ltxvideo,nf4,xlabs}` | 11 | 0 | `src/providers/optional_packs.py` |
| **Total** | **79** | **44** | **123 registered classes** |

## Documentation

- [Architecture deep dive](docs/architecture.md): how this fork layers onto ComfyUI 0.50 without global monkey-patching, with Mermaid diagrams of the subpackage topology, async execution scopes, instance routing, DisTorch2 layer planning, and ecosystem provider patterns.
- [Usage guide and node catalog](docs/README.md): DisTorch2 allocation syntax, LoRA modes, and the full node index linked to in-app `docs/web/docs/` help pages.
- [Maintenance and validation](docs/maintenance.md): hardware test matrix, verified model families, development checks, and upstream issue resolutions.
- [Hardware and platform quirks](docs/quirks.md): OCuLink eGPU (`Minisforum DEG1`) PCIe Gen 3/4 tuning, AMD AM5 `iommu=pt`, CachyOS/Linux `99-egpu-oculink-pm.rules` udev persistence, and non-P2P dual-GPU behavior.
- [Example workflows](docs/example_workflows/README.md): clean reference canvases and API templates for modern ComfyUI 0.50 pipelines.

## Credits and license

Originally created by [Alexander Dzhoganov](https://github.com/AlexanderDzhoganov) and maintained upstream by [pollockjj](https://github.com/pollockjj), with GGUF foundations by [City96](https://github.com/city96). Licensed under [GPL-3.0](LICENSE).
