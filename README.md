# ComfyUI-MultiGPU

Personal fork of the archived [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU), redesigned around **ComfyUI 0.50+** native model scheduling, DynamicVRAM (`comfy-aimdo`), V3 `io.ComfyNode` loaders, and modern quantized diffusion, video, audio, VLM, and post-processing pipelines.

## Highlights

- **Native ComfyUI 0.50 integration without global monkey-patching**: Core selectors (`get_torch_device`, `text_encoder_device`), `load_models_gpu`, `soft_empty_cache`, and `ModelPatcher` class methods keep their original identities. Placement uses task-local `ContextVar` scopes, instance callbacks, and native patcher retargeting.
- **DynamicVRAM + DisTorch2 coexistence**: `*DisTorch2MultiGPU` nodes default to `virtual_vram_gb = 0.0` (`lora_mode = "auto"`, `eject_models = False`), preserving ComfyUI's native AIMDO DynamicVRAM path out of the box. Raising `virtual_vram_gb` or setting `expert_mode_allocations` splits cast-capable `.safetensors`, INT8/INT4 ConvRot, FP8, and GGUF layers across a compute GPU and donor VRAM or host RAM.
- **Full ComfyUI 0.50 core and `comfy_extras` coverage (52 nodes)**: Diffusion UNets, single through quadruple CLIPs, VAEs, advanced/simple/image-only/unCLIP checkpoints, ControlNets, LTXAV text & audio VAEs, native audio encoders, model patches, latent & spatial upscalers, RAFT optical flow, RIFE frame interpolation, Depth Anything 3, MoGe, background removal, and SAM3D Body.
- **Ecosystem custom-node providers (68 optional nodes across 15 packs)**: Dynamic schema-delegating adapters for `ComfyUI-GGUF`, `ComfyUI-llama-cpp_vllm`, `ComfyUI-Kandinsky-ImageSR2`, `ComfyUI-Impact-Pack`, `ComfyUI-Impact-Subpack`, `ComfyUI-VAE-Utils`, `ComfyUI-KJNodes`, `ausboss-nodes` (FlashVSR 1.3B & LaMa), `ComfyUI-WanVideoWrapper`, `ComfyUI-Florence2`, `ComfyUI-MMAudio`, `PuLID_ComfyUI`, and legacy packs (`ComfyUI-LTXVideo`, `ComfyUI_bitsandbytes_NF4`, `x-flux-comfyui`).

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
| Pin an encoder, VAE, or detector to another GPU or CPU | Use `*MultiGPU` (`CLIPLoaderMultiGPU`, `VAELoaderMultiGPU`, `UltralyticsDetectorProviderMultiGPU`, `SAMLoaderMultiGPU`) and select `device` (`cuda:0`, `cuda:1`, `cpu`). |
| Place checkpoint UNet, CLIP, and VAE on separate devices | Use `CheckpointLoaderAdvancedMultiGPU` (or `CheckpointLoaderKJMultiGPU`) to pick `unet_device`, `clip_device`, and `vae_device` independently. |
| Offload excess UNet or large VLM/CLIP layers to RAM or GPU 2 | Use `*DisTorch2MultiGPU`, pick `compute_device` (e.g. `cuda:0`), `donor_device` (`cpu` or `cuda:1`), and set `virtual_vram_gb` (e.g. `4.0`). |
| Defer completely to ComfyUI DynamicVRAM inside a DisTorch2 graph | Default out of the box (`virtual_vram_gb = 0.0` with an empty expert string), or set `donor_device` to `cpu` and `expert_mode_allocations` to `auto`. |
| Exact multi-device sharding | Use `expert_mode_allocations` in bytes (`cuda:0,6gb;cpu,*`) or ratios (`cuda:0,60%;cuda:1,40%`). |
| Pin `llama.cpp` GGUF VLMs or split MoE layers | Use `llama_cpp_model_loaderMultiGPU` with `device`, `split_mode`, `tensor_split`, and `n_cpu_moe`. |

## Node family summary

| Category | Node count | Source module |
| --- | ---: | --- |
| Core & `comfy_extras` loaders (`MultiGPU` + `DisTorch2MultiGPU` + utilities) | 52 | `src/loaders/core_nodes.py`, `src/loaders/checkpoints.py` |
| `ComfyUI-GGUF` / `ComfyUI-GGUF-Loader` (`MultiGPU`, `DisTorch2`, legacy `DisTorch`) | 18 | `src/providers/gguf.py` |
| `ComfyUI-WanVideoWrapper` | 20 | `src/providers/wanvideo.py` |
| `ComfyUI-KJNodes` (`CheckpointLoaderKJ`, `DiffusionModelLoaderKJ`, `GGUFLoaderKJ`, `VAELoaderKJ`) | 8 | `src/providers/kjnodes.py` |
| `ComfyUI-Impact-Pack` & `ComfyUI-Impact-Subpack` (`SAMLoader`, `ONNXDetectorProvider`, `UltralyticsDetectorProvider`) | 3 | `src/providers/impact.py` |
| `ausboss-nodes` (`FlashVSRUpscale` + `DisTorch2`, `LaMaInpaint`) | 3 | `src/providers/ausboss.py` |
| `ComfyUI-Kandinsky-ImageSR2` (`MultiGPU` + `DisTorch2`) | 2 | `src/providers/kandinsky_sr2.py` |
| `ComfyUI-VAE-Utils` (`CustomVAELoader` `MultiGPU` + `DisTorch2`) | 2 | `src/providers/vae_utils.py` |
| `ComfyUI-llama-cpp_vllm` (`llama_cpp_model_loaderMultiGPU`) | 1 | `src/providers/llama_cpp.py` |
| Optional third-party packs (`Florence2`, `MMAudio`, `PuLID`, `LTXVideo`, `NF4`, `XLabs`) | 11 | `src/providers/optional_packs.py` |

## Documentation

- [Architecture deep dive](docs/architecture.md): how this fork layers onto ComfyUI 0.50 without global monkey-patching, with Mermaid diagrams of the subpackage topology, async execution scopes, instance routing, DisTorch2 layer planning, and ecosystem provider patterns.
- [Usage guide and node catalog](docs/README.md): DisTorch2 allocation syntax, LoRA modes, and the full node index linked to in-app `docs/web/docs/` help pages.
- [Maintenance and validation](docs/maintenance.md): hardware test matrix, verified model families, development checks, and upstream issue resolutions.
- [Hardware and platform quirks](docs/quirks.md): OCuLink eGPU (`Minisforum DEG1`) PCIe Gen 3/4 tuning, AMD AM5 `iommu=pt`, CachyOS/Linux `99-egpu-oculink-pm.rules` udev persistence, and non-P2P dual-GPU behavior.
- [Example workflows](docs/example_workflows/README.md): clean reference canvases and API templates for modern ComfyUI 0.50 pipelines.

## Credits and license

Originally created by [Alexander Dzhoganov](https://github.com/AlexanderDzhoganov) and maintained upstream by [pollockjj](https://github.com/pollockjj), with GGUF foundations by [City96](https://github.com/city96). Licensed under [GPL-3.0](LICENSE).
