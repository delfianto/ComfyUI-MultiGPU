# Maintenance and Validation

[Main README](../README.md) · [Architecture deep dive](architecture.md) · [Usage and node catalog](README.md) · [Hardware quirks](quirks.md)

## Current runtime baseline

This fork tracks **latest stable ComfyUI** on Linux in rootless Docker (`ghcr.io/delfianto/comfyui-nvidia-cuda`). All global monkey-patches on ComfyUI's model scheduler, cache clearing, and `ModelPatcher` class methods have been retired in favor of ComfyUI 0.50's native hooks.

| Component | Verified local environment |
| --- | --- |
| CPU / Host RAM | AMD Ryzen 9 9950X (16C / 32T), ~60 GiB usable system RAM |
| Primary GPU (`cuda:0`) | NVIDIA GeForce RTX 4080, 16 GB VRAM |
| Secondary / donor GPU (`cuda:1`) | NVIDIA GeForce RTX 3060, 12 GB VRAM (Minisforum DEG1 OCuLink PCIe Gen 3 x4, `3.03 GB/s`, `12.8 W` idle, `0` PCIe replays; see [quirks.md](quirks.md)) |
| Host donor storage (`cpu`) | System RAM with DynamicVRAM (`comfy-aimdo`) |
| Host OS | CachyOS Linux (`7.4.0-5-cachyos`, `iommu=pt pcie_aspm=off`), rootless Docker |
| Python / PyTorch | Python 3.14.11 (runtime) & Python 3.12 (CI), PyTorch 2.15.0+cu134 |
| ComfyUI / Frontend | ComfyUI 0.50.0 (audited against upstream `42fcf29`), frontend 1.62.3 |
| Native extensions | `comfy-kitchen` 0.2.45, `comfy-aimdo` 0.6.2 |

Apply Python changes in the live deployment with `composectl restart ai/comfyui --json`; the container bind-mounts this repository at `/data/custom_nodes/ComfyUI-MultiGPU`, so no image rebuild is needed.

---

## Development gates

Run all static and unit checks before restarting or committing:

```sh
ruff check .
ruff format --check .
basedpyright -p pyproject.toml --warnings
python -m unittest discover -s tests -v
```

To run the live ComfyUI core API contract and memory/layer-splitting audit against an installed ComfyUI tree:

```sh
# CPU-only API identity, schema parity, and stacked LoRA restoration audit (also runs in GitHub CI)
python ci/check_core_api.py /path/to/ComfyUI

# Single-GPU + CPU donor + AIMDO DynamicVRAM audit
python ci/check_core_api.py /path/to/ComfyUI --cpu-donor --aimdo

# Dual-GPU donor audit (when two idle CUDA devices are present)
python ci/check_core_api.py /path/to/ComfyUI --dual-gpu
```

Optional real-weight probes accepted by `ci/check_core_api.py` (never downloads weights):

- `--checkpoint PATH` — SD 1.5 or SDXL native vs MultiGPU output parity and independent component placement
- `--vision PATH` — standalone and embedded-checkpoint (`ImageOnlyCheckpointLoader*`, `unCLIPCheckpointLoader*`) CLIP Vision H embedding cosine similarity across GPU, CPU split, and CPU
- `--upscale-model PATH` — Spandrel `UpscaleModelLoaderMultiGPU` GPU vs CPU parity
- `--model-patch PATH` — `ModelPatchLoaderDisTorch2MultiGPU` dynamic vs CPU donor split
- `--kandinsky-sr2 PATH --kandinsky-vae PATH` — `KandinskyImageSR2Loader` DynamicVRAM vs CPU donor parity
- `--clip-probe TYPE:PATH` (repeatable) — modern ConvRot / FP8 text-encoder cosine similarity
- `--unet-probe PATH` (repeatable) — modern ConvRot / FP8 diffusion layer residency and forward parity
- `--h3-unet PATH --h3-audio PATH --h3-loras L1 L2 --stress-cycles N` — MiniMax H3 + stacked LoRA switching and zero-leak VRAM lifecycle check

GitHub Actions (`.github/workflows/quality.yml`) runs Ruff, `basedpyright`, the `unittest` suite, and `ci/check_core_api.py` against both the latest ComfyUI stable release tag and the upstream `Comfy-Org/ComfyUI` default branch every week and on every push or pull request.

---

## Source tree inventory

```text
ComfyUI-MultiGPU/
├── __init__.py                     # ComfyUI custom-node entry point & attribute facade
├── pyproject.toml                  # Ruff & basedpyright configuration
├── src/
│   ├── __init__.py                 # Package facade & registration orchestrator
│   ├── runtime/
│   │   ├── context.py              # Logging, task-local ContextVars, CUDA guards, AIMDO readiness
│   │   ├── devices.py              # Accelerator enumeration (CUDA / ROCm / XPU / MPS / DirectML / CPU)
│   │   ├── p2p.py                  # Torch + libcudart peer-access probing & cache
│   │   ├── routing.py              # route_output, OUTER_SAMPLE, _guard_codec, _guard_direct_model
│   │   ├── dynamic_traversal.py    # Iterative _load_list guard for >200-deep dynamic modules
│   │   └── diagnostics.py          # Bounded 256-sample memory snapshot reporter
│   ├── distorch/
│   │   ├── safetensors.py          # DisTorch2 allocation parser, leaf planner & ON_LOAD/ON_CLONE hooks
│   │   ├── donor_memory.py         # Cross-device donor headroom, partial CPU eviction, kitchen guard
│   │   ├── lora_policy.py          # merged / runtime / auto / native LoRA adapter policies
│   │   ├── memory_math.py          # Unique parameter storage & packed scale byte accounting
│   │   └── compatibility.py        # fixed_allocation builder & pristine static_patcher conversion
│   ├── loaders/
│   │   ├── factories.py            # V3 _normalize_provider, unified MultiGPU & legacy DisTorch factories
│   │   ├── execution.py            # Sync/async _ScopedAwaitable task-isolated execution adapter
│   │   ├── checkpoints.py          # Native comfy.sd advanced multi-device checkpoint loaders
│   │   ├── pipeline.py             # Sectioned all-in-one UNETLoaderPipelineMultiGPU (UNet/GGUF + 1-4 CLIP + VAE)
│   │   ├── core_nodes.py           # 55 core/specialty/utility mappings (MultiGPUDevicePlan, DistributeModelDisTorch2)
│   │   └── catalog.py              # NODE_DISPLAY_NAME_MAPPINGS & SEARCH_ALIASES for all 123 nodes
│   └── providers/
│       ├── __init__.py             # Optional pack table & startup summary logger
│       ├── registry.py             # Normalized custom_nodes directory matcher
│       ├── _onnx.py                # Scoped onnxruntime CUDAExecutionProvider device_id & InsightFace ctx_id
│       ├── gguf.py                 # ComfyUI-GGUF / ComfyUI-GGUF-Loader (18 nodes)
│       ├── wanvideo.py             # ComfyUI-WanVideoWrapper dynamic schema & device-scope adapters (20 nodes)
│       ├── kandinsky_sr2.py        # ComfyUI-Kandinsky-ImageSR2 V3 direct-model adapters (2 nodes)
│       ├── llama_cpp.py            # ComfyUI-llama-cpp_vllm GPU/split_mode/tensor_split/n_cpu_moe hook (1 node)
│       ├── impact.py               # Impact Pack (SAMLoader, ONNXDetector) & Subpack (Ultralytics YOLO) (3 nodes)
│       ├── vae_utils.py            # ComfyUI-VAE-Utils CustomVAELoader offload-synced adapters (2 nodes)
│       ├── kjnodes.py              # KJNodes Diffusion, V3 GGUF, VAE & 3-component Checkpoint loaders (8 nodes)
│       ├── ausboss.py              # ausboss-nodes FlashVSR 1.3B (MultiGPU + DisTorch2) & LaMa Inpaint (3 nodes)
│       └── optional_packs.py       # Florence2, MMAudio, PuLID, LTXVideo, bitsandbytes_NF4, XLabs (11 nodes)
├── docs/
│   ├── README.md                   # Usage guide, allocation syntax & complete node catalog
│   ├── architecture.md             # Deep technical architecture & Mermaid diagrams
│   ├── maintenance.md              # This maintenance & validation record
│   ├── quirks.md                   # OCuLink eGPU, AM5 IOMMU, udev & non-P2P hardware quirks
│   ├── example_workflows/          # Clean ComfyUI 0.50 UI & API reference workflows
│   └── web/
│       ├── js/multigpu_ui.js       # Progressive widget disclosure & MultiGPUDevicePlan canvas sync
│       └── docs/                   # In-app ComfyUI Help markdown (<NodeClassName>.md)
├── ci/                             # Core API audit & workflow smoke runner
├── tests/                          # Offline CPU/mock regression suite (9 test modules)
└── typings/                        # Minimal ComfyUI host stubs for basedpyright
```

---

## ComfyUI 0.50 coverage and verified models

### Core, `comfy_extras`, and ecosystem registration (92 live nodes: 47 active + 45 deprecated / 123 total: 79 active + 44 legacy)

In the active workspace deployment (`ComfyUI 0.50.0` with `ComfyUI-GGUF`, `ComfyUI-Kandinsky-ImageSR2`, `ComfyUI-llama-cpp_vllm`, `ComfyUI-Impact-Pack`, `ComfyUI-Impact-Subpack`, `ComfyUI-VAE-Utils`, `ComfyUI-KJNodes`, and `ausboss-nodes` installed), **92 MultiGPU nodes** register cleanly in `/object_info` (**47 active visible nodes** across `multigpu/{core,specialty,utilities,ecosystem/*}` plus **44 deprecated legacy aliases** under `multigpu/legacy` and upstream-deprecated `DiffusersLoaderMultiGPU`), alongside 31 dormant optional-pack nodes (`WanVideoWrapper`, `Florence2`, `MMAudio`, `PuLID`, `LTXVideo`, `NF4`, `XLabs`).

### Verification summary on RTX 4080 (`--cpu-donor --aimdo`)

| Validation target | Models / weights exercised | Result |
| --- | --- | --- |
| Core API & identity audit | ComfyUI 0.50.0 (`comfy.sd`, `model_management`, `model_patcher`, `comfy_aimdo`, `comfy_kitchen`) | Core functions keep original identities; all 52 core/`comfy_extras` schemas match native required widgets and return types. |
| Modern INT8 ConvRot CLIP encoders | `krea2` (`qwen3-vl-4b`), `fibo2` (`qwen3-vl-4b`), `moss_image` (`qwen3.5-9b`), `qwen_image` (`qwen3-vl-8b`), `ideogram4` (`qwen3-vl-8b`) | DynamicVRAM vs 1.0 GiB CPU donor split passed across all 5 encoders (`cosine similarity >= 0.99999`). |
| Modern INT8 ConvRot UNET diffusion | `krea2-raw`, `moss-image-base`, `fibo2-dev`, `qwen-image-2.1-base`, `anima-anisee-aesthetic-v2.0` | DynamicVRAM (`auto`) vs 1.0 GiB CPU donor layer residency and forward parity passed on all 5 families. |
| Checkpoints & CLIP Vision | SD 1.5 (`DreamShaper v8`), SDXL Base 1.0, standalone & embedded `clip-vision-h.safetensors` (`ImageOnly` & `unCLIP` wrappers) | Exact native CLIP/VAE parity; independent component placement passed; standalone & embedded CLIP Vision H cosine similarity `> 0.9999` across GPU, CPU donor split, and CPU (`float32` promotion). |
| Kandinsky ImageSR 2.0 | `kandinsky-imagesr-2.0-int8-convrot.safetensors` + `ae.safetensors` | 2x image super-resolution parity between DynamicVRAM and 1.0 GiB CPU donor split (`max_diff = 0.000000`). |
| Ecosystem detector & VAE providers | `bbox/face_yolov8n_v2.pt` (`UltralyticsDetectorProviderMultiGPU`), `ae.safetensors` (`VAEUtils_CustomVAELoaderMultiGPU` & `VAELoaderKJMultiGPU`) | YOLO detection verified on `cuda:0` (1.8 ms) vs `cpu` (14.9 ms); `VAEUtils` `disable_offload=True` `offload_device` sync and `VAELoaderKJ` device placement passed. |
| Specialty upscalers, flow & patches | `remacri.safetensors` (`UpscaleModelLoader`), `supir-v0f-fp16.safetensors` (`ModelPatchLoader`), synthetic V3 `RAFT` & `RIFE IFNet` | `remacri` GPU vs CPU `max_diff = 0.002408`; SUPIR CPU/dynamic/1.0 GiB split passed; RAFT & RIFE cross-device routing passed. |
| Memory lifecycle & multi-family switching stress tests | 3 alternating cycles of SD 1.5 + MiniMax H3 FL2VA + 2 stacked LoRAs (`8,581.7 MiB` peak, `0 MiB` post-cleanup); plus 2 full rounds switching across 7 families (`DreamShaper v8`, standalone + embedded `clip-vision-h`, `remacri`, `SUPIR`, `qwen3-vl-4b` INT8, `anima` INT8, `Kandinsky ImageSR 2.0` + `ae.safetensors`) | Zero VRAM growth across rounds (`0.25 MiB` cached cuBLAS/RoPE baseline in both rounds, `3,799.3 MiB` identical peak); base weights restored bit-for-bit; zero surviving `LoadedModel` or weakref leaks. |
| Physical dual-GPU regression (`--dual-gpu`) | `cuda:0` (RTX 4080) + `cuda:1` (RTX 3060 on DEG1 OCuLink Gen 3 x4): `ci/check_core_api.py --dual-gpu`, cross-GPU `anima` INT8 ConvRot (`1,124 MiB` `cuda:0` + `1,021 MiB` `cuda:1` donor), and `cuda:1` `CLIPVision` + `ae.safetensors` FLUX VAE + `UltralyticsDetectorProviderMultiGPU` (`2.5 ms`) | All dual-GPU DMA transfer checks, cross-GPU `comfy_kitchen` quantized donor forward passes, non-P2P topology detection, V3 specialty routing, and secondary-GPU codecs/detectors passed with `0` PCIe replays. |
| Prior dual-GPU generation benchmarks | Krea2 RAW FP8 + DyPE, FLUX.1-dev FP8 + DisTorch2, FLUX.2 Klein 9B, Wan Animate 2 INT8, MiniMax H3 FL2VA/REF2VA INT4/INT8, LTX-2.5 22B INT8 | All passed end-to-end sampling and decoding across RTX 4080 (`cuda:0`) + RTX 3060 (`cuda:1`) + CPU donor RAM. |

### Known untested / deferred boundaries

- **Uninstalled optional weights/packs**: Uninstalled specialty weights (DA3, MoGe, BiRefNet, SAM3D Body, standalone AudioEncoder) and uninstalled optional packs (`ComfyUI-WanVideoWrapper`, `ComfyUI-MMAudio`, `PuLID_ComfyUI`) are schema- and mock-verified in unit tests rather than live inference.
- **Packs intentionally not wrapped**: `ComfyUI-SeedVR2_VideoUpscaler` already ships native multi-GPU `device`, `offload_device`, and `blocks_to_swap` controls; `ComfyUI-RH-DLSS5` / `ComfyUI-DLSS5-Enhancer` execute external Wine/Vulkan/NVNGX RTX-40 binaries outside PyTorch tensor placement.

---

## Resolved upstream issue summary

| Upstream issue / finding | Root cause in archived upstream | Resolution in this fork |
| --- | --- | --- |
| `#183`, `#184` — DynamicVRAM recursion crash | Recursive `_load_list` overflowed Python's stack on deep transformers; upstream guard only ran after CLIP wrappers. | Iterative `_load_list` fallback in `src/runtime/dynamic_traversal.py` binds automatically to MultiGPU models deeper than 200 levels and follows clones without touching shallow core models. |
| `#185` — Second/third-run encoder corruption | Global `load_models_gpu` replacement bypassed ComfyUI 0.43+ DynamicVRAM loading contract; failed CLIP loads leaked device state. | Removed global `load_models_gpu` replacement; core handles all unsplit/DynamicVRAM loads; `_device_scope` always restores `ContextVar` state in `finally`. |
| `#186`, `#195`, `#202` — AIMDO context conflicts | Fork force-reinitialized AIMDO across devices and disturbed ComfyUI's VRAM headroom. | ComfyUI owns AIMDO initialization; `_aimdo_device_ready` probes `comfy_aimdo.control.get_devctx` read-only and falls back to static patchers per device when uninitialized. |
| `#187`, `#210`, `#216`, `#218`, `#220` — CUDA P2P probe crashes | Raw `ctypes` `libcudart` assumptions crashed on newer CUDA/driver layouts. | `src/runtime/p2p.py` prefers `torch.cuda.can_device_access_peer`, falls back safely across versioned Linux/Windows runtime candidates, and treats probe errors as non-P2P. |
| `#188`, `#200` — Florence2 schema drift & GPU 0 fallback | Hardcoded `INPUT_TYPES` drifted from upstream and omitted text-encoder selector updates. | `optional_packs.py` delegates `INPUT_TYPES()` dynamically and scopes both compute and text-encoder selectors via `override_class_offload(..., text_encoder=True)`. |
| `#189` — Wrong active CUDA device during CLIP/VAE calls | Downstream encode/decode nodes ran under `cuda:0` ambient context when codec lived on `cuda:1`. | `_guard_codec` in `src/runtime/routing.py` wraps all codec encode/decode/tiled/3D/infer methods and propagates across `.clone()`. |
| `#191` — DynamicVRAM bypassed DisTorch2 donor splits | Dynamic patchers ignored static DisTorch2 layer maps. | Fixed allocations convert dynamic patchers via `disable_dynamic=True`, `static_patcher`, or `get_non_dynamic_delegate()` while leaving `auto` / zero-budget loads on native DynamicVRAM. |
| `#196`, `#198` — Wrong byte estimates on tied/packed models | Summing `state_dict` double-counted tied embeddings, evaluated `weight_norm`, and missed quantization scales. | `src/distorch/memory_math.py` deduplicates physical storage pointers and counts packed `QuantizedTensor` scale/metadata buffers without dequantization. |
| `#203` — Async V3 node `TypeError: object tuple can't be used in await` | Loader wrappers assumed synchronous `FUNCTION` methods. | `src/loaders/execution.py` preserves coroutine signatures and isolates `ContextVar` + CUDA state across `await` boundaries via `_ScopedAwaitable`. |
| `#209` — Mixed INT4/INT8 donor OOM & recorder abort | Scheduler ignored donor GPU pressure; `comfy_kitchen` allocation recorder aborted on cross-GPU quantized metadata clones. | `src/distorch/donor_memory.py` reserves donor GPU bytes, evicts idle cross-device donor residents, and pauses allocation recording around cross-CUDA quantized `empty_like` ops. |
| `#211`, `#213`, `#219`, `#222` — DLPack / WanAnimate crashes | Obsolete custom DLPack shim conflicted with `comfy-kitchen` 0.2.37+ streams. | Retired the custom DLPack shim completely; native `comfy-kitchen` exports pass 49-frame GPU/int8 and 81-frame CPU/default runs cleanly. |
| `#182` — `deepcopy` crash on custom provider `INPUT_TYPES` | Deep-copying upstream `INPUT_TYPES()` failed on non-copyable metadata objects. | Shallow copy of top-level schema and modified `required`/`optional` maps only (`src/loaders/factories.py`). |
| Mid-startup `NODE_CLASS_MAPPINGS` replacement (`KeyError`) | `from nodes import NODE_CLASS_MAPPINGS` bound a stale dict when another pack replaced `nodes.NODE_CLASS_MAPPINGS` with a hooked dict subclass. | All lazy provider lookups resolve `import nodes; nodes.NODE_CLASS_MAPPINGS[...]` dynamically at call time. |
