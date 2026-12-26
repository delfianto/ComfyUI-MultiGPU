# ComfyUI-MultiGPU Architecture

[Main README](../README.md) · [Usage and node catalog](README.md) · [Maintenance and validation](maintenance.md) · [Hardware quirks](quirks.md)

This document explains the internal design of this fork: what changed from the archived upstream implementation, how placement and distributed memory cooperate with **ComfyUI 0.50+** native scheduling and DynamicVRAM (`comfy-aimdo`), and why certain third-party custom-node ecosystems require dedicated provider adapters.

---

## 1. From Global Monkey-Patching to Instance-Scoped Placement

The archived `pollockjj/ComfyUI-MultiGPU` implementation was written for pre-0.35 ComfyUI. To steer models onto secondary GPUs or split layers across devices, it replaced global functions on `comfy.model_management` and methods on `comfy.model_patcher.ModelPatcher` at import time, duplicated ComfyUI's checkpoint loader in a standalone 430-line module, forced every wrapped model onto a static patcher, and copied 1,650 lines of hardcoded `WanVideoWrapper` schemas.

As ComfyUI introduced native DynamicVRAM (`comfy-aimdo`), quantized `QuantizedTensor` dispatch (`comfy-kitchen`), async V3 `io.ComfyNode` definitions, and updated `ModelPatcher` lifecycle hooks (`CallbacksMP` and `WrappersMP`), global monkey-patching caused recurring regressions:

- Replacing `load_models_gpu` and `soft_empty_cache` defeated ComfyUI's native DynamicVRAM pin budgets, dependency ordering, and partial unload logic even in graphs that contained **zero** MultiGPU nodes.
- Mutating module-global `current_device` without task isolation leaked device state across `async def` V3 node `await` boundaries.
- Duplicating checkpoint detection and state-dict loading broke whenever ComfyUI added new architectures (Krea2, MOSS Image, Fibo2, MiniMax H3, LTX-2.5, Qwen Image 2.1, Anima, Ideogram 4).
- Subclassing V3 `io.ComfyNode` classes directly failed to expose `device` widgets in `/object_info` because ComfyUI's `server.py` short-circuits `issubclass(obj_class, _ComfyNodeInternal)` to `GET_NODE_INFO_V1()`, ignoring `INPUT_TYPES()` overrides.

### Architectural comparison

| Subsystem | Archived upstream (`pollockjj`) | Current ComfyUI 0.50+ fork |
| --- | --- | --- |
| Core device selectors | Globally monkey-patched `mm.get_torch_device` and `mm.text_encoder_device`. | Untouched core functions; task-local `ContextVar`s + `torch.cuda.set_device` guards + native patcher retargeting. |
| Model scheduler & cache | Replaced `mm.load_models_gpu` and `mm.soft_empty_cache` globally. | Core `load_models_gpu` and `soft_empty_cache` untouched; DisTorch2 hooks bind per-patcher via `CallbacksMP.ON_LOAD` / `ON_CLONE`. |
| DynamicVRAM (`comfy-aimdo`) | Forced static patchers everywhere, disabling DynamicVRAM. | Unsplit loaders and `expert_mode_allocations=auto` keep native DynamicVRAM; static conversion runs only for fixed donor splits or non-AIMDO devices. |
| Checkpoint loading | Custom 430-line state-dict detection, dtype, and tokenizer loader. | Delegates to `comfy.sd.load_checkpoint_guess_config`, preserving native model detection, conversion, and reload factories. |
| V3 `io.ComfyNode` support | Assumed synchronous V1 `INPUT_TYPES` classes. | `_normalize_provider` adapts sync/async V3 schemas to V1 classes; `_ScopedAwaitable` isolates device state across `await` yields. |
| LoRA patching on split models | Four custom patching paths with shared global loader state. | Consolidated around ComfyUI's native weight-adapter APIs (`merged`, `runtime`, `auto`, `native`) with per-patcher metadata. |
| Third-party node schemas | Hardcoded `INPUT_TYPES` copies (1,650 lines for WanVideo alone). | Lazy runtime lookup via `nodes.NODE_CLASS_MAPPINGS` and shallow `INPUT_TYPES()` delegation. |

```mermaid
flowchart LR
    subgraph Legacy["Archived Upstream Approach (Global Mutation)"]
        L1["Import MultiGPU"] --> L2["Monkey-patch comfy.model_management"]
        L1 --> L3["Monkey-patch ModelPatcher class"]
        L2 --> L4["Affects ALL nodes globally"]
        L3 --> L5["Breaks DynamicVRAM and V3 async"]
    end

    subgraph Modern["Current Fork Approach (Instance-Scoped on ComfyUI 0.50)"]
        M1["MultiGPU Node Call"] --> M2["Task-local ContextVar + CUDA Guard"]
        M2 --> M3["Delegate Loading to Native ComfyUI / Provider"]
        M3 --> M4["Attach Instance Hooks (OUTER_SAMPLE / ON_LOAD / Codec Guard)"]
        M4 --> M5["Native Scheduler & DynamicVRAM Intact"]
    end
```

---

## 2. Subpackage Topology (`src/`)

The runtime is split into four single-responsibility subpackages behind a thin facade in `src/__init__.py` (re-exported by the repository-root `__init__.py` for ComfyUI custom-node discovery):

```mermaid
flowchart TD
    Entry["__init__.py & src/__init__.py (Public Facade)"]

    subgraph Loaders["src/loaders/ (Core & comfy_extras Wrappers)"]
        CN["core_nodes.py & pipeline.py (55 Core, Pipeline, Specialty & Utility Mappings)"]
        CK["checkpoints.py (Independent UNet / CLIP / VAE Placement)"]
        FA["factories.py (Unified MultiGPU + Legacy DisTorch Factories)"]
        CA["catalog.py (Display Names & Search Aliases)"]
        EX["execution.py (Sync/Async _ScopedAwaitable Adapter)"]
    end

    subgraph Providers["src/providers/ (Ecosystem Custom-Node Integrations)"]
        PR["__init__.py & registry.py (Module Discovery)"]
        PG["gguf.py · wanvideo.py · kandinsky_sr2.py · llama_cpp.py"]
        PI["impact.py · vae_utils.py · kjnodes.py · ausboss.py"]
        PO["optional_packs.py · _onnx.py"]
    end

    subgraph DisTorch["src/distorch/ (Distributed Layer Storage)"]
        DS["safetensors.py (Layer Planner & Patcher Hooks)"]
        DD["donor_memory.py (Donor Reservation & Partial Eviction)"]
        DL["lora_policy.py (merged / runtime / auto / native)"]
        DM["memory_math.py (Deduplicated Storage & Packed Scales)"]
        DC["compatibility.py (Static Patcher Conversion)"]
    end

    subgraph Runtime["src/runtime/ (Device State & Instance Guards)"]
        RC["context.py (ContextVars, CUDA Guards, AIMDO Probe)"]
        RR["routing.py (route_output, Codec & Direct-Model Guards)"]
        RD["devices.py · p2p.py · diagnostics.py"]
        RT["dynamic_traversal.py (Iterative Deep-Graph _load_list)"]
    end

    Core["ComfyUI 0.50 Core (comfy.sd, model_management, model_patcher, comfy_aimdo, comfy_kitchen)"]

    Entry --> Loaders
    Entry --> Providers
    Providers --> Loaders
    Providers --> DisTorch
    Providers --> Runtime
    Loaders --> DisTorch
    Loaders --> Runtime
    DisTorch --> Runtime
    Runtime --> Core
    DisTorch --> Core
    Loaders --> Core
```

| Subpackage | Modules | Responsibility |
| --- | --- | --- |
| `src/runtime/` | `context.py`, `devices.py`, `p2p.py`, `routing.py`, `dynamic_traversal.py`, `diagnostics.py` | Task-local device `ContextVar`s, `torch.cuda.set_device` scopes, AIMDO context readiness checks, CUDA P2P probing, instance-level output routing, and non-recursive `_load_list` fallback for models deeper than 200 levels. |
| `src/distorch/` | `safetensors.py`, `donor_memory.py`, `lora_policy.py`, `memory_math.py`, `compatibility.py` | Unique parameter/scale byte accounting, allocation-string parsing, leaf-module assignment across compute and donor devices, donor VRAM eviction, partial CPU eviction, cross-GPU quantized metadata allocation guards, and LoRA policy selection. |
| `src/loaders/` | `pipeline.py`, `factories.py`, `execution.py`, `checkpoints.py`, `core_nodes.py`, `catalog.py` | V3-to-V1 node normalization, unified sectioned `UNETLoaderPipelineMultiGPU`, `*MultiGPU` `offload_mode` sharding, centralized `MultiGPUDevicePlan` (`MULTIGPU_PLAN`) + `DistributeModelDisTorch2` utilities, `NODE_DISPLAY_NAME_MAPPINGS` & `SEARCH_ALIASES`, task-isolated sync/async execution, multi-pass independent checkpoint placement, and registration of all 55 core, `comfy_extras`, and utility nodes. |
| `src/providers/` | `registry.py`, `_onnx.py`, `gguf.py`, `wanvideo.py`, `kandinsky_sr2.py`, `llama_cpp.py`, `impact.py`, `vae_utils.py`, `kjnodes.py`, `ausboss.py`, `optional_packs.py` | Tolerant directory discovery and isolated adapters for 15 third-party custom-node packs whose loaders or inference loops bypass standard `ModelPatcher` placement. |

---

## 3. Loader Factory & Async Execution Lifecycle (`src/loaders/`)

### V3 `io.ComfyNode` normalization (`_normalize_provider`)

Modern `comfy_extras` nodes (`LTXAVTextEncoderLoader`, `LTXVAudioVAELoader`, `AudioEncoderLoader`, `LatentUpscaleModelLoader`, `OpticalFlowLoader`, `FrameInterpolationModelLoader`, `LoadDA3Model`, `LoadMoGeModel`, `LoadBackgroundRemovalModel`, `SAM3DBody_Loader`) and third-party V3 nodes (`KandinskyImageSR2Loader`, `GGUFLoaderKJ`) inherit from ComfyUI's `_ComfyNodeInternal`.

When ComfyUI builds `/object_info`, `server.py` checks `issubclass(obj_class, _ComfyNodeInternal)` and calls `GET_NODE_INFO_V1()`, which reads `define_schema()` directly and ignores any `INPUT_TYPES()` override on a subclass. `_normalize_provider` wraps V3 classes in a clean V1 base class (`object`) that:

1. Delegates `INPUT_TYPES()` dynamically to `cls.INPUT_TYPES()` so shallow widget extensions (`device`, `compute_device`, `virtual_vram_gb`, `donor_device`, `expert_mode_allocations`, `lora_mode`) appear in `/object_info`.
2. Preserves `execute` parameter signatures (so `inspect.signature` detects options such as `disable_dynamic`).
3. Dispatches synchronously to `cls.EXECUTE_NORMALIZED` or asynchronously to `await cls.EXECUTE_NORMALIZED_ASYNC`, unpacking `io.NodeOutput.args` back into a standard ComfyUI tuple.

### In-place widget preservation and shallow schema copying

- **Shallow map isolation**: `_device_inputs` copies only the top-level dict and the modified `required` or `optional` sub-dict. Provider metadata containing non-deepcopyable objects (locks, closures, custom sentinels) is never passed through `copy.deepcopy`.
- **In-place `device` replacement**: Loaders that already declare a narrow `required["device"]` (such as `CLIPLoader`'s `["default", "cpu"]` or `VAELoaderKJ`'s `["main_device", "cpu"]`) have `required["device"]` upgraded in place to the full `get_device_list()` (`["cpu", "cuda:0", "cuda:1", ...]`), preserving exact canvas widget order without creating a duplicate optional `device` socket.
- **Unified `offload_mode`, centralized `MultiGPUDevicePlan`, & progressive disclosure (`docs/web/js/multigpu_ui.js`)**: `ModelPatcher`-backed `*MultiGPU` loaders append `offload_mode` (`["auto", "virtual_vram", "expert"]`, default `"auto"`) plus `virtual_vram_gb`, `donor_device`, `expert_mode_allocations`, `eject_models`, conditional `lora_mode`, and a non-widget optional `plan` (`MULTIGPU_PLAN`) socket *after* `device` so positional `widgets_values` in existing workflows remain unchanged. On the ComfyUI 0.50 frontend, `multigpu_ui.js` toggles `widget.hidden` and zero-height `computeSize` without splicing `node.widgets`, and live-syncs unpinned loaders across the canvas from `MultiGPUDevicePlan` (`auto_sync_canvas = True`) while automatically pinning local overrides (`node.properties.mgpu_pin_local = true`) whenever an individual loader's placement widget is edited directly. Legacy `*DisTorch2MultiGPU`, `*DisTorchMultiGPU`, and `UNetLoaderLP` classes carry `DEPRECATED = True` under `multigpu/legacy`.

### Async state isolation (`_ScopedAwaitable`)

```mermaid
sequenceDiagram
    participant Exec as ComfyUI Async Executor
    participant Wrap as _ScopedAwaitable (execution.py)
    participant Ctx as ContextVars & CUDA Device
    participant Prov as Async V3 Provider
    participant Route as route_output (routing.py)

    Exec->>Wrap: await node.override(*args, device="cuda:1")
    Wrap->>Ctx: Save ambient state (cuda:0), apply task state (cuda:1)
    Wrap->>Prov: Start provider coroutine
    Prov-->>Wrap: yield pending awaitable (I/O or async load)
    Wrap->>Ctx: Snapshot task state (cuda:1), restore ambient (cuda:0)
    Wrap-->>Exec: yield pending awaitable (sibling tasks see clean cuda:0)
    Exec->>Wrap: Resume with result
    Wrap->>Ctx: Re-apply task state (cuda:1)
    Prov-->>Wrap: Return (patcher,)
    Wrap->>Route: route_output(patcher, target="cuda:1")
    Route-->>Wrap: Retargeted & guarded output
    Wrap->>Ctx: Restore ambient state (cuda:0)
    Wrap-->>Exec: Return (routed_patcher,)
```

---

## 4. Instance-Scoped Runtime Routing (`src/runtime/routing.py`)

Because global `mm.get_torch_device()` still returns ComfyUI's primary GPU (`cuda:0`), a model placed on `cuda:1` or `cpu` must carry its own execution guard on the returned instance so downstream nodes execute on the model's actual `load_device` without manual device plumbing.

`route_output()` inspects each loader return value and attaches one of three non-invasive instance guards:

```mermaid
flowchart TD
    Out["Loader Return Value"] --> CheckDyn{"patcher.is_dynamic() and (cpu or non-AIMDO GPU)?"}
    CheckDyn -- "Yes" --> Static["static_patcher(): reload via native delegate or reuse pristine unloaded weights"]
    CheckDyn -- "No" --> Retarget["Retarget patcher.load_device & sync wrapper .device / .load_device"]
    Static --> Retarget

    Retarget --> Kind{"Output Category"}
    Kind -- "Diffusion ModelPatcher" --> Outer["WrappersMP.OUTER_SAMPLE -> _sample_on_device()"]
    Kind -- "Codec Wrapper (CLIP / VAE / Audio / MoGe / BiRefNet)" --> Codec["_guard_codec() on encode/decode/infer + clone() propagation"]
    Kind -- "Direct-Call Patcher (DA3 / OpticalFlow / SAM3D / LatentUpscale / KandinskySR2)" --> Direct["_guard_direct_model() on model.forward / run_inference"]

    Outer --> Scope["Enter multigpu_runtime_device_guard(load_device) + allocation_scope(patcher)"]
    Codec --> Scope
    Direct --> Trans["Translate caller tensors (cuda:0 -> load_device) -> Scope -> Translate outputs back"]
```

1. **Standard diffusion `ModelPatcher` (`WrappersMP.OUTER_SAMPLE`)**: Registers `_sample_on_device` via `patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "multigpu.device", ...)`. Every `KSampler` / `SamplerCustomAdvanced` run automatically enters `multigpu_runtime_device_guard(patcher.load_device)` and DisTorch2's `allocation_scope(patcher)`.
2. **Codec wrappers (`_guard_codec`)**: Wraps instance methods (`encode_from_tokens_scheduled`, `encode_from_tokens`, `encode`, `decode`, `encode_tiled`, `decode_tiled`, `decode_tiled_3d`, `encode_image`, `encode_audio`, `generate_abc`, `resample_latent`, `infer`) and `clone()` so text encoders, image/video/audio VAEs, and vision encoders always switch the active CUDA context to their assigned device and restore it on exit or exception.
3. **Direct-call specialty patchers (`_guard_direct_model`)**: Several newer ComfyUI 0.50 specialty nodes (`DA3Inference`, `VOIDWarpedNoise` / `RaftOpticalFlow`, `SAM3DBody_Predict`, `HunyuanVideo15LatentUpscaleWithModel`, `KandinskyImageSR2Upscale`) return a `ModelPatcher` from their loader, call `mm.load_models_gpu([patcher])`, and then invoke `patcher.model(...)` or `patcher.model.diffusion_model(...)` directly with tensors allocated on `mm.get_torch_device()` (`cuda:0`), completely bypassing `OUTER_SAMPLE`. `_guard_direct_model` wraps the inner `forward` / `run_inference` method, translates incoming `cuda:0` tensors to `patcher.load_device`, runs inside `allocation_scope(patcher)`, and translates output tensors back to the caller's device while leaving CPU metadata and recurrent state attributes untouched.

### Pristine static conversion without double disk reads

Explicit DisTorch2 splits, `cpu` targets, and secondary GPUs without an initialized `comfy-aimdo` context require a static `ModelPatcher` rather than a `DynamicVRAM` patcher. When a loader supports `disable_dynamic=True`, the DisTorch2 factory passes it directly. Otherwise:

- If the returned dynamic patcher is **pristine** (`cached_patcher_init is None`, `patches` empty, `loaded_size() == 0` — common in specialty V3 loaders), `static_patcher()` clones the unloaded module directly into a static `CoreModelPatcher` in memory with zero extra disk I/O. When a dynamic `VAE` is converted to static or retargeted to `cpu`, `static_output()` and `route_output()` also synchronize automatic `vae_dtype` and cast lazy `first_stage_model` weights to `vae_dtype` so non-dynamic execution never mismatches `bfloat16` activations against raw `float16` checkpoint storage.
- If the patcher already carries a reload factory (`get_non_dynamic_delegate`), `static_output()` invokes ComfyUI's native delegate to construct a clean static patcher.

---

## 5. DisTorch2 Distributed Layer Planner & Donor Memory (`src/distorch/`)

DisTorch2 distributes a single large model across a fast **compute device** (for activations and resident hot layers) and one or more **donor devices** (host RAM or a secondary GPU) at module granularity.

```mermaid
flowchart LR
    M["Static ModelPatcher"] --> S["memory_math.py: Deduplicate physical parameter & packed scale storage"]
    S --> P["safetensors.py: Parse virtual_vram_gb or expert_mode_allocations (bytes / ratio / fraction)"]
    P --> E["Filter cast-capable leaves (comfy_cast_weights=True); pin embeddings, norms & CLIP heads to compute"]
    E --> A["Assign leaf blocks across compute & donor budgets"]
    A --> H["Bind CallbacksMP.ON_LOAD & ON_CLONE (weakref instance hooks)"]
    H --> R["donor_memory.py: Reserve compute + GPU donor headroom, partial CPU eviction, cross-GPU kitchen guard"]
```

### Key technical invariants

- **Physical byte accounting (`memory_math.py`)**: Naive `state_dict()` summing double-counts tied weights (such as LLM input/output embeddings), evaluates `weight_norm` parametrizations prematurely, and misses quantization scale tensors on `comfy_kitchen` INT8/INT4 ConvRot `QuantizedTensor` objects. `memory_math` tracks unique underlying storage pointers (`data_ptr` / untyped storage identity) and includes packed scale/zero-point metadata bytes without dequantizing tensors.
- **Cast-capable leaf eligibility & exact byte quotas (`safetensors.py`)**: Only modules using ComfyUI's cast-aware operations (`supports_donor(module) == True`, e.g. `comfy.ops.manual_cast` / `disable_weight_init` / `GGMLOps` / `QuantizedTensor` layers) can stream weights from a donor device to the compute GPU during each layer's forward pass. Non-cast layers, small norms/embeddings, and CLIP embedding heads (`patcher.is_clip = True`) stay pinned on the compute device. Byte, ratio, and virtual-VRAM specifications preserve exact byte quotas directly (avoiding fractional round-trip truncation on large-RAM hosts) and log CUDA P2P topology (`p2p_registry.can_access_peer`) when splitting across GPUs.
- **Scheduler visibility & partial eviction (`donor_memory.py`)**:
  - A split patcher overrides `model_size()` and `loaded_size()` on that instance so ComfyUI's scheduler sees **only the compute-device footprint**, preventing false OOM evictions when 8+ GiB of layers sit in host RAM.
  - Under small VRAM pressure on CPU-donor splits, partial eviction moves unpatched `supports_donor`-eligible compute layers to RAM first before allowing core to detach the entire model.
  - For GPU-to-GPU donor splits (`cuda:0` compute + `cuda:1` donor), `donor_memory` explicitly reserves pending bytes on `cuda:1`, evicts idle donor residents across devices, and pauses `comfy_kitchen` native allocation recording during cross-GPU quantized metadata `empty_like` clones (preventing C++ allocator stream/device aborts).
- **Consolidated LoRA modes (`lora_policy.py`)**:
  - `auto` (default): uses `runtime` automatically for packed quantized (`QuantizedTensor`, INT4/INT8 ConvRot) and FP8 base layers while merging standard FP16/BF16 layers.
  - `merged`: merges adapter deltas into weights at load time.
  - `runtime`: keeps base weights intact and evaluates eligible adapter deltas per forward pass.
  - `native`: delegates resident/offloaded adapter merging vs runtime hooks to ComfyUI's native static low-VRAM policy.

---

## 6. Third-Party Ecosystem Provider Patterns (`src/providers/`)

Custom-node packs need dedicated modules under `src/providers/` only when they bypass ComfyUI's `ModelPatcher` + `OUTER_SAMPLE` contract. Packs that already expose full GPU/block-swap selectors (such as `ComfyUI-SeedVR2_VideoUpscaler`) or consume standard `MODEL`/`CLIP`/`VAE` inputs (such as `ComfyUI-DyPE` or `ComfyUI-MOSSImageTextEncoder`) need no wrapper.

### Why all providers resolve `nodes.NODE_CLASS_MAPPINGS` lazily

ComfyUI loads `custom_nodes/` in filesystem directory order, and certain utility extensions (for example `comfyui-clean-save-names`) replace `nodes.NODE_CLASS_MAPPINGS` with a custom dict subclass mid-startup. Importing `from nodes import NODE_CLASS_MAPPINGS` at module load time captures a stale dictionary reference that misses packs loaded afterward. Every provider in `src/providers/` therefore resolves `nodes.NODE_CLASS_MAPPINGS[name]` lazily inside `INPUT_TYPES()` and execution methods.

### Five provider integration patterns

| Pattern | Used by | How it works |
| --- | --- | --- |
| **1. Lazy V1/V3 `ModelPatcher` proxy** | `gguf.py`, `kandinsky_sr2.py`, `vae_utils.py`, `kjnodes.py` | Delegates `INPUT_TYPES()` and loading lazily to the upstream node class, then feeds the returned `ModelPatcher` / `CLIP` / `VAE` through `factories.py` (`override_class` and `DisTorch2`). `vae_utils.py` additionally re-synchronizes `offload_device = load_device` when `disable_offload=True` without overriding DisTorch2 CPU donors, and `CheckpointLoaderKJ` adds independent `clip_device` / `vae_device` routing. |
| **2. Scoped module-local `mm` / `device` proxy** | `wanvideo.py`, `impact.py` (`SAMLoader`), `ausboss.py` (`LaMaInpaint`) | Upstream stores `device = mm.get_torch_device()` or calls `comfy.model_management.get_torch_device()` directly inside custom inference loops. An `ExitStack` + `RLock` context manager temporarily binds a lightweight proxy (`_DeviceModule` / `_ComfyModuleProxy` / `comfy_torch_device`) on the provider's own Python modules only for the duration of the call, restoring original attributes on exit without touching ComfyUI's global `comfy.model_management`. For `SAMLoaderMultiGPU`, instance methods on classic `SAMWrapper`, `SAM2Wrapper`, and `SAM3Wrapper` (`ModelPatcher` + tracker) are bound to that scope. |
| **3. Per-instance callable model proxy** | `impact.py` (`UltralyticsDetectorProvider`) | Impact Subpack's `UltraBBoxDetector` and `UltraSegmDetector` call `subcore.predict(self.bbox_model, image, conf, device="")`, leaving Ultralytics YOLO on `cuda:0` during `FaceDetailer` runs. `UltralyticsDetectorProviderMultiGPU` wraps each detector instance's `.bbox_model` in `_PlacedCallableModel`, injecting `device=target` and `multigpu_runtime_device_guard` on every detection call with zero global state. |
| **4. Scoped ONNX Runtime & InsightFace `device_id` injection** | `_onnx.py` (`ONNXDetectorProvider`, `PulidInsightFaceLoader`) | Upstream either hardcodes `providers=["CPUExecutionProvider"]` (Impact `impact_onnx.py`) or passes `"CUDAExecutionProvider"` without a `device_id` (locking ONNX to GPU 0). `onnx_device_scope` temporarily intercepts `onnxruntime.InferenceSession` to inject `[("CUDAExecutionProvider", {"device_id": N}), "CPUExecutionProvider"]` (or CPU-only for `cpu`) and pins InsightFace `FaceAnalysis.prepare(ctx_id=N)`. |
| **5. External C++ singleton & fused load-execute hooks** | `llama_cpp.py`, `ausboss.py` (`FlashVSRUpscale`) | `ComfyUI-llama-cpp_vllm` manages a C++ `llama_cpp.Llama` singleton (`LLAMA_CPP_STORAGE`) outside PyTorch that reloads lazily after `force_offload=True`; `llama_cpp.py` hooks `LLAMA_CPP_STORAGE.load_model` and embeds `_mgpu_placement` (`main_gpu`, `split_mode`, `tensor_split`, `n_cpu_moe`, multimodal `ChatHandler(use_gpu=...)`) into the config dict so lazy reloads preserve placement. `AusBossFlashVSRUpscale` constructs and caches a 1.3B Wan 2.1 `manual_cast` transformer inside the execution node; `ausboss.py` invalidates `_loaded` on device/allocation changes, retargets the internal `ModelPatcher`, and supports full DisTorch2 donor layer splitting during video super-resolution. |
