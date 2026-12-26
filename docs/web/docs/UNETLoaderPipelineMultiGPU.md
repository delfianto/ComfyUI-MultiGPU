# Load Pipeline (MultiGPU) (`UNETLoaderPipelineMultiGPU`)

**Category:** `multigpu/core`

All-in-one sectioned pipeline loader combining **Diffusion Weight** (`.safetensors` + `.gguf`), **1-to-4 Text Encoders** (`.safetensors` + `.gguf`), **VAE**, and **MultiGPU Hardware & Auxiliary Sync** in a single compact card outputting `(MODEL, CLIP, VAE, plan)`.

## Visual sections

1. **Weight · Diffusion**: `unet_name`, `weight_dtype` (auto-hidden for `.gguf`), `unet_device`, and `unet_offload_mode` (`auto`, `virtual_vram`, `expert` — sharding sliders expand inline).
2. **Text Encoder · CLIP**: `encoder_count` (`1`, `2`, `3`, `4`, `none`), `clip_name` (`clip_name2..4` appear inline only for multi-CLIP counts), `type`, `clip_device`, and `clip_offload_mode`.
3. **VAE · Decoder**: `vae_name` (`none` skips loading), `vae_device`, and `vae_offload_mode`.
4. **Sync & Auxiliary**: `auto_sync_canvas` and `aux_device` (syncs downstream auxiliary MultiGPU nodes such as `UltralyticsDetectorProviderMultiGPU` / `SAMLoaderMultiGPU` / `CLIPVisionLoaderMultiGPU` with zero wires).

Click any section header bar on the canvas to fold or unfold that section's hardware controls while keeping a live `device · mode` summary chip visible. Per-component memoization avoids reloading unchanged weights when tweaking another section.
