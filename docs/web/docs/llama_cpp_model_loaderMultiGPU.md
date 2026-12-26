# llama_cpp_model_loaderMultiGPU

Wraps `ComfyUI-llama-cpp_vllm` to pin C++ `llama.cpp` GGUF language/vision models and multimodal projectors to a specific GPU or CPU, or split layers/MoE experts across devices. Placement survives lazy reloads after `force_offload=True` or `unload_all_models()`.

- **Category**: `multigpu/llama-cpp-vlm`
- **Upstream / source**: `ComfyUI-llama-cpp_vllm` (`src/providers/llama_cpp.py`)

## Inputs

| Parameter | Type | Description |
| --- | --- | --- |
| `model` | `COMBO` | GGUF VLM/LLM model file. |
| `mmproj` | `COMBO` | Optional multimodal vision projector GGUF (`None` for text-only). |
| `chat_handler` | `COMBO` | Multimodal chat template handler (e.g. `Qwen3-VL`). |
| `n_ctx` | `INT` | Context window token capacity. |
| `vram_limit` | `INT` | Provider VRAM budget (`-1` for all layers). |
| `device` | `COMBO` | Target primary GPU (`cuda:0`, `cuda:1`) or `cpu` (`n_gpu_layers=0` and `ChatHandler(use_gpu=False)`). |
| `split_mode` | `COMBO` | `auto` (single-GPU unless `tensor_split` is set), `none`, `layer`, `row`, or `tensor`. |
| `tensor_split` | `STRING` | Comma-separated multi-GPU weights (e.g. `30,70` or `0,1`). Empty pins all GPU layers to `device`. |
| `n_cpu_moe` | `INT` | Number of Mixture-of-Experts layers to offload to host RAM (`0` keeps native placement). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `llama_model` | `LLAMACPPMODEL` | Placement-tagged `llama.cpp` configuration handle. |
