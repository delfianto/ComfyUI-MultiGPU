# Distribute Model / CLIP / VAE (DisTorch2)

Composable post-loader placement and DisTorch2 layer-sharding utility (`multigpu/utilities`) for `MODEL`, `CLIP`, and `VAE` outputs from native or third-party loaders.

## Inputs

- **`device`**: Primary compute device (`cuda:0`, `cuda:1`, `cpu`, etc.) for connected components.
- **`offload_mode`**:
  - `auto`: Routes connected components to `device` using ComfyUI native placement / DynamicVRAM without a fixed layer split.
  - `virtual_vram` *(default)*: Offloads `virtual_vram_gb` of cast-capable layers onto `donor_device`.
  - `expert`: Applies an explicit DisTorch2 byte or percentage allocation string (`expert_mode_allocations`).
- **`virtual_vram_gb`**: Offload budget in GiB when `offload_mode` is `virtual_vram`.
- **`donor_device`**: Secondary GPU or `cpu` hosting offloaded DisTorch2 layers.
- **`model` / `clip` / `vae`** *(optional)*: Connect any combination of upstream components; unconnected slots return `None`.
- **`expert_mode_allocations`** *(optional)*: Explicit DisTorch2 byte or ratio split (for example `cuda:0,8gb;cuda:1,4gb;cpu,*`).
- **`eject_models`** *(optional)*: Evict unrelated resident models on target/donor GPUs before loading the split.
- **`lora_mode`** *(optional)*: LoRA application policy (`auto`, `runtime`, `merged`, `native`) for sharded `MODEL` and `CLIP` patchers.

## Outputs

- **`model`** (`MODEL`), **`clip`** (`CLIP`), **`vae`** (`VAE`) routed to `device` with optional DisTorch2 sharding applied on cloned patchers.
