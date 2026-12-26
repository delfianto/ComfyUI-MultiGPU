# ComfyUI-MultiGPU v2: upstream usage guide

Adapted from [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU).
This preserves the original usage guide and node catalog, with stale maintenance
notices removed and links adjusted for this folder. The upstream project is
archived; this personal fork is maintained for my own setup. Read the
[current README](../README.md) for its scope and disclaimer, and
[maintenance notes](MAINTENANCE.md) for tested configurations and changes.

<p align="center">
  <img src="assets/distorch_average.png" width="600">
  <br>
  <em>Free almost all of your GPU for what matters: Maximum latent space processing</em>
</p>

## The Core of ComfyUI-MultiGPU v2:
[^1]: This **enhances memory management,** not parallel processing. Workflow steps still execute sequentially, but with components (in full or in part) loaded across your specified devices. *Performance gains* come from avoiding repeated model loading/unloading when VRAM is constrained. *Capability gains* come from offloading as much of the model (VAE/CLIP/UNet) off of your main **compute** device as possible—allowing you to maximize latent space for actual computation.

1.  **Safetensors distribution**: DisTorch2 provides layer allocation for compatible `.safetensors` models.
2.  **GGUF distribution**: DisTorch2 also supports compatible GGUF loaders; performance depends on the model and hardware.
3.  **WanVideoWrapper integration**: Dedicated wrappers for selected WanVideoWrapper nodes, subject to provider compatibility.
4.  **New Model-Driven Allocation Options**: Two new intuitive model-driven Expert Modes to facilitate exact placement on all available devices - 'bytes' and 'ratio'

<h1 align="center">DisTorch: How It Works</h1>

<p align="center">
  <img src="assets/distorch2_0.gif" width="800">
  <br>
  <em>DisTorch 2.0 in Action</em>
</p>

What is DisTorch? Standing for "distributed torch", the DisTorch nodes in this custom_node provide a way of moving the static parts of your main image generation model known as the `UNet` off your main compute card to somewhere slower, but one that is not taking up space that could be better used for longer videos or more concurrent images. By selecting one or more donor devices - main CPU DRAM or another cuda/xps device's VRAM - you can select how much of the model is loaded on that device instead of your main `compute` card. Just set how much VRAM you want to free up, and DisTorch handles the rest.

### Advanced checkpoints

Choose the model, CLIP and VAE devices independently. The advanced nodes use
ComfyUI’s native checkpoint loader. Compatible settings take one pass. A separate
VAE device or different dynamic and fixed policies for the model and CLIP can
require a second pass for the affected components. Native placeholder VAEs and
missing text encoders are preserved.

For a checkpoint with CLIP Vision outputs, use the image-only or unCLIP loader
matching your workflow. DisTorch2 splits the diffusion model. Vision, text and
VAE outputs retain the native checkpoint format. See [coverage and limits](MAINTENANCE.md#checkpoint-and-model-coverage).

### Automatic placement

Set `donor_device` to `cpu` and enter `auto` in `expert_mode_allocations`.
This gives ComfyUI control of loading, patching, memory budgeting and eviction.
It uses Dynamic VRAM when supported by the loader, device and runtime. Otherwise
ComfyUI selects its usual fallback. The slider, ejection toggle and fixed-split
LoRA policy have no effect in this mode. Leaving the expert field empty with
zero virtual VRAM also keeps the original loader.

Advanced checkpoints accept `auto` separately for UNet and CLIP. Use a fixed
split if you require a particular donor budget. Existing positive budgets with
an empty expert field still select fixed placement.

### LoRA application

The checkpoint and individual loaders use the same two ComfyUI operations, load-time merging and runtime patching. For fixed splits, set `lora_mode` on the model loader. The default `merged` applies patches once during loading. Choose `runtime` to apply patches during each forward pass on compatible layers. Choose `auto` to limit runtime application to packed ComfyUI tensors and FP8 base weights. The adapter can use ordinary FP16 or BF16 weights.

Choose `native` to follow ComfyUI’s static low-VRAM policy with your fixed split. ComfyUI merges resident patches once and applies eligible donor patches on demand. Changing the allocation rebuilds that choice. Each fixed checkpoint patcher keeps its own LoRA precision setting when clones share weights. This mode does not enable Dynamic VRAM, which manages placement itself.

Runtime application avoids writing the update back into quantized storage and can cost extra time per step. Layers that change shape, lack casting support or require forced patching still merge. Native placement, including `expert_mode_allocations=auto`, follows ComfyUI’s own patch policy.

### Fixed split scheduling

ComfyUI schedules both automatic and fixed loads. A fixed split adds placement
and donor reservations to the returned patcher. Explicit ejection protects
active models. A loader without a static loading option may reload its weights
through ComfyUI’s delegate factory. Use automatic placement for a provider
that cannot reload a static model.

### Manual placement

  - **Normal Mode**: The standard `virtual_vram_gb` slider continues to let you select one donor device (like your system's RAM) to offload to. The more virtual VRAM you add, the more of the model is pushed to the donor device. Simple and effective.
  - **Expert Mode**: For connoisseurs of performance, with two Expert Modes `byte` and `ratio` that allow you to specify exactly how the *model itself* is split across all your available devices as well as the legacy `fraction` method for *your devices* to have exact allocations. These modes are all accomplished via a single, flexible text string:
    - **Bytes (Recommended)**: The most direct way to slice up your model. Inspired by Huggingface's `device_map`, you can specify the exact number of gigabytes or megabytes for each device. The wildcard `*` assigns the remainder of the model to a device, making it easy to offload. (The CPU acts as the default wildcard if none are specified.)
      - **Example**: `cuda:0,2.5gb;cpu,*` will load the first 2.50GB of the model onto `cuda:0` and the rest onto the `cpu`.
      - **Example**: `cuda:0,500mb;cuda:1,3.0g;cpu,5gb*` will put 0.50GB on `cuda:0`, 3.00GB on `cuda:1`, and 5.00GB (or the remainder) on `cpu`.
    - **Ratio**: Love the simplicity of `llama.cpp`'s `tensor_split`? This mode is for you. Specify a ratio to distribute the model across devices.
      - **Example**: `cuda:0,25%;cpu,75%` will split the model in a 1:3 ratio, loading 25% onto `cuda:0` and 75% onto the `cpu`.
      - **Example**: `cuda:0,8%;cuda:1,8%;cpu,4%` uses an 8:8:4 ratio, putting 40% of the model on `cuda:0`, 40% on `cuda:1`, and 20% on `cpu`.
    - **Fraction**: The original DisTorch expert mode. This mode splits the model based on the fraction of each device's *total VRAM* to be used.
      - **Example**: `cuda:0,0.1;cpu,0.5` will use 10% of `cuda:0`'s VRAM and 50% of the `cpu`'s RAM to hold the model.
      - **Example**: `cuda:0,0.0207;cuda:1,0.1273;cpu,0.0808` will use 2.1% of `cuda:0`'s VRAM, 12.7% of `cuda:1`'s VRAM, and 8.1% of the `cpu`'s RAM to hold the model.

## 🎯 Key Benefits
- Free up GPU VRAM instantly without complex settings
- Run larger models by offloading layers to other system RAM
- Use all your main GPU's VRAM for actual `compute` / latent processing, or fill it up just enough to suit your needs and the remaining with quick-access model blocks.
- Seamlessly distribute .safetensors and GGUF layers across multiple GPUs if available
- Allows **you** to easily shift from ___on-device speed___ to ___open-device latent space capability___ with a simple one-number change

<p align="center">
  <img src="assets/distorch_node.png" width="400">
  <br>
  <em>DisTorch Nodes with one simple number to tune its Virtual VRAM to your needs</em>
</p>

## 🚀 Compatibility
Designed for compatible safetensors and GGUF models. Node availability and
provider versions matter; the node catalog below is not a promise that every
checkpoint or third-party integration works in this fork.

This fork initializes visible CUDA devices together for comfy-aimdo. Ordinary
loaders retain DynamicVRAM on initialized devices; explicitly distributed
DisTorch2 models use the legacy patcher for donor allocation. See
[maintenance notes](MAINTENANCE.md) for details and validation limits.

⚙️ Expert users: Like .gguf or exl2/3 LLM loaders, use the expert_mode_allocations for exact allocations of model shards on as many devices as your setup has!

<p align="center">
  <img src="assets/distorch2_0.png" width="300">
  <br>
  <em>The new Virtual VRAM even lets you offload ALL of the model and still run compute on your CUDA device!</em>
</p>

## Installation

For this personal fork, follow [the current installation instructions](../README.md#installation).
The archived upstream package in ComfyUI-Manager is a separate checkout.

## Nodes

The extension automatically creates MultiGPU versions of loader nodes. Each MultiGPU node has the same functionality as its original counterpart but adds a `device` parameter that allows you to specify the GPU to use.

Currently supported nodes (automatically detected if available):

- Standard [ComfyUI](https://github.com/comfyanonymous/ComfyUI) model loaders:
  - [CheckpointLoaderAdvancedMultiGPU](web/docs/CheckpointLoaderAdvancedMultiGPU.md) / [CheckpointLoaderAdvancedDisTorch2MultiGPU](web/docs/CheckpointLoaderAdvancedDisTorch2MultiGPU.md)
  - [CheckpointLoaderSimpleMultiGPU](web/docs/CheckpointLoaderSimpleMultiGPU.md) / [CheckpointLoaderSimpleDisTorch2MultiGPU](web/docs/CheckpointLoaderSimpleDisTorch2MultiGPU.md)
  - [UNETLoaderMultiGPU](web/docs/UNETLoaderMultiGPU.md) / [UNETLoaderDisTorch2MultiGPU](web/docs/UNETLoaderDisTorch2MultiGPU.md)
  - [UNetLoaderLP](web/docs/UNetLoaderLP.md)
  - [VAELoaderMultiGPU](web/docs/VAELoaderMultiGPU.md) / [VAELoaderDisTorch2MultiGPU](web/docs/VAELoaderDisTorch2MultiGPU.md)
  - [CLIPLoaderMultiGPU](web/docs/CLIPLoaderMultiGPU.md) / [CLIPLoaderDisTorch2MultiGPU](web/docs/CLIPLoaderDisTorch2MultiGPU.md)
  - [DualCLIPLoaderMultiGPU](web/docs/DualCLIPLoaderMultiGPU.md) / [DualCLIPLoaderDisTorch2MultiGPU](web/docs/DualCLIPLoaderDisTorch2MultiGPU.md)
  - [TripleCLIPLoaderMultiGPU](web/docs/TripleCLIPLoaderMultiGPU.md) / [TripleCLIPLoaderDisTorch2MultiGPU](web/docs/TripleCLIPLoaderDisTorch2MultiGPU.md)
  - [QuadrupleCLIPLoaderMultiGPU](web/docs/QuadrupleCLIPLoaderMultiGPU.md) / [QuadrupleCLIPLoaderDisTorch2MultiGPU](web/docs/QuadrupleCLIPLoaderDisTorch2MultiGPU.md)
  - [CLIPVisionLoaderMultiGPU](web/docs/CLIPVisionLoaderMultiGPU.md) / [CLIPVisionLoaderDisTorch2MultiGPU](web/docs/CLIPVisionLoaderDisTorch2MultiGPU.md)
  - [ControlNetLoaderMultiGPU](web/docs/ControlNetLoaderMultiGPU.md) / [ControlNetLoaderDisTorch2MultiGPU](web/docs/ControlNetLoaderDisTorch2MultiGPU.md)
  - [DiffusersLoaderMultiGPU](web/docs/DiffusersLoaderMultiGPU.md) / [DiffusersLoaderDisTorch2MultiGPU](web/docs/DiffusersLoaderDisTorch2MultiGPU.md)
  - [DiffControlNetLoaderMultiGPU](web/docs/DiffControlNetLoaderMultiGPU.md) / [DiffControlNetLoaderDisTorch2MultiGPU](web/docs/DiffControlNetLoaderDisTorch2MultiGPU.md)
- WanVideoWrapper (requires [ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper)):
  - [WanVideoModelLoaderMultiGPU](web/docs/WanVideoModelLoaderMultiGPU.md)
  - [WanVideoVAELoaderMultiGPU](web/docs/WanVideoVAELoaderMultiGPU.md)
  - [WanVideoTinyVAELoaderMultiGPU](web/docs/WanVideoTinyVAELoaderMultiGPU.md)
  - [WanVideoBlockSwapMultiGPU](web/docs/WanVideoBlockSwapMultiGPU.md)
  - [WanVideoImageToVideoEncodeMultiGPU](web/docs/WanVideoImageToVideoEncodeMultiGPU.md)
  - [WanVideoEncodeMultiGPU](web/docs/WanVideoEncodeMultiGPU.md)
  - [WanVideoDecodeMultiGPU](web/docs/WanVideoDecodeMultiGPU.md)
  - [WanVideoSamplerMultiGPU](web/docs/WanVideoSamplerMultiGPU.md)
  - [WanVideoVACEEncodeMultiGPU](web/docs/WanVideoVACEEncodeMultiGPU.md)
  - [WanVideoClipVisionEncodeMultiGPU](web/docs/WanVideoClipVisionEncodeMultiGPU.md)
  - [WanVideoControlnetLoaderMultiGPU](web/docs/WanVideoControlnetLoaderMultiGPU.md)
  - [WanVideoUni3C_ControlnetLoaderMultiGPU](web/docs/WanVideoUni3C_ControlnetLoaderMultiGPU.md)
  - [WanVideoTextEncodeMultiGPU](web/docs/WanVideoTextEncodeMultiGPU.md)
  - [WanVideoTextEncodeCachedMultiGPU](web/docs/WanVideoTextEncodeCachedMultiGPU.md)
  - [WanVideoTextEncodeSingleMultiGPU](web/docs/WanVideoTextEncodeSingleMultiGPU.md)
  - [LoadWanVideoT5TextEncoderMultiGPU](web/docs/LoadWanVideoT5TextEncoderMultiGPU.md)
  - [LoadWanVideoClipTextEncoderMultiGPU](web/docs/LoadWanVideoClipTextEncoderMultiGPU.md)
  - [FantasyTalkingModelLoaderMultiGPU](web/docs/FantasyTalkingModelLoaderMultiGPU.md)
  - [Wav2VecModelLoaderMultiGPU](web/docs/Wav2VecModelLoaderMultiGPU.md) / [DownloadAndLoadWav2VecModelMultiGPU](web/docs/DownloadAndLoadWav2VecModelMultiGPU.md)
- GGUF loaders (requires [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)):
  - UNet family: [UnetLoaderGGUFMultiGPU](web/docs/UnetLoaderGGUFMultiGPU.md) / [UnetLoaderGGUFDisTorch2MultiGPU](web/docs/UnetLoaderGGUFDisTorch2MultiGPU.md)
  - UNet Advanced bundles: [UnetLoaderGGUFAdvancedMultiGPU](web/docs/UnetLoaderGGUFAdvancedMultiGPU.md) / [UnetLoaderGGUFAdvancedDisTorch2MultiGPU](web/docs/UnetLoaderGGUFAdvancedDisTorch2MultiGPU.md)
  - CLIP family: [CLIPLoaderGGUFMultiGPU](web/docs/CLIPLoaderGGUFMultiGPU.md) / [CLIPLoaderGGUFDisTorch2MultiGPU](web/docs/CLIPLoaderGGUFDisTorch2MultiGPU.md)
  - Dual CLIP: [DualCLIPLoaderGGUFMultiGPU](web/docs/DualCLIPLoaderGGUFMultiGPU.md) / [DualCLIPLoaderGGUFDisTorch2MultiGPU](web/docs/DualCLIPLoaderGGUFDisTorch2MultiGPU.md)
  - Triple CLIP: [TripleCLIPLoaderGGUFMultiGPU](web/docs/TripleCLIPLoaderGGUFMultiGPU.md) / [TripleCLIPLoaderGGUFDisTorch2MultiGPU](web/docs/TripleCLIPLoaderGGUFDisTorch2MultiGPU.md)
  - Quadruple CLIP: [QuadrupleCLIPLoaderGGUFMultiGPU](web/docs/QuadrupleCLIPLoaderGGUFMultiGPU.md) / [QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU](web/docs/QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU.md)
- XLabAI FLUX ControlNet (requires [x-flux-comfy](https://github.com/XLabAI/x-flux-comfyui)):
  - [LoadFluxControlNetMultiGPU](web/docs/LoadFluxControlNetMultiGPU.md)
- Florence2 (requires [ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2)):
  - [Florence2ModelLoaderMultiGPU](web/docs/Florence2ModelLoaderMultiGPU.md)
  - [DownloadAndLoadFlorence2ModelMultiGPU](web/docs/DownloadAndLoadFlorence2ModelMultiGPU.md)
- LTX Video Custom Checkpoint Loader (requires [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo)):
  - [LTXVLoaderMultiGPU](web/docs/LTXVLoaderMultiGPU.md)
- NF4 Checkpoint Format Loader (requires [ComfyUI_bitsandbytes_NF4](https://github.com/comfyanonymous/ComfyUI_bitsandbytes_NF4)):
  - [CheckpointLoaderNF4MultiGPU](web/docs/CheckpointLoaderNF4MultiGPU.md)
- MMAudio (requires [ComfyUI-MMAudio](https://github.com/comfyanonymous/ComfyUI-MMAudio)):
  - [MMAudioModelLoaderMultiGPU](web/docs/MMAudioModelLoaderMultiGPU.md)
  - [MMAudioFeatureUtilsLoaderMultiGPU](web/docs/MMAudioFeatureUtilsLoaderMultiGPU.md)
  - [MMAudioSamplerMultiGPU](web/docs/MMAudioSamplerMultiGPU.md)
- Pulid (requires [PuLID_ComfyUI](https://github.com/cubiq/PuLID_ComfyUI)):
  - [PulidModelLoaderMultiGPU](web/docs/PulidModelLoaderMultiGPU.md)
  - [PulidInsightFaceLoaderMultiGPU](web/docs/PulidInsightFaceLoaderMultiGPU.md)
  - [PulidEvaClipLoaderMultiGPU](web/docs/PulidEvaClipLoaderMultiGPU.md)

All MultiGPU nodes available for your install can be found in the "multigpu" category in the node menu.

## Node Documentation

Detailed technical documentation is available for all **automatically-detected core MultiGPU and DisTorch2 nodes**, covering 70+ documented nodes with comprehensive parameter details, output specifications, and DisTorch2 allocation guidance where applicable.

- **To access documentation**: Click on any core MultiGPU or DisTorch2 node in ComfyUI and select "Help" (question mark inside a circle) from the resultant menu
- **Coverage**: All standard ComfyUI loader nodes (UNet, VAE, Checkpoints, CLIP, ControlNet, Diffusers) plus popular GGUF loader variants
- **Contents**: Input parameters with data types and descriptions, output specifications, usage examples, and DisTorch2 distributed loading explanations with allocation modes and strategies
- **Note**: Documentation covers core ComfyUI-MultiGPU functionality only. Third-party custom node integrations (WanVideoWrapper, Florence2, etc.) have their own separate documentation.

## Example workflows

The original maintainer reported testing these examples on a 2x 3090 + 1060 Ti
Linux setup, a 4070 Windows 11 setup, and a 3090/1070 Ti Linux setup. These are
historical upstream results. This fork's tests use an RTX 4080 + RTX 3060; see
[maintenance notes](MAINTENANCE.md) for the models actually tested here.

### DisTorch2

<table>
  <tr>
    <td align="center">
      <a href="example_workflows/ltxvideo%20checkpointloadersimple%20distorch2.json">
        <img src="example_workflows/ltxvideo%20checkpointloadersimple%20distorch2.jpg" alt="LTX Video + CheckpointLoaderSimple (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>LTX Video + CheckpointLoaderSimple (DisTorch2)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/mochi%20checkpointloaderadvanced%20distorch2.json">
        <img src="example_workflows/mochi%20checkpointloaderadvanced%20distorch2.jpg" alt="Mochi + CheckpointLoaderAdvanced (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>Mochi + CheckpointLoaderAdvanced (DisTorch2)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/qwen_image%20unet%20clip%20distorch2.json">
        <img src="example_workflows/qwen_image%20unet%20clip%20distorch2.jpg" alt="Qwen Image UNet + CLIP (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>Qwen Image UNet + CLIP (DisTorch2)</div>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="example_workflows/qwen_image_edit_2509%20unet%20clip%20distorch2.json">
        <img src="example_workflows/qwen_image_edit_2509%20unet%20clip%20distorch2.jpg" alt="Qwen Image Edit UNet + CLIP (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>Qwen Image Edit UNet + CLIP (DisTorch2)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/wan2_2%20distorch2%20double_unet%20no_cpu.json">
        <img src="example_workflows/wan2_2%20distorch2%20double_unet%20no_cpu.jpg" alt="WanVideo 2.2 Double UNet, No CPU (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>WanVideo 2.2 Double UNet, No CPU (DisTorch2)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/wan2_2%20t2i%20lightx2v%20lora%20distorch2.json">
        <img src="example_workflows/wan2_2%20t2i%20lightx2v%20lora%20distorch2.jpg" alt="WanVideo 2.2 T2I LightX2V LoRA (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>WanVideo 2.2 T2I LightX2V LoRA (DisTorch2)</div>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="example_workflows/wan2_2%20t2v%20lightx2v%20lora%20distorch2.json">
        <img src="example_workflows/wan2_2%20t2v%20lightx2v%20lora%20distorch2.jpg" alt="WanVideo 2.2 T2V LightX2V LoRA (DisTorch2)" style="max-width:160px; max-height:160px;">
        <div>WanVideo 2.2 T2V LightX2V LoRA (DisTorch2)</div>
      </a>
    </td>
    <td></td>
    <td></td>
  </tr>
</table>

### WanVideoWrapper

<table>
  <tr>
    <td align="center">
      <a href="example_workflows/ComfyUI-WanVideoWrapper%20wanvideo_T2V.json">
        <img src="example_workflows/ComfyUI-WanVideoWrapper%20wanvideo_T2V.jpg" alt="WanVideoWrapper T2V" style="max-width:160px; max-height:160px;">
        <div>WanVideoWrapper T2V</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/ComfyUI-WanVideoWrapper%20wanvideo_1_3B%20control_lora.json">
        <img src="example_workflows/ComfyUI-WanVideoWrapper%20wanvideo_1_3B%20control_lora.jpg" alt="WanVideoWrapper 1.3B Control LoRA" style="max-width:160px; max-height:160px;">
        <div>WanVideoWrapper 1.3B Control LoRA</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/ComfyUI-WanVideoWrapper%20wanvideo2_2%20I2V%20A14B%20GGUF.json">
        <img src="example_workflows/ComfyUI-WanVideoWrapper%20wanvideo2_2%20I2V%20A14B%20GGUF.jpg" alt="WanVideoWrapper 2.2 I2V A14B GGUF" style="max-width:160px; max-height:160px;">
        <div>WanVideoWrapper 2.2 I2V A14B GGUF</div>
      </a>
    </td>
  </tr>
</table>

### MultiGPU

<table>
  <tr>
    <td align="center">
      <a href="example_workflows/flux%20unet%20dual_clip%20vae%20loaders.json">
        <img src="example_workflows/flux%20unet%20dual_clip%20vae%20loaders.jpg" alt="FLUX UNet + Dual CLIP + VAE Loaders (MultiGPU)" style="max-width:160px; max-height:160px;">
        <div>FLUX UNet + Dual CLIP + VAE Loaders (MultiGPU)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/sd15%20checkpoint%20loader%20simple.json">
        <img src="example_workflows/sd15%20checkpoint%20loader%20simple.jpg" alt="SD15 CheckpointLoaderSimple (MultiGPU)" style="max-width:160px; max-height:160px;">
        <div>SD15 CheckpointLoaderSimple (MultiGPU)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/sdxl%20checkpoint%20loader%20advanced.json">
        <img src="example_workflows/sdxl%20checkpoint%20loader%20advanced.jpg" alt="SDXL CheckpointLoaderAdvanced (MultiGPU)" style="max-width:160px; max-height:160px;">
        <div>SDXL CheckpointLoaderAdvanced (MultiGPU)</div>
      </a>
    </td>
  </tr>
</table>

### GGUF

<table>
  <tr>
    <td align="center">
      <a href="example_workflows/ComfyUI-GGUF%20flux%20unet%20dual_clip%20loaders.json">
        <img src="example_workflows/ComfyUI-GGUF%20flux%20unet%20dual_clip%20loaders.jpg" alt="FLUX UNet + Dual CLIP GGUF" style="max-width:160px; max-height:160px;">
        <div>FLUX UNet + Dual CLIP GGUF</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/ComfyUI-GGUF%20qwen_image%20unet%20distorch2%20cliploader.json">
        <img src="example_workflows/ComfyUI-GGUF%20qwen_image%20unet%20distorch2%20cliploader.jpg" alt="Qwen Image UNet DisTorch2 GGUF" style="max-width:160px; max-height:160px;">
        <div>Qwen Image UNet DisTorch2 GGUF</div>
      </a>
    </td>
    <td></td>
  </tr>
</table>

### HunyuanVideoWrapper / Florence2

<table>
  <tr>
    <td align="center">
      <a href="example_workflows/hunyuanvideo%20distorch%20DEPRECATED.json">
        <img src="example_workflows/hunyuanvideo%20distorch%20DEPRECATED.jpg" alt="HunyuanVideoWrapper DisTorch (Legacy, Deprecated)" style="max-width:160px; max-height:160px;">
        <div>HunyuanVideoWrapper DisTorch (Legacy, Deprecated)</div>
      </a>
    </td>
    <td align="center">
      <a href="example_workflows/ComfyUI-Florence2%20detailed_caption%20to%20flux.json">
        <img src="example_workflows/ComfyUI-Florence2%20detailed_caption%20to%20flux.jpg" alt="Florence2 Detailed Caption to FLUX Pipeline" style="max-width:160px; max-height:160px;">
        <div>Florence2 Detailed Caption to FLUX Pipeline</div>
      </a>
    </td>
  </tr>
</table>

## Support scope

This guide is preserved for reference. Support expectations for the personal
fork are described in [the current README](../README.md#personal-use-and-support).
The upstream [archive coordination thread](https://github.com/pollockjj/ComfyUI-MultiGPU/issues/223)
records proposed fixes and community forks; it is not an endorsement of this fork.

## Credits

Maintained by [pollockjj](https://github.com/pollockjj) until September 2026.
Originally created by [Alexander Dzhoganov](https://github.com/AlexanderDzhoganov).
With deepest thanks to [City96](https://v100s.net/).
