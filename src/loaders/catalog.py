"""Centralized human-readable display names and search aliases for MultiGPU nodes."""

from typing import Any

DISPLAY_NAMES: dict[str, str] = {
    # Core loaders (multigpu/core)
    "UNETLoaderPipelineMultiGPU": "Load Pipeline (MultiGPU)",
    "CheckpointLoaderSimpleMultiGPU": "Load Checkpoint (MultiGPU)",
    "CheckpointLoaderAdvancedMultiGPU": "Load Checkpoint Advanced (MultiGPU)",
    "ImageOnlyCheckpointLoaderMultiGPU": "Load Checkpoint Image-Only (MultiGPU)",
    "unCLIPCheckpointLoaderMultiGPU": "Load unCLIP Checkpoint (MultiGPU)",
    "UNETLoaderMultiGPU": "Load Diffusion Model (MultiGPU)",
    "DiffusersLoaderMultiGPU": "Load Diffusers Model (MultiGPU)",
    "CLIPLoaderMultiGPU": "Load CLIP (MultiGPU)",
    "DualCLIPLoaderMultiGPU": "Load DualCLIP (MultiGPU)",
    "TripleCLIPLoaderMultiGPU": "Load TripleCLIP (MultiGPU)",
    "QuadrupleCLIPLoaderMultiGPU": "Load QuadrupleCLIP (MultiGPU)",
    "VAELoaderMultiGPU": "Load VAE (MultiGPU)",
    "ControlNetLoaderMultiGPU": "Load ControlNet (MultiGPU)",
    "DiffControlNetLoaderMultiGPU": "Load DiffControlNet (MultiGPU)",
    "ModelPatchLoaderMultiGPU": "Load Model Patch (MultiGPU)",
    # Specialty & media loaders (multigpu/specialty)
    "CLIPVisionLoaderMultiGPU": "Load CLIP Vision (MultiGPU)",
    "AudioEncoderLoaderMultiGPU": "Load Audio Encoder (MultiGPU)",
    "LTXAVTextEncoderLoaderMultiGPU": "Load LTXAV Text Encoder (MultiGPU)",
    "LTXVAudioVAELoaderMultiGPU": "Load LTXV Audio VAE (MultiGPU)",
    "UpscaleModelLoaderMultiGPU": "Load Upscale Model (MultiGPU)",
    "LatentUpscaleModelLoaderMultiGPU": "Load Latent Upscale Model (MultiGPU)",
    "FrameInterpolationModelLoaderMultiGPU": "Load Frame Interpolation Model (MultiGPU)",
    "OpticalFlowLoaderMultiGPU": "Load Optical Flow Model (MultiGPU)",
    "LoadDA3ModelMultiGPU": "Load Depth Anything V3 (MultiGPU)",
    "LoadMoGeModelMultiGPU": "Load MoGe Model (MultiGPU)",
    "SAM3DBody_LoaderMultiGPU": "Load SAM 3D Body (MultiGPU)",
    "LoadBackgroundRemovalModelMultiGPU": "Load Background Removal Model (MultiGPU)",
    # Utilities (multigpu/utilities)
    "MultiGPUDevicePlan": "MultiGPU Hardware Settings",
    "DeviceSelectorMultiGPU": "Device Selector (MultiGPU)",
    "DistributeModelDisTorch2": "Distribute Model / CLIP / VAE (DisTorch2)",
    # Ecosystem: GGUF (multigpu/ecosystem/gguf)
    "UnetLoaderGGUFMultiGPU": "GGUF UNet Loader (MultiGPU)",
    "UnetLoaderGGUFAdvancedMultiGPU": "GGUF UNet Loader Advanced (MultiGPU)",
    "CLIPLoaderGGUFMultiGPU": "GGUF CLIP Loader (MultiGPU)",
    "DualCLIPLoaderGGUFMultiGPU": "GGUF DualCLIP Loader (MultiGPU)",
    "TripleCLIPLoaderGGUFMultiGPU": "GGUF TripleCLIP Loader (MultiGPU)",
    "QuadrupleCLIPLoaderGGUFMultiGPU": "GGUF QuadrupleCLIP Loader (MultiGPU)",
    # Ecosystem: KJNodes (multigpu/ecosystem/kjnodes)
    "DiffusionModelLoaderKJMultiGPU": "KJ Diffusion Model Loader (MultiGPU)",
    "GGUFLoaderKJMultiGPU": "KJ GGUF Loader (MultiGPU)",
    "VAELoaderKJMultiGPU": "KJ VAE Loader (MultiGPU)",
    "CheckpointLoaderKJMultiGPU": "KJ Checkpoint Loader (MultiGPU)",
    # Ecosystem: Impact Pack & Subpack (multigpu/ecosystem/impact)
    "UltralyticsDetectorProviderMultiGPU": "Ultralytics Detector Provider (MultiGPU)",
    "SAMLoaderMultiGPU": "SAM Loader (MultiGPU)",
    "ONNXDetectorProviderMultiGPU": "ONNX Detector Provider (MultiGPU)",
    # Ecosystem: llama.cpp VLM (multigpu/ecosystem/llama_cpp)
    "llama_cpp_model_loaderMultiGPU": "Llama.cpp Model Loader (MultiGPU)",
    # Ecosystem: Kandinsky ImageSR 2.0 (multigpu/ecosystem/kandinsky)
    "KandinskyImageSR2LoaderMultiGPU": "Kandinsky ImageSR 2.0 Loader (MultiGPU)",
    # Ecosystem: VAE-Utils (multigpu/ecosystem/vae_utils)
    "VAEUtils_CustomVAELoaderMultiGPU": "Custom VAE Loader [VAE-Utils] (MultiGPU)",
    # Ecosystem: AusBoss (multigpu/ecosystem/ausboss)
    "AUSBOSS_NODES_FlashVSRUpscaleMultiGPU": "FlashVSR 1.3B Upscale (MultiGPU)",
    "AUSBOSS_NODES_LaMaInpaintMultiGPU": "LaMa Inpaint (MultiGPU)",
    # Ecosystem: Optional packs (Florence2, LTXVideo, MMAudio, PuLID, NF4, XLabs)
    "LTXVLoaderMultiGPU": "LTXV Loader (MultiGPU)",
    "Florence2ModelLoaderMultiGPU": "Florence2 Model Loader (MultiGPU)",
    "DownloadAndLoadFlorence2ModelMultiGPU": "Download & Load Florence2 Model (MultiGPU)",
    "CheckpointLoaderNF4MultiGPU": "Load Checkpoint NF4 (MultiGPU)",
    "LoadFluxControlNetMultiGPU": "XLabs Flux ControlNet Loader (MultiGPU)",
    "MMAudioModelLoaderMultiGPU": "MMAudio Model Loader (MultiGPU)",
    "MMAudioFeatureUtilsLoaderMultiGPU": "MMAudio Feature Utils Loader (MultiGPU)",
    "MMAudioSamplerMultiGPU": "MMAudio Sampler (MultiGPU)",
    "PulidModelLoaderMultiGPU": "PuLID Model Loader (MultiGPU)",
    "PulidInsightFaceLoaderMultiGPU": "PuLID InsightFace Loader (MultiGPU)",
    "PulidEvaClipLoaderMultiGPU": "PuLID EVA-CLIP Loader (MultiGPU)",
    # Ecosystem: WanVideoWrapper (multigpu/ecosystem/wanvideo)
    "WanVideoModelLoaderMultiGPU": "WanVideo Model Loader (MultiGPU)",
    "WanVideoVAELoaderMultiGPU": "WanVideo VAE Loader (MultiGPU)",
    "WanVideoTinyVAELoaderMultiGPU": "WanVideo Tiny VAE Loader (MultiGPU)",
    "LoadWanVideoT5TextEncoderMultiGPU": "WanVideo T5 Text Encoder Loader (MultiGPU)",
    "LoadWanVideoClipTextEncoderMultiGPU": "WanVideo CLIP Text Encoder Loader (MultiGPU)",
    "WanVideoTextEncodeMultiGPU": "WanVideo Text Encode (MultiGPU)",
    "WanVideoTextEncodeCachedMultiGPU": "WanVideo Text Encode Cached (MultiGPU)",
    "WanVideoTextEncodeSingleMultiGPU": "WanVideo Text Encode Single (MultiGPU)",
    "WanVideoImageToVideoEncodeMultiGPU": "WanVideo Image-to-Video Encode (MultiGPU)",
    "WanVideoVACEEncodeMultiGPU": "WanVideo VACE Encode (MultiGPU)",
    "WanVideoClipVisionEncodeMultiGPU": "WanVideo CLIP Vision Encode (MultiGPU)",
    "WanVideoEncodeMultiGPU": "WanVideo Encode (MultiGPU)",
    "WanVideoDecodeMultiGPU": "WanVideo Decode (MultiGPU)",
    "WanVideoSamplerMultiGPU": "WanVideo Sampler (MultiGPU)",
    "WanVideoBlockSwapMultiGPU": "WanVideo Block Swap (MultiGPU)",
    "WanVideoControlnetLoaderMultiGPU": "WanVideo ControlNet Loader (MultiGPU)",
    "WanVideoUni3C_ControlnetLoaderMultiGPU": "WanVideo Uni3C ControlNet Loader (MultiGPU)",
    "FantasyTalkingModelLoaderMultiGPU": "FantasyTalking Model Loader (MultiGPU)",
    "Wav2VecModelLoaderMultiGPU": "Wav2Vec Model Loader (MultiGPU)",
    "DownloadAndLoadWav2VecModelMultiGPU": "Download & Load Wav2Vec Model (MultiGPU)",
    # Legacy / deprecated backward-compatibility aliases (multigpu/legacy)
    "UNetLoaderLP": "UNet Loader Low-Precision [Legacy]",
    "CheckpointLoaderSimpleDisTorch2MultiGPU": "Load Checkpoint (DisTorch2 Legacy)",
    "CheckpointLoaderAdvancedDisTorch2MultiGPU": "Load Checkpoint Advanced (DisTorch2 Legacy)",
    "ImageOnlyCheckpointLoaderDisTorch2MultiGPU": "Load Checkpoint Image-Only (DisTorch2 Legacy)",
    "unCLIPCheckpointLoaderDisTorch2MultiGPU": "Load unCLIP Checkpoint (DisTorch2 Legacy)",
    "UNETLoaderDisTorch2MultiGPU": "Load Diffusion Model (DisTorch2 Legacy)",
    "DiffusersLoaderDisTorch2MultiGPU": "Load Diffusers Model (DisTorch2 Legacy)",
    "CLIPLoaderDisTorch2MultiGPU": "Load CLIP (DisTorch2 Legacy)",
    "DualCLIPLoaderDisTorch2MultiGPU": "Load DualCLIP (DisTorch2 Legacy)",
    "TripleCLIPLoaderDisTorch2MultiGPU": "Load TripleCLIP (DisTorch2 Legacy)",
    "QuadrupleCLIPLoaderDisTorch2MultiGPU": "Load QuadrupleCLIP (DisTorch2 Legacy)",
    "VAELoaderDisTorch2MultiGPU": "Load VAE (DisTorch2 Legacy)",
    "ControlNetLoaderDisTorch2MultiGPU": "Load ControlNet (DisTorch2 Legacy)",
    "DiffControlNetLoaderDisTorch2MultiGPU": "Load DiffControlNet (DisTorch2 Legacy)",
    "ModelPatchLoaderDisTorch2MultiGPU": "Load Model Patch (DisTorch2 Legacy)",
    "CLIPVisionLoaderDisTorch2MultiGPU": "Load CLIP Vision (DisTorch2 Legacy)",
    "AudioEncoderLoaderDisTorch2MultiGPU": "Load Audio Encoder (DisTorch2 Legacy)",
    "LTXAVTextEncoderLoaderDisTorch2MultiGPU": "Load LTXAV Text Encoder (DisTorch2 Legacy)",
    "LTXVAudioVAELoaderDisTorch2MultiGPU": "Load LTXV Audio VAE (DisTorch2 Legacy)",
    "LatentUpscaleModelLoaderDisTorch2MultiGPU": "Load Latent Upscale Model (DisTorch2 Legacy)",
    "OpticalFlowLoaderDisTorch2MultiGPU": "Load Optical Flow Model (DisTorch2 Legacy)",
    "LoadDA3ModelDisTorch2MultiGPU": "Load Depth Anything V3 (DisTorch2 Legacy)",
    "LoadMoGeModelDisTorch2MultiGPU": "Load MoGe Model (DisTorch2 Legacy)",
    "SAM3DBody_LoaderDisTorch2MultiGPU": "Load SAM 3D Body (DisTorch2 Legacy)",
    "LoadBackgroundRemovalModelDisTorch2MultiGPU": "Load Background Removal Model (DisTorch2 Legacy)",
    "UnetLoaderGGUFDisTorch2MultiGPU": "GGUF UNet Loader (DisTorch2 Legacy)",
    "UnetLoaderGGUFAdvancedDisTorch2MultiGPU": "GGUF UNet Loader Advanced (DisTorch2 Legacy)",
    "CLIPLoaderGGUFDisTorch2MultiGPU": "GGUF CLIP Loader (DisTorch2 Legacy)",
    "DualCLIPLoaderGGUFDisTorch2MultiGPU": "GGUF DualCLIP Loader (DisTorch2 Legacy)",
    "TripleCLIPLoaderGGUFDisTorch2MultiGPU": "GGUF TripleCLIP Loader (DisTorch2 Legacy)",
    "QuadrupleCLIPLoaderGGUFDisTorch2MultiGPU": "GGUF QuadrupleCLIP Loader (DisTorch2 Legacy)",
    "UnetLoaderGGUFDisTorchMultiGPU": "GGUF UNet Loader (DisTorch v1 Legacy)",
    "UnetLoaderGGUFAdvancedDisTorchMultiGPU": "GGUF UNet Loader Advanced (DisTorch v1 Legacy)",
    "CLIPLoaderGGUFDisTorchMultiGPU": "GGUF CLIP Loader (DisTorch v1 Legacy)",
    "DualCLIPLoaderGGUFDisTorchMultiGPU": "GGUF DualCLIP Loader (DisTorch v1 Legacy)",
    "TripleCLIPLoaderGGUFDisTorchMultiGPU": "GGUF TripleCLIP Loader (DisTorch v1 Legacy)",
    "QuadrupleCLIPLoaderGGUFDisTorchMultiGPU": "GGUF QuadrupleCLIP Loader (DisTorch v1 Legacy)",
    "DiffusionModelLoaderKJDisTorch2MultiGPU": "KJ Diffusion Model Loader (DisTorch2 Legacy)",
    "GGUFLoaderKJDisTorch2MultiGPU": "KJ GGUF Loader (DisTorch2 Legacy)",
    "VAELoaderKJDisTorch2MultiGPU": "KJ VAE Loader (DisTorch2 Legacy)",
    "CheckpointLoaderKJDisTorch2MultiGPU": "KJ Checkpoint Loader (DisTorch2 Legacy)",
    "KandinskyImageSR2LoaderDisTorch2MultiGPU": "Kandinsky ImageSR 2.0 Loader (DisTorch2 Legacy)",
    "VAEUtils_CustomVAELoaderDisTorch2MultiGPU": "Custom VAE Loader [VAE-Utils] (DisTorch2 Legacy)",
    "AUSBOSS_NODES_FlashVSRUpscaleDisTorch2MultiGPU": "FlashVSR 1.3B Upscale (DisTorch2 Legacy)",
}


def build_display_name_mappings(node_mappings: dict[str, Any]) -> dict[str, str]:
    """Build NODE_DISPLAY_NAME_MAPPINGS and enrich active nodes with search aliases."""
    display_map: dict[str, str] = {}
    for node_id, node_cls in node_mappings.items():
        display = DISPLAY_NAMES.get(node_id) or getattr(node_cls, "TITLE", node_id)
        display_map[node_id] = display
        if getattr(node_cls, "DEPRECATED", False):
            continue
        existing: list[str] = [
            str(item) for item in (getattr(node_cls, "SEARCH_ALIASES", ()) or ())
        ]
        candidates = [node_id]
        if node_id.endswith("MultiGPU"):
            base_name = node_id[: -len("MultiGPU")]
            if base_name:
                candidates.append(base_name)
                candidates.append(f"{base_name}DisTorch2MultiGPU")
        for alias in candidates:
            if alias not in existing:
                existing.append(alias)
        try:
            node_cls.SEARCH_ALIASES = existing
        except (AttributeError, TypeError):
            pass
    return display_map
