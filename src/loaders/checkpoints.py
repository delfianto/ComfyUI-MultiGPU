"""Advanced placement on top of ComfyUI's checkpoint and reload APIs."""

import hashlib

import comfy.sd
import folder_paths
import torch

from ..distorch.compatibility import (
    fixed_allocation,
    offload_mode_input,
    plan_socket_input,
    resolve_offload_allocation,
    resolve_plan_role,
    static_output,
)
from ..distorch.lora_policy import lora_mode_input, resolve_mode
from ..distorch.safetensors import register_patched_safetensor_modelpatcher
from ..runtime.devices import get_device_list
from ..runtime.routing import route_output


def _place(value, target, allocation, config, *, encoder=False):
    if value is None or getattr(value, "patcher", value) is None:
        return value
    if allocation:
        value = static_output((value,))[0]
    value = route_output(value, target)
    if allocation:
        patcher = getattr(value, "patcher", value)
        if encoder:
            patcher.is_clip = True
        patcher._distorch_v2_meta = {
            "full_allocation": allocation,
            "lora_mode": config["lora_mode"],
            "high_precision_loras": config.get("high_precision_loras", True),
            "eject_models": False if encoder else config.get("eject_models", False),
        }
        register_patched_safetensor_modelpatcher(patcher)
    return value


def load_checkpoint_with_placement(ckpt_path, device_config, distorch_config=None):
    """Keep native detection, conversion, metadata, precision and reload factories."""
    from .. import cuda_device_guard

    config = dict(distorch_config or {})
    config["lora_mode"] = resolve_mode(config.get("lora_mode", "auto"))
    unet = torch.device(device_config["unet_device"])
    clip = torch.device(device_config["clip_device"])
    vae = torch.device(device_config["vae_device"])
    model_split = config.get("unet_allocation", "")
    clip_split = config.get("clip_allocation", "")
    embeddings = folder_paths.get_folder_paths("embeddings")

    def load(device, *, model, encoder, decoder, static):
        with cuda_device_guard(device, reason="checkpoint"):
            return comfy.sd.load_checkpoint_guess_config(
                ckpt_path,
                output_model=model,
                output_clip=encoder,
                output_vae=decoder,
                output_clipvision=False,
                embedding_directory=embeddings,
                model_options={"load_device": device},
                te_model_options={"load_device": clip},
                disable_dynamic=static,
            )

    same_clip = bool(model_split) == bool(clip_split) or clip.type == "cpu"
    same_vae = unet == vae
    model, encoder, decoder, _ = load(
        unet, model=True, encoder=same_clip, decoder=same_vae, static=bool(model_split)
    )
    if not same_clip or not same_vae:
        _, other_clip, other_vae, _ = load(
            vae, model=False, encoder=not same_clip, decoder=not same_vae, static=bool(clip_split)
        )
        if not same_clip:
            encoder = other_clip
        if not same_vae:
            decoder = other_vae

    return (
        _place(model, unet, model_split, config),
        _place(encoder, clip, clip_split, config, encoder=True),
        route_output(decoder, vae) if getattr(decoder, "patcher", None) is not None else decoder,
    )


class CheckpointLoaderAdvancedMultiGPU:
    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        default_device = devices[1] if len(devices) > 1 else devices[0]

        return {
            "required": {
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"),),
                "unet_device": (devices, {"default": default_device}),
                "clip_device": (devices, {"default": default_device}),
                "vae_device": (devices, {"default": default_device}),
            },
            "optional": {
                "unet_offload_mode": offload_mode_input(),
                "unet_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "unet_donor_device": (devices, {"default": "cpu"}),
                "unet_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "clip_offload_mode": offload_mode_input(),
                "clip_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "clip_donor_device": (devices, {"default": "cpu"}),
                "clip_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "high_precision_loras": ("BOOLEAN", {"default": True}),
                "eject_models": ("BOOLEAN", {"default": False}),
                "lora_mode": lora_mode_input(),
                "plan": plan_socket_input(),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load_checkpoint"
    CATEGORY = "multigpu/core"
    PLAN_ROLE = "checkpoint"
    TITLE = "Load Checkpoint Advanced (MultiGPU)"

    @classmethod
    def IS_CHANGED(
        node_cls,
        *_args,
        unet_offload_mode="auto",
        unet_virtual_vram_gb=0.0,
        unet_donor_device="cpu",
        unet_expert_mode_allocations="",
        clip_offload_mode="auto",
        clip_virtual_vram_gb=0.0,
        clip_donor_device="cpu",
        clip_expert_mode_allocations="",
        high_precision_loras=True,
        eject_models=False,
        lora_mode="auto",
        plan=None,
        **_kwargs,
    ):
        settings = (
            unet_offload_mode,
            unet_virtual_vram_gb,
            unet_donor_device,
            unet_expert_mode_allocations,
            clip_offload_mode,
            clip_virtual_vram_gb,
            clip_donor_device,
            clip_expert_mode_allocations,
            high_precision_loras,
            eject_models,
            lora_mode,
            plan,
        )
        return hashlib.sha256(repr(settings).encode()).hexdigest()

    def load_checkpoint(
        self,
        ckpt_name,
        unet_device,
        clip_device,
        vae_device,
        unet_offload_mode=None,
        unet_virtual_vram_gb=0.0,
        unet_donor_device="cpu",
        unet_expert_mode_allocations="",
        clip_offload_mode=None,
        clip_virtual_vram_gb=0.0,
        clip_donor_device="cpu",
        clip_expert_mode_allocations="",
        high_precision_loras=True,
        eject_models=False,
        lora_mode="auto",
        plan=None,
    ):
        if plan is not None:
            (
                unet_device,
                unet_offload_mode,
                unet_virtual_vram_gb,
                unet_donor_device,
                unet_expert_mode_allocations,
                eject_models,
                lora_mode,
            ) = resolve_plan_role(
                plan,
                "unet",
                device=unet_device,
                offload_mode=unet_offload_mode,
                virtual_vram_gb=unet_virtual_vram_gb,
                donor_device=unet_donor_device,
                expert_mode_allocations=unet_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            (
                clip_device,
                clip_offload_mode,
                clip_virtual_vram_gb,
                clip_donor_device,
                clip_expert_mode_allocations,
                _,
                _,
            ) = resolve_plan_role(
                plan,
                "clip",
                device=clip_device,
                offload_mode=clip_offload_mode,
                virtual_vram_gb=clip_virtual_vram_gb,
                donor_device=clip_donor_device,
                expert_mode_allocations=clip_expert_mode_allocations,
                eject_models=eject_models,
                lora_mode=lora_mode,
            )
            vae_device = resolve_plan_role(plan, "vae", device=vae_device)[0]
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        device_config = {
            "unet_device": unet_device,
            "clip_device": clip_device,
            "vae_device": vae_device,
        }
        unet_alloc = resolve_offload_allocation(
            unet_device,
            offload_mode=unet_offload_mode,
            virtual_vram_gb=unet_virtual_vram_gb,
            donor_device=unet_donor_device,
            expert_mode_allocations=unet_expert_mode_allocations,
        )
        clip_alloc = resolve_offload_allocation(
            clip_device,
            offload_mode=clip_offload_mode,
            virtual_vram_gb=clip_virtual_vram_gb,
            donor_device=clip_donor_device,
            expert_mode_allocations=clip_expert_mode_allocations,
        )
        distorch_config = (
            {
                "unet_allocation": unet_alloc,
                "clip_allocation": clip_alloc,
                "high_precision_loras": high_precision_loras,
                "lora_mode": lora_mode,
                "eject_models": eject_models,
            }
            if (unet_alloc or clip_alloc or lora_mode != "auto")
            else None
        )
        return load_checkpoint_with_placement(ckpt_path, device_config, distorch_config)


class CheckpointLoaderAdvancedDisTorch2MultiGPU:
    @classmethod
    def INPUT_TYPES(node_cls):
        devices = get_device_list()
        compute_device = devices[1] if len(devices) > 1 else devices[0]

        return {
            "required": {
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"),),
                "unet_compute_device": (devices, {"default": compute_device}),
                "unet_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "unet_donor_device": (devices, {"default": "cpu"}),
                "clip_compute_device": (devices, {"default": "cpu"}),
                "clip_virtual_vram_gb": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 128.0, "step": 0.1},
                ),
                "clip_donor_device": (devices, {"default": "cpu"}),
                "vae_device": (devices, {"default": compute_device}),
            },
            "optional": {
                "unet_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "clip_expert_mode_allocations": ("STRING", {"multiline": False, "default": ""}),
                "high_precision_loras": ("BOOLEAN", {"default": True}),
                "eject_models": ("BOOLEAN", {"default": False}),
                "lora_mode": lora_mode_input(),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load_checkpoint"
    CATEGORY = "multigpu/legacy"
    DEPRECATED = True
    TITLE = "Checkpoint Loader Advanced (DisTorch2)"

    def load_checkpoint(
        self,
        ckpt_name,
        unet_compute_device,
        unet_virtual_vram_gb,
        unet_donor_device,
        clip_compute_device,
        clip_virtual_vram_gb,
        clip_donor_device,
        vae_device,
        unet_expert_mode_allocations="",
        clip_expert_mode_allocations="",
        high_precision_loras=True,
        eject_models=False,
        lora_mode="auto",
    ):
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        device_config = {
            "unet_device": unet_compute_device,
            "clip_device": clip_compute_device,
            "vae_device": vae_device,
        }

        unet_alloc = fixed_allocation(
            unet_compute_device,
            unet_virtual_vram_gb,
            unet_donor_device,
            unet_expert_mode_allocations,
        )
        clip_alloc = fixed_allocation(
            clip_compute_device,
            clip_virtual_vram_gb,
            clip_donor_device,
            clip_expert_mode_allocations,
        )

        distorch_config = {
            "unet_allocation": unet_alloc,
            "clip_allocation": clip_alloc,
            "high_precision_loras": high_precision_loras,
            "lora_mode": lora_mode,
            "eject_models": eject_models,
        }

        return load_checkpoint_with_placement(ckpt_path, device_config, distorch_config)
