"""Optional custom-node integrations, isolated one module per ecosystem."""

import logging
from typing import Any

from .ausboss import load_ausboss_nodes
from .gguf import load_gguf_nodes
from .impact import load_impact_pack_nodes, load_impact_subpack_nodes
from .kandinsky_sr2 import load_kandinsky_sr2_nodes
from .kjnodes import load_kjnodes_nodes
from .llama_cpp import load_llama_cpp_nodes
from .optional_packs import (
    load_florence_nodes,
    load_flux_controlnet_nodes,
    load_ltx_nodes,
    load_mmaudio_nodes,
    load_nf4_nodes,
    load_pulid_nodes,
)
from .registry import check_module_exists as check_module_exists
from .registry import register_and_count as register_and_count
from .vae_utils import load_vae_utils_nodes
from .wanvideo import load_wanvideo_nodes

logger: Any = logging.getLogger("MultiGPU")


def register_optional_providers(target_mappings: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect installed optional custom-node packs and register their MultiGPU wrappers."""
    logger.info("[MultiGPU] Initiating custom_node Registration. . .")
    dash_line = "-" * 47
    fmt_reg = "{:<30}{:>5}{:>10}"
    logger.info(dash_line)
    logger.info(fmt_reg.format("custom_node", "Found", "Nodes"))
    logger.info(dash_line)

    registration_data: list[dict[str, Any]] = []
    specs = (
        (["ComfyUI-LTXVideo", "comfyui-ltxvideo"], load_ltx_nodes),
        (["ComfyUI-Florence2", "comfyui-florence2"], load_florence_nodes),
        (["ComfyUI_bitsandbytes_NF4", "comfyui_bitsandbytes_nf4"], load_nf4_nodes),
        (["x-flux-comfyui"], load_flux_controlnet_nodes),
        (["ComfyUI-MMAudio", "comfyui-mmaudio"], load_mmaudio_nodes),
        (
            ["ComfyUI-GGUF", "comfyui-gguf", "ComfyUI-GGUF-Loader", "comfyui-gguf-loader"],
            load_gguf_nodes,
        ),
        (["PuLID_ComfyUI", "pulid_comfyui"], load_pulid_nodes),
        (["ComfyUI-WanVideoWrapper", "comfyui-wanvideowrapper"], load_wanvideo_nodes),
        (["ComfyUI-Kandinsky-ImageSR2", "comfyui-kandinsky-imagesr2"], load_kandinsky_sr2_nodes),
        (
            ["ComfyUI-llama-cpp_vllm", "comfyui-llama-cpp_vllm", "ComfyUI-llama-cpp-vllm"],
            load_llama_cpp_nodes,
        ),
        (["ComfyUI-Impact-Pack", "comfyui-impact-pack"], load_impact_pack_nodes),
        (["ComfyUI-Impact-Subpack", "comfyui-impact-subpack"], load_impact_subpack_nodes),
        (["ComfyUI-VAE-Utils", "comfyui-vae-utils"], load_vae_utils_nodes),
        (["ComfyUI-KJNodes", "comfyui-kjnodes"], load_kjnodes_nodes),
        (["ausboss-nodes", "comfyui-ausboss-nodes"], load_ausboss_nodes),
    )

    for module_names, loader in specs:
        register_and_count(target_mappings, registration_data, module_names, loader)

    for item in registration_data:
        logger.info(fmt_reg.format(item["name"], item["found"], str(item["count"])))
    logger.info(dash_line)
    logger.info(
        f"[MultiGPU] Registration complete. Final mappings: {', '.join(target_mappings.keys())}"
    )
    return registration_data
