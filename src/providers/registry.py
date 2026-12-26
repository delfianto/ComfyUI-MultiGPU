"""Discovery and registration helpers for optional third-party custom-node packs."""

import logging
import os
from typing import Any

import folder_paths

logger: Any = logging.getLogger("MultiGPU")


def _normalize_module_name(module_name):
    """Normalize a custom node directory name for tolerant matching."""
    return "".join(char for char in os.path.basename(module_name).lower() if char.isalnum())


def check_module_exists(module_path):
    """Check if a custom node module exists in ComfyUI custom_nodes directory."""
    custom_nodes_paths = folder_paths.get_folder_paths("custom_nodes")
    normalized_module_path = _normalize_module_name(module_path)

    for custom_nodes_path in custom_nodes_paths:
        full_path = os.path.join(custom_nodes_path, module_path)
        logger.debug(f"[MultiGPU] Checking for module at {full_path}")
        if os.path.isdir(full_path):
            logger.debug(f"[MultiGPU] Found exact module match for {module_path} at {full_path}")
            return True

    for custom_nodes_path in custom_nodes_paths:
        try:
            with os.scandir(custom_nodes_path) as entries:
                for entry in entries:
                    if not entry.is_dir():
                        continue
                    if _normalize_module_name(entry.name) == normalized_module_path:
                        logger.debug(
                            f"[MultiGPU] Found normalized module match for {module_path} at {entry.path}"
                        )
                        return True
        except OSError:
            continue

    logger.debug(f"[MultiGPU] Module {module_path} not found - skipping")
    return False


def register_and_count(target_mappings, registration_data, module_names, node_map):
    """Register MultiGPU node wrappers for detected custom node modules."""
    found = any(check_module_exists(name) for name in module_names)

    count = 0
    if found:
        try:
            resolved_node_map = node_map() if callable(node_map) else node_map
        except Exception as exc:
            logger.warning(f"[MultiGPU] Failed to register nodes for {module_names[0]}: {exc}")
            resolved_node_map = {}

        if not isinstance(resolved_node_map, dict):
            raise TypeError("Node provider must return a mapping")
        initial_len = len(target_mappings)
        for key, value in resolved_node_map.items():
            target_mappings[key] = value
        count = len(target_mappings) - initial_len

    registration_data.append(
        {"name": module_names[0], "found": "Y" if found else "N", "count": count}
    )
    return found
