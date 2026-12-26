"""ComfyUI entry point; the implementation lives in src/."""

from . import src as _implementation

NODE_CLASS_MAPPINGS = _implementation.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = getattr(_implementation, "NODE_DISPLAY_NAME_MAPPINGS", {})
# ComfyUI node help and frontend scripts are served from /extensions/<package>/.
WEB_DIRECTORY = "./docs/web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


def __getattr__(name):
    """Preserve access to the historical module's helpers for integrations."""
    return getattr(_implementation, name)
