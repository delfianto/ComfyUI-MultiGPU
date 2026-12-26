"""P2P accessibility registry for multi-GPU DLPack operations."""

import ctypes
import ctypes.util
import glob
import logging
import os
from typing import Any

import torch

logger: Any = logging.getLogger("MultiGPU")

_libcudart = None


def _cudart_candidates():
    """CUDA runtime library names to try, most-specific first."""
    names = []
    if os.name == "nt":
        try:
            torch_file = torch.__file__
            if torch_file is not None:
                libdir = os.path.join(os.path.dirname(torch_file), "lib")
                names.extend(
                    sorted(glob.glob(os.path.join(libdir, "cudart64_*.dll")), reverse=True)
                )
        except Exception:
            pass
        names.extend(["cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll", "cudart64_101.dll"])
    resolved = ctypes.util.find_library("cudart")
    if resolved:
        names.append(resolved)
    names.extend(["libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.dylib"])
    return names


def _get_libcudart():
    """Load the CUDA runtime once and cache the handle."""
    global _libcudart
    if _libcudart is None:
        last_err = None
        for name in _cudart_candidates():
            try:
                _libcudart = ctypes.CDLL(name)
                logger.debug(f"[MultiGPU P2P] loaded CUDA runtime: {name}")
                break
            except OSError as e:
                last_err = e
        if _libcudart is None:
            raise OSError(
                f"could not load CUDA runtime (tried {_cudart_candidates()})"
            ) from last_err
    return _libcudart


class MultiGPUP2PRegistry:
    """Cached registry for CUDA peer-to-peer accessibility between GPU pairs."""

    def __init__(self):
        self._cache = {}

    @staticmethod
    def _raw_can_access_peer(device_a: int, device_b: int) -> bool:
        fn = getattr(torch.cuda, "can_device_access_peer", None)
        if fn is not None:
            try:
                return bool(fn(device_a, device_b))
            except Exception as e:
                logger.warning(
                    f"[MultiGPU P2P] torch.cuda.can_device_access_peer({device_a}, {device_b}) "
                    f"failed ({e}); falling back to the CUDA runtime"
                )

        try:
            lib = _get_libcudart()
            can_access = ctypes.c_int(0)
            result = lib.cudaDeviceCanAccessPeer(ctypes.byref(can_access), device_a, device_b)
            if result != 0:
                logger.warning(
                    f"[MultiGPU P2P] cudaDeviceCanAccessPeer({device_a}, {device_b}) "
                    f"returned error code {result}, assuming no P2P"
                )
                return False
            return bool(can_access.value)
        except Exception as e:
            logger.warning(
                f"[MultiGPU P2P] could not probe P2P for ({device_a}, {device_b}): {e}. "
                f"Assuming no P2P; transfers will be staged through host memory."
            )
            return False

    def can_access_peer(self, src_device: int, dst_device: int) -> bool:
        if src_device == dst_device:
            return True

        key = (src_device, dst_device)
        if key not in self._cache:
            if not torch.cuda.is_available():
                self._cache[key] = False
            else:
                result = self._raw_can_access_peer(src_device, dst_device)
                self._cache[key] = result
                logger.info(
                    f"[MultiGPU P2P] can_access_peer({src_device}, {dst_device}) = {result}"
                )
        return self._cache[key]

    def clear_cache(self):
        self._cache.clear()


p2p_registry = MultiGPUP2PRegistry()
