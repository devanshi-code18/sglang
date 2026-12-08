# SPDX-License-Identifier: Apache-2.0
"""Lightweight, import-safe Triton launch capability checks.

Lives under ``sglang.srt.platforms`` so kernel modules can import these
helpers at module scope without pulling in ``sglang.srt.utils`` or eagerly
resolving ``sglang.srt.platforms.current_platform`` during import.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

import sglang.srt.platforms as _platforms

__all__ = [
    "can_launch_triton",
    "can_launch_triton_cuda_or_oot",
]

_SELF_MODULE = sys.modules[__name__]
_TRITON_UTILS_MODULE: Any = None


def _register_triton_utils_module(mod: Any) -> None:
    """Called by ``triton_utils`` on import so patches there stay visible."""
    global _TRITON_UTILS_MODULE
    _TRITON_UTILS_MODULE = mod


def _active_platform() -> Any:
    if _TRITON_UTILS_MODULE is not None:
        return _TRITON_UTILS_MODULE.current_platform
    return _SELF_MODULE.current_platform


def __getattr__(name: str) -> Any:
    if name == "current_platform":
        return _platforms.current_platform
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def can_launch_triton(tensor: Optional[Any] = None) -> bool:
    """Return whether Triton kernels can launch on the active platform.

    Checks ``current_platform.capabilities.supports_triton``. When ``tensor``
    is provided, also requires a non-CPU, non-meta tensor whose device matches
    the active platform (accepting any non-CPU/non-meta device on out-of-tree
    platforms, and ``tensor.is_cuda`` on CUDA-alike platforms).
    """
    platform = _active_platform()
    if not platform.capabilities.supports_triton:
        return False
    if tensor is None:
        return True
    device_type = tensor.device.type
    if device_type in ("cpu", "meta"):
        return False
    if platform.is_out_of_tree():
        return True
    if device_type == platform.device_type:
        return True
    return bool(tensor.is_cuda and platform.is_cuda_alike())


def can_launch_triton_cuda_or_oot(tensor: Optional[Any] = None) -> bool:
    """Return whether a CUDA/ROCm-gated Triton path can launch on this platform.

    Preserves in-tree dispatch for tensors on the platform's own device
    (``tensor.is_cuda`` when ``tensor`` is provided, or ``is_cuda() or
    is_hip()`` when ``tensor is None``) while
    enabling out-of-tree platforms declaring ``capabilities.supports_triton``
    to launch on non-CPU, non-meta device tensors.
    """
    platform = _active_platform()
    if not platform.capabilities.supports_triton:
        return False
    if platform.is_out_of_tree():
        if tensor is None:
            return True
        return tensor.device.type not in ("cpu", "meta")
    if tensor is None:
        return bool(platform.is_cuda() or platform.is_rocm())
    device_type = tensor.device.type
    if device_type in ("cpu", "meta"):
        return False
    if device_type != platform.device_type and not platform.is_cuda_alike():
        return False
    return bool(tensor.is_cuda)
