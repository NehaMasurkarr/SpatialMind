"""Shared PyTorch device helpers."""

from __future__ import annotations

import os
from typing import Any

# Must be set before PyTorch is imported: some detection operators have no Metal kernel yet.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def select_device(preferred: str | None = None) -> str:
    """Pick the fastest available device: CUDA, then Apple Metal (MPS), then CPU."""
    if preferred:
        return preferred
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def move_to_device(inputs: Any, device: str) -> dict[str, Any]:
    """Move processor outputs to a device, using float32 because MPS has no float64."""
    import torch

    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.float64:
                value = value.to(torch.float32)
            value = value.to(device)
        moved[key] = value
    return moved
