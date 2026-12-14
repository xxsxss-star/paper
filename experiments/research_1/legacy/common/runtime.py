"""Deterministic CUDA runtime helpers."""

from __future__ import annotations

import copy
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn


def configure_determinism(seed: int) -> None:
    """Seed all random generators and request deterministic CUDA operations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def validate_cuda_device(*, cuda_available: bool, device_name: str) -> torch.device:
    """Accept the RTX 4060 and A100 CUDA devices used by this experiment."""
    if not cuda_available:
        raise RuntimeError("CUDA is required; CPU fallback is disabled")
    if not any(name in device_name.upper() for name in ("RTX 4060", "A100")):
        raise RuntimeError(
            f"RTX 4060 or A100 is required, but the active CUDA device is {device_name!r}"
        )
    return torch.device("cuda")


def require_cuda() -> torch.device:
    """Inspect PyTorch's active CUDA device and validate it."""
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    return validate_cuda_device(
        cuda_available=torch.cuda.is_available(),
        device_name=name,
    )


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Create a portable checkpoint whose tensors are detached CPU copies."""
    return {
        name: copy.deepcopy(tensor.detach().cpu())
        for name, tensor in model.state_dict().items()
    }
