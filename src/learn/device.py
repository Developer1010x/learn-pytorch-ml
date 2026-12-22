"""Choose the fastest device this machine has."""

import os

import torch


def pick_device() -> torch.device:
    """Return CUDA, then Apple MPS, then CPU. Set LEARN_DEVICE=cpu to override."""
    forced = os.environ.get("LEARN_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
