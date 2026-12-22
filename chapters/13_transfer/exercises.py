"""Chapter 13 exercises: transfer learning. Check with: uv run learn check 13"""

import torch
from torch import nn


def freeze(module: nn.Module) -> None:
    """Exercise 1 (easy).

    Change `module` in place: no parameter needs a gradient, and the module is in
    evaluation mode, so that BatchNorm layers do not update.
    """
    raise NotImplementedError


def replace_head(model: nn.Module, classes: int) -> None:
    """Exercise 2 (medium).

    `model.head` is an nn.Linear. Replace it with a new nn.Linear that has the same number
    of inputs and `classes` outputs, on the same device as the old one.
    """
    raise NotImplementedError


def parameter_groups(model: nn.Module, backbone_lr: float, head_lr: float) -> list[dict]:
    """Exercise 3 (medium).

    `model` has the parts `backbone` and `head`. Return a list of two dicts for an optimizer,
    first the backbone, then the head. Each dict has the keys "params" (a list) and "lr".
    Leave out parameters that are frozen (requires_grad is False).
    """
    raise NotImplementedError


def cache_features(backbone: nn.Module, images: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Exercise 4 (hard).

    A frozen backbone always gives the same features for the same image, so compute them once.
    Send `images` through `backbone` in batches of at most `batch_size`, in evaluation mode
    and without gradients. Return all features in the original order, shape (n, features).
    """
    raise NotImplementedError
