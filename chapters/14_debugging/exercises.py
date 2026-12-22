"""Chapter 14 exercises: debugging. Check with: uv run learn check 14"""

import torch
import torch.nn.functional as F
from torch import nn


def first_loss_ok(model: nn.Module, x: torch.Tensor, y: torch.Tensor, classes: int) -> bool:
    """Exercise 1 (easy).

    Return True if the cross-entropy of the untrained model differs from log(classes) by
    less than 0.5.
    """
    raise NotImplementedError


def layers_without_gradient(model: nn.Module) -> list[str]:
    """Exercise 2 (medium).

    backward() was already called. Return the names (from named_parameters) of all
    parameters whose .grad is None or contains only zeros, in order.
    """
    raise NotImplementedError


def repair_training(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, learning_rate: float
) -> list[float]:
    """Exercise 3 (hard).

    This code runs without an error, but it has THREE bugs. Fix them.
    It should train `model` (which returns logits) with SGD on all rows, on every step,
    and return the loss of each step as Python floats.
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    losses = []
    model.eval()
    for _ in range(steps):
        probabilities = torch.softmax(model(x), dim=1)
        loss = F.cross_entropy(probabilities, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def can_overfit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 300) -> bool:
    """Exercise 4 (hard).

    Train on this one batch with Adam (learning rate 0.01). Return True if the final loss is
    below 0.05. Train a copy, so that the weights of `model` do not change.
    """
    raise NotImplementedError
