"""Solutions for chapter 14."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


def first_loss_ok(model: nn.Module, x: torch.Tensor, y: torch.Tensor, classes: int) -> bool:
    return abs(F.cross_entropy(model(x), y).item() - math.log(classes)) < 0.5


def layers_without_gradient(model: nn.Module) -> list[str]:
    return [
        name for name, p in model.named_parameters() if p.grad is None or bool((p.grad == 0).all())
    ]


def repair_training(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, learning_rate: float
) -> list[float]:
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    losses = []
    model.train()  # bug 1: it was model.eval()
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y)  # bug 2: there was a softmax before the loss
        optimizer.zero_grad()  # bug 3: the old gradients were never reset
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def can_overfit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 300) -> bool:
    model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return F.cross_entropy(model(x), y).item() < 0.05
