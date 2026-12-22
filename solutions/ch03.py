"""Solutions for chapter 3."""

from collections.abc import Callable

import torch


def slope_at(f: Callable[[torch.Tensor], torch.Tensor], value: float) -> float:
    x = torch.tensor(value, requires_grad=True)
    f(x).backward()
    return x.grad.item()


def numeric_gradient(
    f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, step: float = 1e-4
) -> torch.Tensor:
    gradient = torch.zeros_like(x)
    for i in range(len(x)):
        up, down = x.clone(), x.clone()
        up[i] += step
        down[i] -= step
        gradient[i] = (f(up) - f(down)) / (2 * step)
    return gradient


def manual_gradients(
    w: torch.Tensor, b: torch.Tensor, x: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    error = w * x + b - t
    return (2 * error * x).mean(), (2 * error).mean()


class ClipBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.clamp(-1, 1)


def clip_backward(x: torch.Tensor) -> torch.Tensor:
    return ClipBackward.apply(x)
