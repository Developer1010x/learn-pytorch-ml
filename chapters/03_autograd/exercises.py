"""Chapter 3 exercises: autograd. Check your answers with: uv run learn check 03"""

from collections.abc import Callable

import torch


def slope_at(f: Callable[[torch.Tensor], torch.Tensor], value: float) -> float:
    """Exercise 1 (easy).

    Return the gradient of `f` at `value` as a Python float. Use autograd.
    """
    raise NotImplementedError


def numeric_gradient(
    f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, step: float = 1e-4
) -> torch.Tensor:
    """Exercise 2 (medium).

    `x` is a 1-D float64 tensor and f(x) is one number. Return a tensor like `x` where
    entry i is (f(x with x[i] + step) - f(x with x[i] - step)) / (2 * step).
    Do not use autograd, and do not change `x`.
    """
    raise NotImplementedError


def manual_gradients(
    w: torch.Tensor, b: torch.Tensor, x: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 3 (medium).

    `w` and `b` are single numbers. `x` and `t` have shape (n,).
    The model is prediction = w * x + b, and the loss is the MEAN of (prediction - t) ** 2.
    Return (dloss/dw, dloss/db). Do not call backward().
    """
    raise NotImplementedError


class ClipBackward(torch.autograd.Function):
    """Exercise 4 (hard).

    An operation that returns its input unchanged, but limits each gradient to the
    range -1 to 1 on the way back. Fill in both methods.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def clip_backward(x: torch.Tensor) -> torch.Tensor:
    return ClipBackward.apply(x)
