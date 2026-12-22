"""Chapter 4 exercises: gradient descent. Check with: uv run learn check 04"""

import torch


def standardise(x: torch.Tensor) -> torch.Tensor:
    """Exercise 1 (easy).

    `x` has shape (n, d). Return it with every column scaled to mean 0 and standard
    deviation 1. Use x.std(dim=...) with its default settings.
    """
    raise NotImplementedError


def descent_step(parameters: list[torch.Tensor], learning_rate: float) -> None:
    """Exercise 2 (easy).

    Every tensor in `parameters` has requires_grad=True and a value in .grad.
    Update each one in place, then set its .grad to None. Return nothing.
    """
    raise NotImplementedError


def fit_line(
    x: torch.Tensor, y: torch.Tensor, learning_rate: float = 0.1, steps: int = 200
) -> tuple[float, float]:
    """Exercise 3 (medium).

    `x` and `y` have shape (n,), and `x` is already scaled. Start from w = 0 and b = 0.
    Train `y = w * x + b` with the mean squared error. Return (w, b) as Python floats.
    """
    raise NotImplementedError


def fit_with_momentum(
    x: torch.Tensor,
    y: torch.Tensor,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    steps: int = 20,
) -> list[float]:
    """Exercise 4 (hard).

    The same model as fit_line, starting from zero, but with a different update.
    Keep one velocity per parameter, starting at 0. At each step:
        velocity = momentum * velocity + gradient
        parameter = parameter - learning_rate * velocity
    Return the loss at every step, each one measured before that step's update.
    """
    raise NotImplementedError
