"""Chapter 15 exercises: saving and serving. Check with: uv run learn check 15"""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn


def save_checkpoint(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int
) -> None:
    """Exercise 1a (easy).

    Save one dict with the keys "model", "optimizer" (their state_dicts) and "epoch".
    """
    raise NotImplementedError


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """Exercise 1b (easy).

    Load the file safely, put the states into `model` and `optimizer`, and return the epoch.
    """
    raise NotImplementedError


def input_is_usual(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, limit: float) -> bool:
    """Exercise 2 (medium).

    `x`, `mean` and `std` have shape (d,). Return True only if every value of x is at most
    `limit` standard deviations away from its mean. An input with nan is never usual.
    """
    raise NotImplementedError


def answer_request(
    body: bytes, names: list[str], predict: Callable[[list[float]], str]
) -> tuple[int, dict]:
    """Exercise 3 (hard).

    `body` is what a client sent. Return (status, answer):
    - (200, {"answer": predict(values)}) if body is a JSON object with a number for every
      name in `names`. `values` are floats in the order of `names`. Ignore extra keys.
    - (400, {"error": a message}) if anything is wrong with the input: invalid JSON, not an
      object, a missing name, a value that is not a number (True, "3" and null are not
      numbers), or a number that is nan or infinite.
    Never raise an error because of bad input. But do not hide an error inside `predict`:
    that is a bug in our code, not in the input.
    """
    raise NotImplementedError
