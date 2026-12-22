"""Chapter 9 exercises: hidden layers. Check with: uv run learn check 09"""

import torch
from torch import nn


def merge_linear(first: nn.Linear, second: nn.Linear) -> nn.Linear:
    """Exercise 1 (medium).

    Return ONE nn.Linear that gives the same output as second(first(x)) for every x.
    Both layers have a bias.
    """
    raise NotImplementedError


def build_mlp(sizes: list[int]) -> nn.Sequential:
    """Exercise 2 (easy).

    build_mlp([64, 32, 10]) returns Linear(64, 32), ReLU, Linear(32, 10).
    It must work for any number of sizes. No ReLU after the last layer.
    """
    raise NotImplementedError


def dead_share(hidden: torch.Tensor) -> float:
    """Exercise 3 (medium).

    `hidden` has shape (examples, units) and holds values BEFORE the ReLU. A unit is dead if
    its ReLU output is 0 for every example. Return the share of dead units as a Python float.
    A dead unit gets no gradient, so it cannot learn.
    """
    raise NotImplementedError


def handmade_abs() -> nn.Sequential:
    """Exercise 4 (hard).

    Return Sequential(Linear(1, 2), ReLU(), Linear(2, 1)) with weights that YOU choose, so
    that the network computes the absolute value |x| exactly. Do not train it.
    """
    raise NotImplementedError
