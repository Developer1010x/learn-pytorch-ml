"""Chapter 7 exercises: nn.Module. Check with: uv run learn check 07"""

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Exercise 1 (easy).

    Return how many single numbers in the model will be trained. Do not count
    parameters with requires_grad=False.
    """
    raise NotImplementedError


class MyLinear(nn.Module):
    """Exercise 2 (medium).

    Your own nn.Linear. Use nn.Parameter for `weight`, with shape (outputs, inputs), and
    for `bias`, with shape (outputs,). Start the weight with small random numbers and the
    bias with zeros. forward receives (n, inputs) and returns (n, outputs).
    """

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
) -> float:
    """Exercise 3 (medium).

    Train once on every (x, labels) pair in `batches`, with cross-entropy.
    Put the model in training mode first. Return the mean of the batch losses as a float.
    """
    raise NotImplementedError


def predict_probabilities(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Exercise 4 (hard).

    Return class probabilities, shape (n, classes), in evaluation mode and with no
    gradient recording. Afterwards the model must be in the mode it was in before,
    even if the model raises an error.
    """
    raise NotImplementedError
