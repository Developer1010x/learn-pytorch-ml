"""Chapter 5 exercises: classification. Check with: uv run learn check 05"""

import torch


def stable_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Exercise 1 (easy).

    `logits` has shape (n, classes). Return probabilities of the same shape.
    It must also work for scores like 1000. Do not use torch.softmax.
    """
    raise NotImplementedError


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Exercise 2 (easy).

    `logits` has shape (n, classes) and `labels` has shape (n,).
    Return the share of rows where the highest score is at the label, as a Python float.
    """
    raise NotImplementedError


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Exercise 3 (medium).

    Return the mean of -log(probability of the correct class), as a 0-dimensional tensor.
    Use torch.log_softmax and indexing. Do not use F.cross_entropy or F.nll_loss.
    """
    raise NotImplementedError


def recall_per_class(labels: torch.Tensor, predicted: torch.Tensor, classes: int) -> torch.Tensor:
    """Exercise 4 (hard).

    `labels` and `predicted` have shape (n,). Return a float32 tensor of shape (classes,).
    Entry c is: of the rows whose label is c, the share that we predicted as c.
    If no row has label c, entry c is nan.
    """
    raise NotImplementedError
