"""Chapter 6 exercises: honest evaluation. Check with: uv run learn check 06"""

import torch


def split_indices(
    n: int, val_share: float, test_share: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exercise 1 (easy).

    Return (train, val, test): three 1-D int64 tensors that together hold each number
    from 0 to n - 1 exactly once, in random order. The sizes of val and test are
    int(n * share). The same seed must give the same split.
    """
    raise NotImplementedError


def scale_with_training(
    train: torch.Tensor, other: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 2 (medium).

    Both inputs have shape (rows, d). Scale the columns of both, but use the mean and
    standard deviation of `train` for both. Return (scaled train, scaled other).
    """
    raise NotImplementedError


def best_epoch(val_losses: list[float], patience: int) -> int:
    """Exercise 3 (medium).

    Early stopping. Read the losses in order. Stop as soon as `patience` epochs in a row
    did not improve on the best loss so far. Return the index of the best epoch seen
    before stopping. Losses after the stopping point must not matter.
    """
    raise NotImplementedError


def k_fold(n: int, k: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Exercise 4 (hard).

    Return k pairs (train indices, validation indices) for the rows 0 to n - 1. Every row
    is in exactly one validation set, and never in the training set of the same pair.
    The sizes of the validation sets differ by at most 1. No shuffling is needed.
    """
    raise NotImplementedError
