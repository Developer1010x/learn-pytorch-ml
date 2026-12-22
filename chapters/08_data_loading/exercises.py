"""Chapter 8 exercises: data loading. Check with: uv run learn check 08"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def batches_per_epoch(examples: int, batch_size: int, drop_last: bool) -> int:
    """Exercise 1 (easy).

    Return the number of batches a DataLoader gives. Use arithmetic, not a DataLoader.
    """
    raise NotImplementedError


class PenguinDataset(Dataset):
    """Exercise 2 (medium).

    `rows` is a list of dicts, as returned by learn.data.load_penguins(). Item i is a pair:
    - a float32 tensor of shape (2,) with flipper_length_mm and body_mass_g, in that order
    - the class number, as a Python int: the position of the species in `species`
    """

    def __init__(self, rows: list[dict], species: list[str]):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        raise NotImplementedError


def epoch_accuracy(model: nn.Module, loader: DataLoader) -> float:
    """Exercise 3 (medium).

    Return the accuracy over ALL examples in the loader, as a Python float.
    Every example must count the same, also those in a small last batch.
    """
    raise NotImplementedError


def balanced_weights(labels: torch.Tensor) -> torch.Tensor:
    """Exercise 4 (hard).

    `labels` has shape (n,), dtype int64, and some classes are rare. Return a float32 tensor
    of shape (n,) with one weight per example, equal to 1 / (number of examples with the
    same label). With these weights, torch.utils.data.WeightedRandomSampler picks every
    class equally often.
    """
    raise NotImplementedError
