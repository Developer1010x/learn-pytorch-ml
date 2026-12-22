"""Solutions for chapter 8."""

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def batches_per_epoch(examples: int, batch_size: int, drop_last: bool) -> int:
    if drop_last:
        return examples // batch_size
    return (examples + batch_size - 1) // batch_size


class PenguinDataset(Dataset):
    def __init__(self, rows: list[dict], species: list[str]):
        self.rows = rows
        self.species = species

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        row = self.rows[i]
        x = torch.tensor([row["flipper_length_mm"], row["body_mass_g"]], dtype=torch.float32)
        return x, self.species.index(row["species"])


def epoch_accuracy(model: nn.Module, loader: DataLoader) -> float:
    correct = seen = 0
    model.eval()
    with torch.no_grad():
        for x, labels in loader:
            correct += (model(x).argmax(dim=1) == labels).sum().item()
            seen += len(labels)
    return correct / seen


def balanced_weights(labels: torch.Tensor) -> torch.Tensor:
    counts = labels.bincount()
    return 1.0 / counts[labels]
