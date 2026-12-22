"""Solutions for chapter 6."""

import torch


def split_indices(
    n: int, val_share: float, test_share: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val, n_test = int(n * val_share), int(n * test_share)
    return order[n_val + n_test :], order[:n_val], order[n_val : n_val + n_test]


def scale_with_training(
    train: torch.Tensor, other: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mean, std = train.mean(dim=0), train.std(dim=0)
    return (train - mean) / std, (other - mean) / std


def best_epoch(val_losses: list[float], patience: int) -> int:
    best = 0
    for i, loss in enumerate(val_losses):
        if loss < val_losses[best]:
            best = i
        elif i - best >= patience:
            break
    return best


def k_fold(n: int, k: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    parts = torch.arange(n).tensor_split(k)
    return [(torch.cat(parts[:i] + parts[i + 1 :]), parts[i]) for i in range(k)]
