"""Solutions for chapter 2."""

import torch


def centre_columns(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=0)


def pick_scores(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return scores[torch.arange(len(labels)), labels]


def pairwise_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    difference = a[:, None, :] - b[None, :, :]  # (n, 1, d) - (1, m, d) -> (n, m, d)
    return (difference**2).sum(dim=2).sqrt()


def batch_bilinear(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.einsum("np,pq,nq->n", x, w, y)
