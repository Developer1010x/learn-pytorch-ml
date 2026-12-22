"""Chapter 2 exercises: broadcasting. Check your answers with: uv run learn check 02

Do not use Python loops in this chapter.
"""

import torch


def centre_columns(x: torch.Tensor) -> torch.Tensor:
    """Exercise 1 (easy).

    `x` has shape (n, d). Subtract from each column its own mean, so that every
    column of the result has mean 0.
    """
    raise NotImplementedError


def pick_scores(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Exercise 2 (medium).

    `scores` has shape (n, classes) and `labels` has shape (n,).
    Return shape (n,): for each row, the score in the column given by its label.
    """
    raise NotImplementedError


def pairwise_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exercise 3 (medium).

    `a` has shape (n, d) and `b` has shape (m, d). Each row is a point.
    Return shape (n, m): the straight-line distance from each point in `a` to each in `b`.
    Use broadcasting, not torch.cdist.
    """
    raise NotImplementedError


def batch_bilinear(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exercise 4 (hard).

    `x` has shape (n, p), `w` has shape (p, q) and `y` has shape (n, q).
    Return shape (n,). Entry i is the sum over p and q of x[i, p] * w[p, q] * y[i, q].
    One call to torch.einsum is enough.
    """
    raise NotImplementedError
