"""Chapter 12 exercises: attention. Check with: uv run learn check 12"""

import torch


def attention_weights(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Exercise 1 (easy).

    `query` has shape (batch, q, size) and `key` has shape (batch, k, size).
    Return the attention weights, shape (batch, q, k). Remember the scaling.
    """
    raise NotImplementedError


def causal_mask(length: int) -> torch.Tensor:
    """Exercise 2 (easy).

    Return a bool tensor of shape (length, length). Entry [i, j] is True if position i may
    look at position j, which means that j is not later than i.
    """
    raise NotImplementedError


def padding_mask(tokens: torch.Tensor) -> torch.Tensor:
    """Exercise 3 (medium).

    `tokens` has shape (batch, length), and 0 means padding. Return a bool tensor of shape
    (batch, 1, length) that is True for real tokens. The 1 lets it broadcast over queries.
    """
    raise NotImplementedError


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """Exercise 4a (hard).

    Multi-head attention cuts each vector into `heads` equal parts and runs attention on
    each part. Turn shape (batch, length, size) into (batch, heads, length, size // heads).
    Head 0 gets the first part of each vector, head 1 the second, and so on.
    """
    raise NotImplementedError


def join_heads(x: torch.Tensor) -> torch.Tensor:
    """Exercise 4b (hard).

    The opposite of split_heads: (batch, heads, length, part) to (batch, length, size).
    """
    raise NotImplementedError
