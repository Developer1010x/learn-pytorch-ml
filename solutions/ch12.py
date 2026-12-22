"""Solutions for chapter 12."""

import torch


def attention_weights(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    scores = query @ key.transpose(-2, -1) / key.shape[-1] ** 0.5
    return torch.softmax(scores, dim=-1)


def causal_mask(length: int) -> torch.Tensor:
    return torch.ones(length, length, dtype=torch.bool).tril()


def padding_mask(tokens: torch.Tensor) -> torch.Tensor:
    return (tokens != 0)[:, None, :]


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    batch, length, size = x.shape
    return x.reshape(batch, length, heads, size // heads).transpose(1, 2)


def join_heads(x: torch.Tensor) -> torch.Tensor:
    batch, heads, length, part = x.shape
    return x.transpose(1, 2).reshape(batch, length, heads * part)
