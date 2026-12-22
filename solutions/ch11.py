"""Solutions for chapter 11."""

from collections import Counter

import torch


def build_vocabulary(sentences: list[list[str]], min_count: int) -> dict[str, int]:
    counts = Counter(word for sentence in sentences for word in sentence)
    kept = [word for word in counts if counts[word] >= min_count]
    kept.sort(key=lambda word: (-counts[word], word))
    return {word: i for i, word in enumerate(["<pad>", "<unknown>"] + kept)}


def embed(table: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    return table[tokens]


def masked_mean(vectors: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(vectors.shape[1], device=vectors.device)
    mask = (positions[None, :] < lengths[:, None]).unsqueeze(-1)
    return (vectors * mask).sum(dim=1) / lengths[:, None]


def most_similar(table: torch.Tensor, word: int, count: int) -> list[int]:
    unit = table / table.norm(dim=1, keepdim=True)
    scores = unit @ unit[word]
    scores[word] = -torch.inf
    return scores.topk(count).indices.tolist()
