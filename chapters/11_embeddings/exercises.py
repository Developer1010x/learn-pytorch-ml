"""Chapter 11 exercises: embeddings. Check with: uv run learn check 11"""

import torch


def build_vocabulary(sentences: list[list[str]], min_count: int) -> dict[str, int]:
    """Exercise 1 (easy).

    Each sentence is a list of words. Return a dict from word to number:
    "<pad>" is 0 and "<unknown>" is 1. Then come the words that occur at least `min_count`
    times in total, the most frequent first. Sort words with equal counts by alphabet.
    """
    raise NotImplementedError


def embed(table: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Exercise 2 (easy).

    `table` has shape (words, size) and `tokens` has shape (batch, length).
    Return shape (batch, length, size). Do not use nn.Embedding or F.embedding.
    """
    raise NotImplementedError


def masked_mean(vectors: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Exercise 3 (medium).

    `vectors` has shape (batch, length, size) and `lengths` has shape (batch,). In row i,
    only the first lengths[i] vectors are real words, and the rest is padding.
    Return shape (batch, size): the mean of the real vectors. Each length is at least 1.
    """
    raise NotImplementedError


def most_similar(table: torch.Tensor, word: int, count: int) -> list[int]:
    """Exercise 4 (hard).

    Return the numbers of the `count` words whose vectors have the highest cosine similarity
    with the vector of `word`, best first. Do not include `word` itself.
    Cosine similarity is the dot product of two vectors after scaling both to length 1.
    """
    raise NotImplementedError
