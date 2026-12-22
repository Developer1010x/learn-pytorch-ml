"""Solutions for chapter 5."""

import torch


def stable_softmax(logits: torch.Tensor) -> torch.Tensor:
    positive = (logits - logits.amax(dim=1, keepdim=True)).exp()
    return positive / positive.sum(dim=1, keepdim=True)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == labels).float().mean().item()


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    log_probabilities = torch.log_softmax(logits, dim=1)
    return -log_probabilities[torch.arange(len(labels)), labels].mean()


def recall_per_class(labels: torch.Tensor, predicted: torch.Tensor, classes: int) -> torch.Tensor:
    recalls = [(predicted[labels == c] == c).float().mean() for c in range(classes)]
    return torch.stack(recalls)
