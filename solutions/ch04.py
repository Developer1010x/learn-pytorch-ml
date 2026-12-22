"""Solutions for chapter 4."""

import torch


def standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=0)) / x.std(dim=0)


def descent_step(parameters: list[torch.Tensor], learning_rate: float) -> None:
    with torch.no_grad():
        for p in parameters:
            p -= learning_rate * p.grad
            p.grad = None


def fit_line(
    x: torch.Tensor, y: torch.Tensor, learning_rate: float = 0.1, steps: int = 200
) -> tuple[float, float]:
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    for _ in range(steps):
        loss = ((w * x + b - y) ** 2).mean()
        loss.backward()
        descent_step([w, b], learning_rate)
    return w.item(), b.item()


def fit_with_momentum(
    x: torch.Tensor,
    y: torch.Tensor,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    steps: int = 20,
) -> list[float]:
    parameters = [torch.tensor(0.0, requires_grad=True) for _ in range(2)]
    velocities = [torch.tensor(0.0) for _ in parameters]
    losses = []
    for _ in range(steps):
        w, b = parameters
        loss = ((w * x + b - y) ** 2).mean()
        loss.backward()
        losses.append(loss.item())
        with torch.no_grad():
            for p, velocity in zip(parameters, velocities, strict=True):
                velocity.mul_(momentum).add_(p.grad)
                p -= learning_rate * velocity
                p.grad = None
    return losses
