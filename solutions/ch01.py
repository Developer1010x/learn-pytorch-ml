"""Solutions for chapter 1."""

import torch


def make_grid(rows: int, cols: int) -> torch.Tensor:
    return torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)


def to_channels_first(image: torch.Tensor) -> torch.Tensor:
    # New dimension 0 is old dimension 2, and so on.
    return image.permute(2, 0, 1)


def zero_first_row(x: torch.Tensor) -> torch.Tensor:
    copy = x.clone()
    copy[0] = 0
    return copy


def strides_for(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))
