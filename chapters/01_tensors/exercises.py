"""Chapter 1 exercises: tensors. Check your answers with: uv run learn check 01"""

import torch


def make_grid(rows: int, cols: int) -> torch.Tensor:
    """Exercise 1 (easy).

    Return a float32 tensor of shape (rows, cols) that counts up from 0.
    make_grid(2, 3) is [[0., 1., 2.], [3., 4., 5.]].
    """
    raise NotImplementedError


def to_channels_first(image: torch.Tensor) -> torch.Tensor:
    """Exercise 2 (medium).

    `image` has shape (height, width, colours). Cameras and image files use this order.
    Return the same image with shape (colours, height, width), the order PyTorch uses.
    """
    raise NotImplementedError


def zero_first_row(x: torch.Tensor) -> torch.Tensor:
    """Exercise 3 (medium).

    Return a copy of `x` with the first row set to 0. Do not change `x` itself.
    """
    raise NotImplementedError


def strides_for(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Exercise 4 (hard).

    Return the strides of a contiguous tensor with this shape, without making a tensor.
    strides_for((2, 3)) is (3, 1).
    """
    raise NotImplementedError
