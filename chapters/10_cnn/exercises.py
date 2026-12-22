"""Chapter 10 exercises: convolutions. Check with: uv run learn check 10"""

import torch


def output_size(size: int, kernel: int, padding: int = 0, stride: int = 1) -> int:
    """Exercise 1 (easy).

    Return the number of rows after a convolution on an image with `size` rows.
    """
    raise NotImplementedError


def convolve(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Exercise 2 (medium).

    `image` has shape (rows, cols) and `kernel` has shape (k, k). Slide the kernel over the
    image with stride 1 and no padding. Do not use conv2d or unfold; loops are fine.
    """
    raise NotImplementedError


def receptive_field(layers: list[tuple[int, int]]) -> int:
    """Exercise 3 (hard).

    `layers` holds (kernel, stride) for each layer, first layer first. Return how many
    input rows can influence ONE output value of the last layer.
    One 3x3 layer sees 3 rows. Two 3x3 layers with stride 1 see 5 rows.
    """
    raise NotImplementedError


def random_shift(
    images: torch.Tensor, distance: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Exercise 4 (hard).

    `images` has shape (n, channels, rows, cols). Move EACH image left or right by its own
    random whole number of columns, from -distance to +distance (both included). Fill the
    empty columns with 0. Pixels that leave the image are lost. Pass `generator` to
    torch.randint. The shape does not change, and the input must not change.
    """
    raise NotImplementedError
