"""Solutions for chapter 10."""

import torch


def output_size(size: int, kernel: int, padding: int = 0, stride: int = 1) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def convolve(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    k = len(kernel)
    rows, cols = image.shape
    output = torch.zeros(rows - k + 1, cols - k + 1)
    for r in range(output.shape[0]):
        for c in range(output.shape[1]):
            output[r, c] = (image[r : r + k, c : c + k] * kernel).sum()
    return output


def receptive_field(layers: list[tuple[int, int]]) -> int:
    field = step = 1  # step: how many input rows lie between two neighbouring values
    for kernel, stride in layers:
        field += (kernel - 1) * step
        step *= stride
    return field


def random_shift(
    images: torch.Tensor, distance: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    cols = images.shape[3]
    shifts = torch.randint(-distance, distance + 1, (len(images),), generator=generator)
    moved = torch.zeros_like(images)
    for i, s in enumerate(shifts.tolist()):
        # Copy columns [start, stop) of the input to the same columns moved by s.
        start, stop = max(0, -s), min(cols, cols - s)
        moved[i, :, :, start + s : stop + s] = images[i, :, :, start:stop]
    return moved
