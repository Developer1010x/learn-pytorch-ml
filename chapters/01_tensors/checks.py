import torch

from learn.checker import check, close, same


@check(
    "Exercise 1: make_grid",
    "torch.arange(n) counts from 0 to n - 1. How many numbers do you need in total?",
    "Look at the dtype too: torch.arange(6) gives int64. Try .float() or dtype=torch.float32.",
)
def grid(work):
    close(work.make_grid(2, 3), torch.tensor([[0.0, 1, 2], [3, 4, 5]]), "make_grid(2, 3)")
    close(work.make_grid(4, 1), torch.tensor([[0.0], [1], [2], [3]]), "make_grid(4, 1)")


@check(
    "Exercise 2: to_channels_first",
    "This is a kind of transpose, so reshape gives mixed-up pixels.",
    "x.permute(...) takes the old position of each new dimension. Colours were at position 2.",
)
def channels_first(work):
    image = torch.arange(24).reshape(2, 4, 3)
    out = work.to_channels_first(image)
    expected = torch.stack([image[:, :, c] for c in range(3)])
    if isinstance(out, torch.Tensor) and torch.equal(out, image.reshape(3, 2, 4)):
        raise AssertionError(
            "The shape is right, but the pixels are mixed up. That is what reshape does."
        )
    close(out, expected, "to_channels_first(image)")


@check(
    "Exercise 3: zero_first_row",
    "Make a copy first, then write to the copy.",
    "copy = x.clone(), then assign to copy[0].",
)
def first_row(work):
    x = torch.ones(3, 2)
    out = work.zero_first_row(x)
    if not torch.equal(x, torch.ones(3, 2)):
        raise AssertionError("The input was changed. Your result is a view of it, not a copy.")
    close(out, torch.tensor([[0.0, 0], [1, 1], [1, 1]]), "zero_first_row(ones(3, 2))")


@check(
    "Exercise 4: strides_for",
    "The last dimension always has stride 1. Work from right to left.",
    "The stride of a dimension is the product of all the sizes to its right.",
)
def strides(work):
    for shape in [(2, 3), (4, 3, 5), (7,), (2, 1, 6, 3)]:
        same(work.strides_for(shape), torch.empty(shape).stride(), f"strides_for({shape})")
