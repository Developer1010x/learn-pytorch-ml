import torch
import torch.nn.functional as F
from torch import nn

from learn.checker import check, close, same


@check(
    "Exercise 1: output_size",
    "The formula is in the lesson, in the section 'Output size'.",
)
def size(work):
    for n, k, p, s in [(8, 3, 0, 1), (8, 3, 1, 1), (8, 3, 1, 2), (7, 2, 0, 2), (224, 7, 3, 2)]:
        expected = nn.Conv2d(1, 1, k, padding=p, stride=s)(torch.zeros(1, 1, n, n)).shape[2]
        same(work.output_size(n, k, p, s), expected, f"output_size({n}, {k}, {p}, {s})")


@check(
    "Exercise 2: convolve",
    "The output has (rows - k + 1, cols - k + 1) values. Fill it with two loops.",
    "Each value is (image[r : r + k, c : c + k] * kernel).sum().",
)
def conv(work):
    torch.manual_seed(0)
    image, kernel = torch.rand(6, 9), torch.rand(3, 3)
    expected = F.conv2d(image[None, None], kernel[None, None])[0, 0]
    close(work.convolve(image, kernel), expected, "convolve(image, kernel)")


@check(
    "Exercise 3: receptive_field",
    "Start with field = 1 and step = 1. What does each layer add?",
    "For each layer: field += (kernel - 1) * step, and then step *= stride.",
)
def field(work):
    same(work.receptive_field([(3, 1)]), 3, "one 3x3 layer")
    same(work.receptive_field([(3, 1), (3, 1)]), 5, "two 3x3 layers")
    same(work.receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]), 10, "the CNN from the lesson")
    same(work.receptive_field([(7, 2), (3, 2), (3, 1)]), 19, "layers with stride 2")


@check(
    "Exercise 4: random_shift",
    "Start from torch.zeros_like(images) and copy the visible part of each image.",
    "For shift s > 0: out[i, :, :, s:] = images[i, :, :, :-s]. Handle s < 0 and s == 0 too.",
)
def shift(work):
    images = torch.arange(1.0, 6.0).expand(200, 2, 3, 5).clone()
    before = images.clone()
    out = work.random_shift(images, 2, torch.Generator().manual_seed(0))
    if not torch.equal(images, before):
        raise AssertionError("The input was changed.")
    same(tuple(out.shape), (200, 2, 3, 5), "the shape of the result")
    allowed = {
        -2: [3.0, 4, 5, 0, 0],
        -1: [2.0, 3, 4, 5, 0],
        0: [1.0, 2, 3, 4, 5],
        1: [0.0, 1, 2, 3, 4],
        2: [0.0, 0, 1, 2, 3],
    }
    seen = set()
    for picture in out:
        rows = picture.reshape(-1, 5).tolist()
        matches = [s for s, row in allowed.items() if all(r == row for r in rows)]
        if not matches:
            raise AssertionError(
                "An image was not moved correctly. A row [1, 2, 3, 4, 5] became\n"
                f"  {rows[0]}\nExpected one of {list(allowed.values())}"
            )
        seen.add(matches[0])
    if len(seen) == 1:
        raise AssertionError("All images moved by the same distance. Each needs its own.")
    if seen != set(allowed):
        raise AssertionError(f"With distance=2 only these shifts occurred: {sorted(seen)}")
