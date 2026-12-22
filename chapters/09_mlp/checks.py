import torch
from torch import nn

from learn.checker import check, close, same


@check(
    "Exercise 1: merge_linear",
    "Write it out: (x @ W1.T + b1) @ W2.T + b2. What is multiplied by x? What is left over?",
    "The new weight is W2 @ W1 and the new bias is W2 @ b1 + b2. Assign inside torch.no_grad().",
)
def merge(work):
    torch.manual_seed(0)
    first, second = nn.Linear(4, 6), nn.Linear(6, 3)
    merged = work.merge_linear(first, second)
    if not isinstance(merged, nn.Linear):
        raise AssertionError("Return one nn.Linear.")
    x = torch.randn(5, 4)
    close(merged(x), second(first(x)), "merged(x)")


@check(
    "Exercise 2: build_mlp",
    "Loop over pairs of neighbours: zip(sizes, sizes[1:]).",
    "Add Linear and ReLU for every pair, then remove the last ReLU. nn.Sequential(*layers).",
)
def build(work):
    for sizes in ([64, 32, 10], [5, 2], [8, 7, 6, 5]):
        model = work.build_mlp(sizes)
        got = [
            (m.in_features, m.out_features) if isinstance(m, nn.Linear) else type(m).__name__
            for m in model
        ]
        expected = []
        for pair in zip(sizes, sizes[1:], strict=False):
            expected += [pair, "ReLU"]
        same(got, expected[:-1], f"the layers of build_mlp({sizes})")


@check(
    "Exercise 3: dead_share",
    "A unit is dead if none of its values is greater than 0. Units are columns.",
    "(hidden <= 0).all(dim=0) gives one True or False per unit.",
)
def dead(work):
    hidden = torch.tensor([[1.0, -1.0, 0.0, 2.0], [-3.0, -2.0, -1.0, 5.0]])
    same(work.dead_share(hidden), 0.5, "dead_share(hidden)")


@check(
    "Exercise 4: handmade_abs",
    "|x| = relu(x) + relu(-x). So you need two hidden units.",
    "First weight [[1], [-1]], second weight [[1, 1]], and every bias 0.",
)
def absolute(work):
    model = work.handmade_abs()
    shape = [type(m).__name__ for m in model]
    same(shape, ["Linear", "ReLU", "Linear"], "the layers of your model")
    x = torch.tensor([[-3.0], [-0.5], [0.0], [2.0]])
    close(model(x), x.abs(), "your network's output")
