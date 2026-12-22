import torch

from learn.checker import check, close


@check(
    "Exercise 1: centre_columns",
    "To get one mean per column, the rows must disappear. Which dim is that?",
    "x.mean(dim=0) has shape (d,), and (n, d) minus (d,) broadcasts correctly.",
)
def centre(work):
    # Square on purpose: a mean over the wrong dimension also broadcasts here.
    x = torch.tensor([[1.0, 10.0], [3.0, 30.0]])
    close(work.centre_columns(x), torch.tensor([[-1.0, -10], [1, 10]]), "centre_columns(x)")
    x = torch.tensor([[1.0, 0, 2], [3, 0, 4], [5, 3, 0], [7, 1, 2]])
    close(work.centre_columns(x), x - x.sum(0) / 4, "centre_columns(x)")


@check(
    "Exercise 2: pick_scores",
    "Give two index tensors: one for the rows and one for the columns.",
    "The row index is torch.arange(n). scores[:, labels] is different: it gives (n, n).",
)
def pick(work):
    scores = torch.tensor([[0.1, 0.9, 0.0], [0.3, 0.3, 0.4], [0.8, 0.1, 0.1]])
    labels = torch.tensor([1, 2, 0])
    close(work.pick_scores(scores, labels), torch.tensor([0.9, 0.4, 0.8]), "pick_scores(...)")


@check(
    "Exercise 3: pairwise_distances",
    "You want shape (n, m, d) for the differences. Where must each input get a new dimension?",
    "a[:, None, :] is (n, 1, d) and b[None, :, :] is (1, m, d). Then square, sum over d, sqrt.",
)
def distances(work):
    a = torch.tensor([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    b = torch.tensor([[0.0, 0.0], [3.0, 0.0]])
    expected = torch.tensor([[0.0, 3.0], [5.0, 4.0], [10.0, 73.0**0.5]])
    close(work.pairwise_distances(a, b), expected, "pairwise_distances(a, b)")


@check(
    "Exercise 4: batch_bilinear",
    "Give each dimension a letter: x is 'np', w is 'pq', y is 'nq'.",
    "Only n is in the answer, so the part after the arrow is just 'n'.",
)
def bilinear(work):
    torch.manual_seed(0)
    x, w, y = torch.rand(5, 3), torch.rand(3, 4), torch.rand(5, 4)
    expected = torch.stack([x[i] @ w @ y[i] for i in range(5)])
    close(work.batch_bilinear(x, w, y), expected, "batch_bilinear(x, w, y)")
