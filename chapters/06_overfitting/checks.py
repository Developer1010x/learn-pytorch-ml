import torch

from learn.checker import check, close, same


@check(
    "Exercise 1: split_indices",
    "torch.randperm(n, generator=...) gives the numbers 0 to n - 1 in random order.",
    "generator = torch.Generator().manual_seed(seed). Then cut the result into three slices.",
)
def split(work):
    train, val, test = work.split_indices(103, 0.2, 0.1, seed=5)
    same((len(train), len(val), len(test)), (73, 20, 10), "the sizes of (train, val, test)")
    together = torch.cat([train, val, test])
    if sorted(together.tolist()) != list(range(103)):
        raise AssertionError("Some rows are missing or are in two sets.")
    if together.tolist() == list(range(103)):
        raise AssertionError("The rows are not in random order.")
    again = torch.cat(work.split_indices(103, 0.2, 0.1, seed=5))
    if not torch.equal(together, again):
        raise AssertionError("The same seed gave a different split.")
    if torch.equal(together, torch.cat(work.split_indices(103, 0.2, 0.1, seed=6))):
        raise AssertionError("A different seed gave the same split.")


@check(
    "Exercise 2: scale_with_training",
    "Compute mean and std once, from `train`.",
    "`other` will not have mean exactly 0 afterwards. That is correct.",
)
def scale(work):
    train = torch.tensor([[1.0, 10], [2, 20], [3, 30]])
    other = torch.tensor([[5.0, 20], [2, 0]])
    a, b = work.scale_with_training(train, other)
    close(a, torch.tensor([[-1.0, -1], [0, 0], [1, 1]]), "scaled train")
    close(b, torch.tensor([[3.0, 0], [0, -2]]), "scaled other")


@check(
    "Exercise 3: best_epoch",
    "Remember two things while you loop: the best index, and how long ago it was.",
    "Stop when the current index minus the best index reaches `patience`.",
)
def early(work):
    same(work.best_epoch([5.0, 4.0, 3.0, 3.5, 3.6, 1.0], patience=2), 2, "patience 2")
    same(work.best_epoch([5.0, 4.0, 3.0, 3.5, 3.6, 1.0], patience=3), 5, "patience 3")
    same(work.best_epoch([2.0, 2.0, 2.0], patience=5), 0, "a loss that never improves")


@check(
    "Exercise 4: k_fold",
    "torch.arange(n).tensor_split(k) cuts the rows into k nearly equal parts.",
    "For each part, the training indices are all the other parts joined with torch.cat.",
)
def folds(work):
    pairs = work.k_fold(10, 3)
    same(len(pairs), 3, "the number of folds")
    sizes = sorted(len(val) for _, val in pairs)
    same(sizes, [3, 3, 4], "the validation sizes")
    same(sorted(torch.cat([v for _, v in pairs]).tolist()), list(range(10)), "all validation rows")
    for train, val in pairs:
        same(sorted(train.tolist() + val.tolist()), list(range(10)), "train and val of one fold")
