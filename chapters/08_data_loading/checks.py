import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learn.checker import check, close, same


@check(
    "Exercise 1: batches_per_epoch",
    "10 examples in batches of 4: that is 4, 4 and 2. With drop_last, only 4 and 4.",
    "Round down with n // b. Round up with (n + b - 1) // b.",
)
def count(work):
    for n, b in [(10, 4), (8, 4), (3, 4), (3823, 64)]:
        for drop in (False, True):
            expected = len(DataLoader(range(n), batch_size=b, drop_last=drop))
            same(
                work.batches_per_epoch(n, b, drop), expected, f"batches_per_epoch({n}, {b}, {drop})"
            )


@check(
    "Exercise 2: PenguinDataset",
    "Save `rows` and `species` in __init__. Build the tensor in __getitem__.",
    "species.index(row['species']) gives the class number.",
)
def dataset(work):
    rows = [
        {"species": "Gentoo", "flipper_length_mm": 210.0, "body_mass_g": 5000.0, "sex": "male"},
        {"species": "Adelie", "flipper_length_mm": 180.0, "body_mass_g": 3700.0, "sex": "female"},
        {"species": "Adelie", "flipper_length_mm": 190.0, "body_mass_g": 3900.0, "sex": "male"},
    ]
    data = work.PenguinDataset(rows, ["Adelie", "Gentoo"])
    same(len(data), 3, "len(dataset)")
    x, label = data[0]
    close(x, torch.tensor([210.0, 5000.0]), "the inputs of item 0")
    same(label, 1, "the label of item 0")
    x, labels = next(iter(DataLoader(data, batch_size=3)))
    same(tuple(x.shape), (3, 2), "the shape of a batch")
    same(labels.tolist(), [1, 0, 0], "the labels of a batch")


@check(
    "Exercise 3: epoch_accuracy",
    "Keep two running totals: correct answers and examples seen. Divide once, at the end.",
    "Do not take the mean of the accuracy of each batch.",
)
def accuracy(work):
    # The identity model: the inputs are already logits.
    logits = torch.tensor([[1.0, 0], [1, 0], [1, 0], [0, 1], [0, 1]])
    labels = torch.tensor([0, 0, 1, 1, 0])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=4)
    out = work.epoch_accuracy(nn.Identity(), loader)
    if out == 0.375:
        raise AssertionError("This is the mean of the batch accuracies. The last batch is smaller.")
    close(torch.tensor(out), torch.tensor(0.6), "epoch_accuracy(model, loader)")


@check(
    "Exercise 4: balanced_weights",
    "labels.bincount() counts how many times each label occurs.",
    "counts[labels] gives, for every example, the count of its own class.",
)
def weights(work):
    labels = torch.tensor([0, 0, 0, 0, 2, 2, 3])
    expected = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 1.0])
    close(work.balanced_weights(labels), expected, "balanced_weights(labels)")
