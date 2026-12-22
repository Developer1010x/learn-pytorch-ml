import torch
import torch.nn.functional as F

from learn.checker import check, close, same

LOGITS = torch.tensor([[2.0, 0.0, -1.0], [0.5, 0.5, 3.0], [-1.0, 4.0, 1.0], [0.0, 1.0, 0.5]])
LABELS = torch.tensor([0, 2, 2, 1])


@check(
    "Exercise 1: stable_softmax",
    "Subtract the largest score of each row before you use exp().",
    "x.amax(dim=1, keepdim=True) keeps the shape (n, 1), so it broadcasts over each row.",
)
def softmax(work):
    close(work.stable_softmax(LOGITS), torch.softmax(LOGITS, dim=1), "stable_softmax(logits)")
    big = torch.tensor([[1000.0, 1000.0, 0.0], [-1000.0, -1001.0, -1002.0]])
    close(work.stable_softmax(big), torch.softmax(big, dim=1), "stable_softmax(very large scores)")


@check(
    "Exercise 2: accuracy",
    "argmax(dim=1) gives the predicted class for each row.",
    "Compare with ==, convert to float, take the mean, and use .item().",
)
def acc(work):
    same(work.accuracy(LOGITS, LABELS), 0.75, "accuracy(logits, labels)")


@check(
    "Exercise 3: cross_entropy",
    "log_softmax over the classes gives log probabilities, shape (n, classes).",
    "Pick one value per row, as in pick_scores from chapter 2. Then take the mean and negate.",
)
def loss(work):
    close(work.cross_entropy(LOGITS, LABELS), F.cross_entropy(LOGITS, LABELS), "cross_entropy(...)")


@check(
    "Exercise 4: recall_per_class",
    "For one class c: mask = labels == c. Then look at predicted[mask].",
    "The mean of an empty float tensor is already nan, so you need no special case.",
)
def recall(work):
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 3])
    predicted = torch.tensor([0, 0, 0, 1, 1, 0, 3])
    expected = torch.tensor([0.75, 0.5, float("nan"), 1.0])
    close(work.recall_per_class(labels, predicted, 4), expected, "recall_per_class(...)")
