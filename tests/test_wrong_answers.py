"""The checks must refuse plausible wrong answers, not only empty ones.

Each case replaces one function in the solution with a mistake that learners make.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from learn.chapters import find_chapter
from learn.checker import load_checks, load_module, run_check


def zero_in_place(x):
    x[0] = 0
    return x


def fit_line_without_reset(x, y, learning_rate=0.1, steps=200):
    w, b = (torch.tensor(0.0, requires_grad=True) for _ in range(2))
    for _ in range(steps):
        ((w * x + b - y) ** 2).mean().backward()
        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
    return w.item(), b.item()


def naive_softmax(logits):
    return logits.exp() / logits.exp().sum(dim=1, keepdim=True)


def scale_separately(train, other):
    return tuple((x - x.mean(dim=0)) / x.std(dim=0) for x in (train, other))


def predict_and_stay_in_eval(model, x):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)


def mean_of_batch_accuracies(model, loader):
    scores = [(model(x).argmax(dim=1) == y).float().mean().item() for x, y in loader]
    return sum(scores) / len(scores)


def shift_all_together(images, distance, generator=None):
    s = torch.randint(-distance, distance + 1, (1,), generator=generator).item()
    moved = torch.zeros_like(images)
    cols = images.shape[3]
    start, stop = max(0, -s), min(cols, cols - s)
    moved[:, :, :, start + s : stop + s] = images[:, :, :, start:stop]
    return moved


def similar_without_scaling(table, word, count):
    scores = table @ table[word]
    scores[word] = -torch.inf
    return scores.topk(count).indices.tolist()


def freeze_without_eval(module):
    for p in module.parameters():
        p.requires_grad = False


def load_unsafely(path, model, optimizer):
    saved = torch.load(path, weights_only=False)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["epoch"]


def repair_two_of_three(model, x, y, steps, learning_rate):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    losses = []
    for _ in range(steps):
        loss = F.cross_entropy(model.eval()(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def hide_every_error(body, names, predict):
    import json

    try:
        data = json.loads(body)
        return 200, {"answer": predict([float(data[n]) for n in names])}
    except Exception as err:
        return 400, {"error": str(err)}


def unshuffled_split(n, val_share, test_share, seed):
    order = torch.arange(n)
    return order[:-30], order[-30:-10], order[-10:]


def mlp_without_activation(sizes):
    return nn.Sequential(*[nn.Linear(a, b) for a, b in zip(sizes, sizes[1:], strict=False)])


CASES = [
    ("01", "make_grid", lambda r, c: torch.arange(r * c).reshape(r, c)),
    ("01", "to_channels_first", lambda x: x.reshape(x.shape[2], x.shape[0], x.shape[1])),
    ("01", "zero_first_row", zero_in_place),
    ("02", "centre_columns", lambda x: x - x.mean()),
    ("02", "centre_columns", lambda x: x - x.mean(dim=1, keepdim=True)),
    ("02", "pick_scores", lambda s, y: s[:, y]),
    ("03", "slope_at", lambda f, v: f(torch.tensor(v)).item()),
    ("04", "fit_line", fit_line_without_reset),
    ("05", "stable_softmax", naive_softmax),
    ("05", "cross_entropy", lambda s, y: F.nll_loss(torch.softmax(s, 1), y)),
    ("06", "scale_with_training", scale_separately),
    ("06", "split_indices", unshuffled_split),
    ("06", "best_epoch", lambda losses, patience: losses.index(min(losses))),
    ("07", "count_parameters", lambda m: sum(p.numel() for p in m.parameters())),
    ("07", "predict_probabilities", predict_and_stay_in_eval),
    ("08", "batches_per_epoch", lambda n, b, drop: n // b),
    ("08", "epoch_accuracy", mean_of_batch_accuracies),
    ("09", "build_mlp", mlp_without_activation),
    ("09", "dead_share", lambda h: (h <= 0).float().mean().item() + 0.1),
    ("10", "receptive_field", lambda layers: 1 + sum(k - 1 for k, _ in layers)),
    ("10", "random_shift", shift_all_together),
    ("11", "masked_mean", lambda v, lengths: v.mean(dim=1)),
    ("11", "most_similar", similar_without_scaling),
    ("12", "attention_weights", lambda q, k: torch.softmax(q @ k.mT, dim=-1)),
    ("12", "attention_weights", lambda q, k: torch.softmax(q @ k.mT / 2, dim=1)),
    ("12", "causal_mask", lambda n: torch.ones(n, n, dtype=torch.bool).triu()),
    ("12", "split_heads", lambda x, h: x.reshape(x.shape[0], h, x.shape[1], -1)),
    ("13", "freeze", freeze_without_eval),
    ("14", "repair_training", repair_two_of_three),
    ("15", "load_checkpoint", load_unsafely),
    ("15", "input_is_usual", lambda x, m, s, limit: not bool((((x - m) / s).abs() > limit).any())),
    ("15", "answer_request", hide_every_error),
]


@pytest.mark.parametrize(
    ("number", "name", "wrong"),
    CASES,
    ids=[f"{n}-{name}-{i}" for i, (n, name, _) in enumerate(CASES)],
)
def test_wrong_answer_is_refused(number, name, wrong):
    chapter = find_chapter(number)
    module = load_module(chapter.solution, f"mutated_{number}")
    assert hasattr(module, name)
    setattr(module, name, wrong)
    [item] = [c for c in load_checks(chapter.checks) if c.title.endswith(": " + name)]
    result = run_check(item, module)
    assert result.status in ("wrong", "error")
    assert result.message
