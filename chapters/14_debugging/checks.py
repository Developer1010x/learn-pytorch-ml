import copy

import torch
import torch.nn.functional as F
from torch import nn

from learn.checker import check, close, same


def small_problem():
    torch.manual_seed(0)
    x = torch.randn(24, 5)
    return x, torch.arange(24) % 3


@check(
    "Exercise 1: first_loss_ok",
    "math.log(classes) is the expected value. Compare with abs(...) < 0.5.",
    "F.cross_entropy(model(x), y).item() gives a Python float, so the result is a bool.",
)
def first(work):
    x, y = small_problem()
    model = nn.Linear(5, 3)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    same(work.first_loss_ok(model, x, y, 3), True, "for a model with loss log(3), first_loss_ok")
    same(work.first_loss_ok(model, x, y, 10), False, "if we expect 10 classes, first_loss_ok")
    nn.init.normal_(model.weight, std=50)
    same(work.first_loss_ok(model, x, y, 3), False, "for a model with huge weights, first_loss_ok")


@check(
    "Exercise 2: layers_without_gradient",
    "Loop over model.named_parameters() and test p.grad.",
    "Test `p.grad is None` first. Then (p.grad == 0).all().",
)
def gradients(work):
    x, y = small_problem()
    model = nn.ModuleDict({"a": nn.Linear(5, 4), "b": nn.Linear(4, 3), "unused": nn.Linear(2, 2)})
    F.cross_entropy(model["b"](model["a"](x) * 0), y).backward()
    expected = ["a.weight", "a.bias", "b.weight", "unused.weight", "unused.bias"]
    same(work.layers_without_gradient(model), expected, "layers_without_gradient(model)")


@check(
    "Exercise 3: repair_training",
    "Compare it line by line with the training loop in chapter 7.",
    "Look for: the mode of the model, a softmax too many (chapter 5), old gradients (chapter 3).",
)
def repair(work):
    x, y = small_problem()
    torch.manual_seed(1)
    # Dropout with p=0 changes nothing, but it remembers the mode it was used in.
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Dropout(0.0), nn.Linear(16, 3))
    twin = copy.deepcopy(model)
    modes = []
    model[2].register_forward_hook(lambda module, args, output: modes.append(module.training))
    losses = work.repair_training(model, x, y, 5, 0.1)
    expected = []
    optimizer = torch.optim.SGD(twin.parameters(), lr=0.1)
    for _ in range(5):
        loss = F.cross_entropy(twin(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        expected.append(loss.item())
    if abs(losses[0] - expected[0]) > 1e-4:
        raise AssertionError("The first loss is already wrong. What goes into F.cross_entropy?")
    if len(losses) != 5 or abs(losses[2] - expected[2]) > 1e-4:
        raise AssertionError("The first loss is right, but later ones are not. What adds up?")
    close(torch.tensor(losses), torch.tensor(expected), "the losses")
    if not all(modes):
        raise AssertionError("The model was in evaluation mode, so dropout would be off.")


@check(
    "Exercise 4: can_overfit",
    "copy.deepcopy(model) gives you a copy with its own weights.",
    "Create the optimizer from the copy. Compute the final loss after the last step.",
)
def overfit(work):
    x, y = small_problem()
    torch.manual_seed(1)
    good = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 3))
    before = copy.deepcopy(good.state_dict())
    same(work.can_overfit(good, x, y), True, "for a correct model, can_overfit")
    for name, value in good.state_dict().items():
        if not torch.equal(value, before[name]):
            raise AssertionError("The weights of the original model changed. Train a copy.")
    blind = nn.Sequential(nn.Linear(5, 3), nn.Softmax(dim=1))  # softmax twice
    same(work.can_overfit(blind, x, y), False, "for a model with a softmax too many, can_overfit")
