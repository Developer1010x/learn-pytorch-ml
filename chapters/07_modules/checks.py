import copy

import torch
import torch.nn.functional as F
from torch import nn

from learn.checker import check, close, same


@check(
    "Exercise 1: count_parameters",
    "Loop over model.parameters(). p.numel() is the number of values in one tensor.",
    "Skip a parameter if p.requires_grad is False.",
)
def count(work):
    model = nn.Sequential(nn.Linear(4, 5), nn.Linear(5, 2))
    same(work.count_parameters(model), 37, "count_parameters(model)")
    model[0].weight.requires_grad = False
    same(work.count_parameters(model), 17, "with one frozen weight, count_parameters(model)")


@check(
    "Exercise 2: MyLinear",
    "self.weight = nn.Parameter(torch.randn(outputs, inputs) * 0.1). The bias is similar.",
    "forward is x @ self.weight.T + self.bias.",
)
def linear(work):
    layer = work.MyLinear(3, 2)
    shapes = {name: tuple(p.shape) for name, p in layer.named_parameters()}
    if shapes != {"weight": (2, 3), "bias": (2,)}:
        raise AssertionError(
            f"Expected parameters weight (2, 3) and bias (2,), but found {shapes}.\n"
            "Only an nn.Parameter assigned to self is registered."
        )
    if layer.weight.std() == 0:
        raise AssertionError("All weights are equal. They must start as random numbers.")
    real = nn.Linear(3, 2)
    layer.load_state_dict(real.state_dict())
    x = torch.arange(12.0).reshape(4, 3)
    close(layer(x), real(x), "MyLinear(3, 2)(x)")


@check(
    "Exercise 3: train_epoch",
    "For each batch: loss, zero_grad, backward, step. Collect loss.item().",
    "Call model.train() once at the start.",
)
def epoch(work):
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    twin = copy.deepcopy(model)
    batches = [(torch.randn(8, 4), torch.randint(0, 3, (8,))) for _ in range(5)]
    model.eval()
    out = work.train_epoch(model, torch.optim.SGD(model.parameters(), lr=0.5), batches)
    if not model.training:
        raise AssertionError("The model is not in training mode.")
    optimizer = torch.optim.SGD(twin.parameters(), lr=0.5)
    losses = []
    for x, labels in batches:
        loss = F.cross_entropy(twin(x), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if not isinstance(out, float):
        raise AssertionError("Return the mean loss as a Python float.")
    close(torch.tensor(out), torch.tensor(sum(losses) / 5), "the mean loss")
    close(model.weight, twin.weight, "the weights after one epoch")


@check(
    "Exercise 4: predict_probabilities",
    "Save model.training in a variable before you call model.eval().",
    "Use try ... finally, and in the finally part call model.train(saved).",
)
def predict(work):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 3))
    x = torch.randn(6, 4)
    model.eval()
    expected = torch.softmax(model(x), dim=1).detach()
    for mode in (True, False):
        model.train(mode)
        out = work.predict_probabilities(model, x)
        close(out, expected, "predict_probabilities(model, x)")
        if out.requires_grad:
            raise AssertionError("The result still records gradients.")
        same(model.training, mode, "model.training after the call")
    model.train()
    try:
        work.predict_probabilities(model, torch.randn(6, 99))
    except RuntimeError:
        same(model.training, True, "model.training after an error in the model")
    else:
        raise AssertionError("An error in the model must not be hidden.")
