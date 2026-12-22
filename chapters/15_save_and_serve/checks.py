import pickle
import tempfile
from pathlib import Path

import torch
from torch import nn

from learn.checker import check, close, same


def trained(steps):
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.ones(4, 3)).pow(2).mean().backward()
        optimizer.step()
    return model, optimizer


class NotAllowed:
    def __reduce__(self):
        return str, ("this ran while loading",)


@check(
    "Exercise 1a: save_checkpoint",
    "torch.save(a_dict, path). Use model.state_dict(), not the model itself.",
)
def save(work):
    model, optimizer = trained(3)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "c.pt"
        work.save_checkpoint(path, model, optimizer, 3)
        saved = torch.load(path, weights_only=True)
    same(sorted(saved), ["epoch", "model", "optimizer"], "the keys in the file")
    same(saved["epoch"], 3, "the epoch")
    close(saved["model"]["weight"], model.weight, "the saved weight")


@check(
    "Exercise 1b: load_checkpoint",
    "torch.load(path, weights_only=True), then load_state_dict on both objects.",
    "The optimizer state matters too: with momentum it remembers its direction.",
)
def load(work):
    model, optimizer = trained(3)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "c.pt"
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 3}
        torch.save(state, path)
        new_model, new_optimizer = trained(0)
        same(work.load_checkpoint(path, new_model, new_optimizer), 3, "load_checkpoint(...)")
        close(new_model.weight, model.weight, "the loaded weight")
        if len(new_optimizer.state) != 2:
            raise AssertionError("The optimizer state was not loaded.")
        torch.save(state | {"epoch": NotAllowed()}, path)
        try:
            work.load_checkpoint(path, new_model, new_optimizer)
        except pickle.UnpicklingError:
            return
    raise AssertionError("A file with hidden code was loaded. Use weights_only=True.")


@check(
    "Exercise 2: input_is_usual",
    "The distance in standard deviations is ((x - mean) / std).abs().",
    "Any comparison with nan is False, so `(distance <= limit).all()` handles nan for free.",
)
def usual(work):
    mean, std = torch.tensor([10.0, 100.0]), torch.tensor([1.0, 20.0])
    for x, expected in [([11.0, 90.0], True), ([10.0, 170.0], False), ([6.0, 100.0], False)]:
        same(work.input_is_usual(torch.tensor(x), mean, std, 3.0), expected, f"for x = {x}")
    x = torch.tensor([float("nan"), 100.0])
    same(work.input_is_usual(x, mean, std, 3.0), False, "for x with nan")


@check(
    "Exercise 3: answer_request",
    "Check step by step, and return 400 at the first problem. Call predict at the very end.",
    "isinstance(True, int) is True in Python, so test for bool first. math.isfinite finds nan.",
    "json.loads raises ValueError for bad JSON. A very large integer cannot become a float.",
)
def request(work):
    names = ["a", "b"]

    def answer(body):
        out = work.answer_request(body, names, lambda values: f"sum {sum(values)}")
        if not isinstance(out, tuple) or len(out) != 2:
            raise AssertionError("Return two values: (status, answer).")
        return out

    same(answer(b'{"b": 2, "a": 1.5, "c": "x"}'), (200, {"answer": "sum 3.5"}), "a good request")
    order = work.answer_request(b'{"b": 2, "a": 1}', names, str)
    same(order, (200, {"answer": "[1.0, 2.0]"}), "the values that predict received")
    bad = [b"", b"{", b"\xff\xfe", b"[1, 2]", b"null", b'{"a": 1}', b'{"a": "3", "b": 1}']
    bad += [b'{"a": true, "b": 1}', b'{"a": null, "b": 1}', b'{"a": NaN, "b": 1}']
    bad += [b'{"a": 1e999, "b": 1}', b'{"a": 1' + b"0" * 400 + b', "b": 1}']
    for body in bad:
        shown = body if len(body) < 40 else body[:12] + b"... (a very large integer)"
        try:
            status, message = answer(body)
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError) as err:
            raise AssertionError(f"{shown!r} raised {type(err).__name__}: {err}") from err
        same(status, 400, f"the status for {shown!r}")
        if not isinstance(message, dict) or "error" not in message:
            raise AssertionError(f"The answer for {shown!r} has no 'error' message.")

    def broken(values):
        raise ValueError("bug in the model code")

    try:
        out = work.answer_request(b'{"a": 1, "b": 2}', names, broken)
    except ValueError:
        return
    raise AssertionError(f"An error inside predict was hidden. You returned {out}.")
