import torch

from learn.checker import check, close


def line_data():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(100, generator=generator)
    x = (x - x.mean()) / x.std()
    return x, 3 * x - 2 + 0.1 * torch.randn(100, generator=generator)


@check(
    "Exercise 1: standardise",
    "You need one mean and one standard deviation per column.",
    "(x - x.mean(dim=0)) / x.std(dim=0)",
)
def standard(work):
    x = torch.tensor([[1.0, 100.0], [2.0, 300.0], [3.0, 200.0]])
    expected = torch.tensor([[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]])
    close(work.standardise(x), expected, "standardise(x)")


@check(
    "Exercise 2: descent_step",
    "Update inside `with torch.no_grad():` and change the tensor in place, with -=.",
    "for p in parameters: p -= learning_rate * p.grad; p.grad = None",
)
def step(work):
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    b = torch.tensor(5.0, requires_grad=True)
    ((a**2).sum() + 3 * b).backward()
    work.descent_step([a, b], 0.1)
    close(a, torch.tensor([0.8, 1.6]), "the first parameter after the step")
    close(b, torch.tensor(4.7), "the second parameter after the step")
    if a.grad is not None or b.grad is not None:
        raise AssertionError("The gradients were not reset to None.")
    if not a.requires_grad:
        raise AssertionError("The parameter no longer records gradients.")


@check(
    "Exercise 3: fit_line",
    "Follow the four numbered comments in the lesson: predict, measure, slopes, update.",
    "If the result is close but wrong, check that you reset the gradients in every step.",
)
def fit(work):
    x, y = line_data()
    out = work.fit_line(x, y)
    if not isinstance(out, tuple) or not all(isinstance(v, float) for v in out):
        raise AssertionError("Return two Python floats: (w, b). Use .item().")
    expected = torch.tensor([(x * (y - y.mean())).sum() / (x * x).sum(), y.mean()])
    close(torch.tensor(out), expected, "(w, b)", tol=1e-3)


@check(
    "Exercise 4: fit_with_momentum",
    "Make velocity_w and velocity_b before the loop. They keep their values between steps.",
    "Only the gradient is reset in each step. The velocity is not.",
)
def momentum(work):
    x, y = line_data()
    w = torch.zeros((), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.SGD([w, b], lr=0.01, momentum=0.9)
    expected = []
    for _ in range(20):
        loss = ((w * x + b - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        expected.append(loss.item())
    out = work.fit_with_momentum(x, y)
    if not isinstance(out, list):
        raise AssertionError("Return a list with one loss per step.")
    close(torch.tensor(out), torch.tensor(expected), "the losses", tol=1e-3)
