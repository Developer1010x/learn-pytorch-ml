import torch

from learn.checker import check, close, same


@check(
    "Exercise 1: slope_at",
    "Make a tensor from `value` with requires_grad=True, call f, then backward().",
    "The answer is in x.grad. Use .item() to turn it into a Python float.",
)
def slope(work):
    out = work.slope_at(lambda x: 3 * x**2 + 2 * x, 4.0)
    same(out, 26.0, "slope_at(3x² + 2x, 4.0)")
    same(work.slope_at(lambda x: x * 5, -1.0), 5.0, "slope_at(5x, -1.0)")


@check(
    "Exercise 2: numeric_gradient",
    "Loop over the positions. For each one, change a clone of x, not x itself.",
    "up = x.clone(); up[i] += step. The same for down. Then use the formula.",
)
def numeric(work):
    x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    before = x.clone()
    out = work.numeric_gradient(lambda v: (v**2).sum() + v[0] * v[1], x)
    if not torch.equal(x, before):
        raise AssertionError("Your function changed x.")
    expected = torch.tensor([0.0, -3.0, 1.0], dtype=torch.float64)
    close(out, expected, "numeric_gradient(...)")


@check(
    "Exercise 3: manual_gradients",
    "For one point, dloss/dw = 2 * (prediction - t) * x. What changes for the mean of n points?",
    "With error = w * x + b - t, they are (2 * error * x).mean() and (2 * error).mean().",
)
def manual(work):
    w = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(-1.0, requires_grad=True)
    x, t = torch.tensor([1.0, 2.0, 4.0]), torch.tensor([0.0, 5.0, 3.0])
    out = work.manual_gradients(w.detach(), b.detach(), x, t)
    ((w * x + b - t) ** 2).mean().backward()
    if not isinstance(out, tuple) or len(out) != 2:
        raise AssertionError("Return two values: (dloss/dw, dloss/db).")
    close(out[0], w.grad, "dloss/dw")
    close(out[1], b.grad, "dloss/db")


@check(
    "Exercise 4: clip_backward",
    "forward returns x (a view is fine: x.view_as(x)). backward receives the gradient from above.",
    "backward should return grad_output.clamp(-1, 1).",
)
def clip(work):
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = work.clip_backward(x)
    close(out, torch.tensor([1.0, 2.0, 3.0]), "the forward result")
    (out * torch.tensor([10.0, 0.5, -7.0])).sum().backward()
    close(x.grad, torch.tensor([1.0, 0.5, -1.0]), "the gradient after clip_backward")
