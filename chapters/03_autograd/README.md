<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 3. Autograd: PyTorch computes the slopes

To train a model we ask one question for every number in it: "if I increase this
number a little, does the error go up or down, and how fast?" The answer is called
the **gradient**. PyTorch computes all gradients for you. This is called autograd.

## What you will learn

- what a gradient is, checked by hand
- how PyTorch records your calculation and walks back through it
- why gradients add up, and why you must reset them
- when to switch recording off

## A gradient is a slope

Take $f(x) = x^2$ at $x = 3$. Move $x$ a very small step and see how much $f$ moves.

```python
import torch


def f(x):
    return x**2


step = 0.001
print("slope by hand:", round((f(3 + step) - f(3 - step)) / (2 * step), 4))
```

Output:

```text
slope by hand: 6.0
```

From school calculus, the slope of $x^2$ is $2x$, which is 6 at $x = 3$. Now PyTorch.
`requires_grad=True` means "record what happens to this tensor".

```python
x = torch.tensor(3.0, requires_grad=True)
y = f(x)
y.backward()  # walk back from y and compute the slopes
print("slope by autograd:", x.grad)
```

Output:

```text
slope by autograd: tensor(6.)
```

## The recorded graph

While your code runs, PyTorch records each operation in a graph. `backward()` starts
at the result and moves back. At each step it multiplies by the slope of that
operation. This is the **chain rule**.

![The graph for loss = (w * x + b - t) squared, with the backward slopes](graph.svg)

```python
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, t = torch.tensor(3.0), torch.tensor(5.0)  # data: no gradient needed

prediction = w * x + b  # 7
error = prediction - t  # 2
loss = error**2  # 4
print("loss was made by:", loss.grad_fn.name())

loss.backward()
print("dloss/dw =", w.grad.item())
print("dloss/db =", b.grad.item())
```

Output:

```text
loss was made by: PowBackward0
dloss/dw = 12.0
dloss/db = 4.0
```

Check it by hand, from right to left:

- loss = error², so the slope with respect to error is 2 × error = 4
- error grows 1 for 1 with the prediction, so still 4
- the prediction grows by x = 3 for each 1 of `w`, so the slope for `w` is 4 × 3 = 12
- the prediction grows by 1 for each 1 of `b`, so the slope for `b` is 4

Both slopes are positive, so to make the loss smaller we should make `w` and `b`
smaller. That is the whole idea of training. We do it in the next chapter.

## Common mistake: gradients add up

`backward()` **adds** to `.grad`. It does not replace it. Here we compute the same
gradient three times. The right answer is 6 each time.

```python
x = torch.tensor(3.0, requires_grad=True)
for i in range(3):
    f(x).backward()
    print("round", i, "grad =", x.grad.item())
```

Output:

```text
round 0 grad = 6.0
round 1 grad = 12.0
round 2 grad = 18.0
```

Only the first is right. In a training loop this makes the steps larger and larger, and
in the wrong direction. Reset the gradient before each `backward()`:

```python
x = torch.tensor(3.0, requires_grad=True)
for i in range(3):
    x.grad = None
    f(x).backward()
    print("round", i, "grad =", x.grad.item())
```

Output:

```text
round 0 grad = 6.0
round 1 grad = 6.0
round 2 grad = 6.0
```

Later, `optimizer.zero_grad()` does this for every parameter. Adding is on purpose: if
one number is used in two places in a model, its total gradient is the sum of both.

## Switching the recording off

Recording costs memory. When you only want predictions, use `torch.no_grad()`. You also
need it when you update a parameter, because the update is not part of the model.

```python
w = torch.tensor(2.0, requires_grad=True)
with torch.no_grad():
    prediction = w * 3
print("recorded:", prediction.requires_grad)

try:
    w -= 0.1  # an update outside no_grad
except RuntimeError as err:
    print("RuntimeError:", err)

with torch.no_grad():
    w -= 0.1
print("updated:", round(w.item(), 2))
```

Output:

```text
recorded: False
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
updated: 1.9
```

`tensor.detach()` is similar, but for one tensor: it returns the same values with no
link to the graph. Use it, or `.item()`, when you store a loss to print it later. If you
store the loss tensor itself, you also keep its whole graph in memory.

## Exercises

Run `uv run learn check 03`.

1. `slope_at`: the gradient of a given function at a point.
2. `numeric_gradient`: the same answer without autograd, to check autograd.
3. `manual_gradients`: use the chain rule by hand for a small model.
4. `clip_backward`: write your own operation with its own backward rule.

## Recap

- The gradient tells you how fast the result changes when an input changes.
- PyTorch records operations and applies the chain rule from the end to the start.
- Gradients add up. Reset them before each `backward()`.
- Use `torch.no_grad()` for predictions and for updates.

## Further reading

- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [tensorgrad](https://github.com/Developer1010x/tensorgrad): build an autograd engine
  yourself, if you want to see every part of it

Next: [chapter 4, gradient descent by hand](../04_gradient_descent/README.md)
