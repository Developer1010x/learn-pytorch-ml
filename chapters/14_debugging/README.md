<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 14. When a model does not learn

Normal programs crash when they are wrong. Training code often does not: it runs, prints
numbers, and learns nothing. This chapter gives you a fixed order of checks, so that you
do not have to guess.

## What you will learn

- five checks, from cheap to expensive
- what each common bug looks like in the numbers

## The checklist

1. **Look at the data** just before it enters the model: shapes, range, and labels.
2. **Check the first loss.** With C classes it should be near log(C).
3. **Overfit one batch.** A correct model can learn 32 examples by heart.
4. **Look at the gradients** of each layer: missing, zero, or very large?
5. **Change the learning rate** by a factor of 10, up and down.

Do them in this order. Most problems show up in the first three, and those take seconds.

We use the digits and a correct model as the reference.

```python
import math

import torch
import torch.nn.functional as F
from torch import nn

from learn.data import load_digits

images, labels, _, _ = load_digits()
torch.manual_seed(0)


def make_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
```

## Check 1: look at the data

```python
def describe(x, y):
    print(
        f"x {tuple(x.shape)} {x.dtype}  min {x.min():.2f}  max {x.max():.2f}  mean {x.mean():.2f}"
    )
    print(f"y {tuple(y.shape)} {y.dtype}  counts {y.bincount().tolist()}")


describe(images, labels)
```

Output:

```text
x (3823, 8, 8) torch.float32  min 0.00  max 1.00  mean 0.31
y (3823,) torch.int64  counts [376, 389, 380, 389, 387, 376, 377, 387, 380, 382]
```

Ask yourself: is the range small, about -3 to 3? Are all classes there? Is there any `nan`?
Then print a few images next to their labels, as in chapter 8. A very common bug is that
the inputs were shuffled and the labels were not.

## Check 2: the first loss

```python
print(f"expected: {math.log(10):.2f}")
print(f"correct model:      {F.cross_entropy(make_model()(images), labels).item():.2f}")
print(f"inputs not scaled:  {F.cross_entropy(make_model()(images * 255), labels).item():.2f}")
```

Output:

```text
expected: 2.30
correct model:      2.31
inputs not scaled:  69.03
```

A first loss far above log(10) means that the model is very sure of random answers. The
usual reason is inputs that are too large.

## Check 3: overfit one batch

This is the most useful check. Take 32 examples and train only on them. The loss must go
to almost 0. If it does not, there is a bug, and more data or more time will not help.

```python
def overfit_one_batch(train_step, model, steps=300):
    """Return the loss on one fixed batch after training on it."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    x, y = images[:32], labels[:32]
    for _ in range(steps):
        train_step(model, optimizer, x, y)
    model.eval()
    return F.cross_entropy(model(x), y).item()


def correct_step(model, optimizer, x, y):
    loss = F.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


print(f"correct code: {overfit_one_batch(correct_step, make_model()):.4f}")
```

Output:

```text
correct code: 0.0003
```

Now three broken programs. None of them gives an error. Try to find each bug before you
read the explanation.

```python
def broken_a(model, optimizer, x, y):
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    optimizer.zero_grad()
    optimizer.step()


def broken_b(model, optimizer, x, y):
    x = x[torch.randperm(len(x))]  # a new random order in every step
    loss = F.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def zero_model():
    model = make_model()
    for p in model.parameters():
        nn.init.zeros_(p)
    return model


print(f"broken A: {overfit_one_batch(broken_a, make_model()):.4f}")
print(f"broken B: {overfit_one_batch(broken_b, make_model()):.4f}")
print(f"broken C: {overfit_one_batch(correct_step, zero_model()):.4f}")
```

Output:

```text
broken A: 2.3122
broken B: 2.1905
broken C: 2.1958
```

- **A**: `zero_grad()` is between `backward()` and `step()`. It deletes the new gradients
  before they are used, so the loss stays where it started.
- **B**: only `x` is shuffled, so each image gets the label of another image. The model
  can only learn how frequent each label is.
- **C**: all weights start at 0. The hidden values are 0, so the gradients of both weight
  matrices are 0 too. Only the last bias can learn.

## Check 4: gradients per layer

For bug C, the gradients show the problem immediately:

```python
def show_gradients(model):
    model.zero_grad()
    F.cross_entropy(model(images[:32]), labels[:32]).backward()
    for name, p in model.named_parameters():
        size = "none" if p.grad is None else f"{p.grad.norm():.4f}"
        print(f"  {name:10s} {size}")


print("correct model")
show_gradients(make_model())
print("all weights zero")
show_gradients(zero_model())
```

Output:

```text
correct model
  1.weight   0.3468
  1.bias     0.0847
  3.weight   0.3038
  3.bias     0.1742
all weights zero
  1.weight   0.0000
  1.bias     0.0000
  3.weight   0.0000
  3.bias     0.1452
```

| What you see | Likely reason |
|---|---|
| `none` | the layer is not used, or the graph was cut by `.detach()` or `.item()` |
| exactly 0 | zero weights, dead ReLU units, or a frozen input |
| very large or `nan` | learning rate too high, inputs not scaled, or log(0) |

If gradients are sometimes very large, `torch.nn.utils.clip_grad_norm_` limits them. Use it
after `backward()` and before `step()`.

## Check 5: the learning rate

```python
for learning_rate in [1e-5, 1e-3, 1e-1, 10.0]:
    torch.manual_seed(0)
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    for _ in range(200):
        correct_step(model, optimizer, images[:512], labels[:512])
    loss = F.cross_entropy(model(images[:512]), labels[:512]).item()
    print(f"learning rate {learning_rate:<6}  loss {loss:.2f}")
```

Output:

```text
learning rate 1e-05   loss 2.32
learning rate 0.001   loss 2.30
learning rate 0.1     loss 0.40
learning rate 10.0    loss 2.30
```

Too small: the loss almost does not move. Too large: it gets stuck or becomes very large.
Try values that differ by a factor of 10 first. Fine steps come later.

## Common mistake: changing five things at once

When training fails, people often change the model, the learning rate and the data
together. If it then works, you do not know why, and if it does not, you know nothing new.
Change **one** thing, write down the result, then change the next. Set a seed, so that two
runs differ only in what you changed:

```python
print("no seed:  ", [round(overfit_one_batch(correct_step, make_model(), 20), 3) for _ in range(2)])
losses = []
for _ in range(2):
    torch.manual_seed(0)
    losses.append(round(overfit_one_batch(correct_step, make_model(), 20), 3))
print("same seed:", losses)
```

Output:

```text
no seed:   [0.125, 0.202]
same seed: [0.157, 0.157]
```

## Exercises

Run `uv run learn check 14`.

1. `first_loss_ok`: the check of the first loss, as a function.
2. `layers_without_gradient`: find the layers that do not learn.
3. `repair_training`: this function has **three** bugs. Find and fix them.
4. `can_overfit`: the one-batch test, as a function that you can use in your projects.

## Recap

- Data, first loss, one batch, gradients, learning rate. In this order.
- If a model cannot learn 32 examples by heart, look for a bug.
- Change one thing at a time, with a fixed seed.

## Further reading

- [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [torch.autograd.detect_anomaly](https://docs.pytorch.org/docs/stable/autograd.html#anomaly-detection):
  find the operation that made the first `nan`

Next: [chapter 15, saving and serving](../15_save_and_serve/README.md)
