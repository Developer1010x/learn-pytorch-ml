<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 5. Classification with logistic regression

In chapter 4 the answer was a number. Now the answer is a category: which species is
this penguin? This is **classification**. The training loop stays the same. Only the
output and the loss change.

## What you will learn

- turn any scores into probabilities with softmax
- measure a wrong probability with cross-entropy
- read a confusion matrix

## The data

We use four measurements per penguin to predict one of three species.

```python
import torch
import torch.nn.functional as F

from learn.data import NUMERIC, load_penguins

penguins = load_penguins()
species = sorted({p["species"] for p in penguins})
x = torch.tensor([[p[name] for name in NUMERIC] for p in penguins])
y = torch.tensor([species.index(p["species"]) for p in penguins])
x = (x - x.mean(dim=0)) / x.std(dim=0)

print("inputs:", tuple(x.shape), " labels:", tuple(y.shape), y.dtype)
for i, name in enumerate(species):
    print(i, name, (y == i).sum().item())
```

Output:

```text
inputs: (333, 4)  labels: (333,) torch.int64
0 Adelie 146
1 Chinstrap 68
2 Gentoo 119
```

Labels are class **numbers** (0, 1, 2) with dtype `int64`. PyTorch expects this.

## From scores to probabilities

The model gives one score per class: `scores = x @ W + b`. A score can be any number,
positive or negative. These raw scores are called **logits**. Softmax turns them into
probabilities: make every score positive with the exponential function, then divide by
the total, so that they add up to 1.

```python
logits = torch.tensor([2.0, 0.0, -1.0])
positive = logits.exp()
print("positive:     ", positive)
print("probabilities:", positive / positive.sum())
print("same thing:   ", torch.softmax(logits, dim=0))
```

Output:

```text
positive:      tensor([7.3891, 1.0000, 0.3679])
probabilities: tensor([0.8438, 0.1142, 0.0420])
same thing:    tensor([0.8438, 0.1142, 0.0420])
```

With two classes, one score is enough. The function is then called the **sigmoid**, and
the model is called logistic regression. Softmax is the version for any number of classes.

## Cross-entropy: the loss for classification

Take the probability that the model gave to the **correct** class. If it is near 1, the
loss should be near 0. If it is near 0, the loss should be large. The function
`-log(p)` does this:

```python
for p in [0.99, 0.5, 0.1, 0.001]:
    print(f"probability of the correct class {p:<5}  loss {-torch.tensor(p).log().item():.2f}")
```

Output:

```text
probability of the correct class 0.99   loss 0.01
probability of the correct class 0.5    loss 0.69
probability of the correct class 0.1    loss 2.30
probability of the correct class 0.001  loss 6.91
```

A model that is confident **and** wrong pays a high price. `F.cross_entropy` takes the
logits and the labels, and does softmax, log and mean in one step.

Now the training loop. Compare it with chapter 4: the four steps are the same.

```python
def train(loss_function, steps=200, learning_rate=0.5):
    W = torch.zeros(4, 3, requires_grad=True)  # 4 inputs, 3 classes
    b = torch.zeros(3, requires_grad=True)
    for step in range(steps + 1):
        loss = loss_function(x @ W + b, y)
        W.grad, b.grad = None, None
        loss.backward()
        with torch.no_grad():
            W -= learning_rate * W.grad
            b -= learning_rate * b.grad
        if step % 50 == 0:
            print(f"step {step:3d}  loss {loss.item():.3f}")
    return W.detach(), b.detach()


W, b = train(F.cross_entropy)
predicted = (x @ W + b).argmax(dim=1)  # the class with the highest score
print(f"accuracy: {(predicted == y).float().mean():.3f}")
```

Output:

```text
step   0  loss 1.099
step  50  loss 0.092
step 100  loss 0.063
step 150  loss 0.051
step 200  loss 0.044
accuracy: 0.991
```

Look at the first loss. With all weights at 0 the model gives each of the 3 classes the
probability 1/3, and -log(1/3) = 1.099. Remember this check: at the start, the loss
should be close to log(number of classes). We use it again in chapter 14.

Is this accuracy good? The baseline is to always answer with the most common species:

```python
print(f"baseline accuracy: {(y == y.mode().values).float().mean():.3f}")
```

Output:

```text
baseline accuracy: 0.438
```

These numbers come from the same penguins that we trained on, so they are too
optimistic. Chapter 6 fixes this.

## Confusion matrix

Accuracy is one number and it hides details. A **confusion matrix** counts every pair of
correct class (row) and predicted class (column). The mistakes are outside the diagonal.

```python
confusion = torch.zeros(3, 3, dtype=torch.int64)
for correct, guess in zip(y, predicted, strict=True):
    confusion[correct, guess] += 1

print(" " * 10 + "".join(f"{name:>10}" for name in species))
for name, counts in zip(species, confusion.tolist(), strict=True):
    print(f"{name:<10}" + "".join(f"{count:>10}" for count in counts))
```

Output:

```text
              Adelie Chinstrap    Gentoo
Adelie           145         1         0
Chinstrap          2        66         0
Gentoo             0         0       119
```

## Common mistake: softmax twice

"The model should output probabilities, so I add a softmax." It sounds right, but
`F.cross_entropy` already contains one. Then softmax is applied twice.

```python
W_bad, b_bad = train(lambda logits, y: F.cross_entropy(torch.softmax(logits, dim=1), y))
```

Output:

```text
step   0  loss 1.099
step  50  loss 0.631
step 100  loss 0.604
step 150  loss 0.593
step 200  loss 0.587
```

There is no error, and the loss goes down, so this bug can stay hidden for months. But
the loss gets stuck at a high value. The reason: after the first softmax all values are
between 0 and 1. Even a perfect answer `[1, 0, 0]` becomes, after the second softmax:

```python
perfect = torch.tensor([1.0, 0.0, 0.0])
print("best possible probabilities:", torch.softmax(perfect, dim=0))
print(f"best possible loss: {-torch.softmax(perfect, dim=0)[0].log().item():.3f}")
```

Output:

```text
best possible probabilities: tensor([0.5761, 0.2119, 0.2119])
best possible loss: 0.551
```

The fix is to give the raw logits to `F.cross_entropy`, as we did first. Use softmax only
when you want to show probabilities to a person.

## Common mistake: log of zero

If you write softmax and log yourself, large scores break them. `exp(1000)` is too large
for `float32`.

```python
big = torch.tensor([[1000.0, 0.0, 0.0]])
by_hand = -(big.exp() / big.exp().sum(dim=1, keepdim=True)).log()[0, 0]
print("by hand:        ", by_hand.item())
print("F.cross_entropy:", F.cross_entropy(big, torch.tensor([0])).item())
```

Output:

```text
by hand:         nan
F.cross_entropy: 0.0
```

`F.cross_entropy` avoids this by combining the two functions. In exercise 1 you learn the
trick: subtract the largest score first. This does not change the probabilities, because
only the differences between scores matter.

## Exercises

Run `uv run learn check 05`.

1. `stable_softmax`: a softmax that survives very large scores.
2. `accuracy`: the share of correct predictions.
3. `cross_entropy`: the loss, from its definition.
4. `recall_per_class`: for each class, how many of its members did we find?

## Recap

- The model outputs logits. Softmax turns them into probabilities.
- Cross-entropy is -log(probability of the correct class).
- Give raw logits to `F.cross_entropy`. Do not add a softmax.
- The first loss should be near log(number of classes).

## Further reading

- [F.cross_entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)

Next: [chapter 6, overfitting](../06_overfitting/README.md)
