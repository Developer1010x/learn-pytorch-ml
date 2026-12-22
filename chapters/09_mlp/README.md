<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 9. Hidden layers: the MLP

All our models so far were linear: they draw straight lines between classes. Many
problems need curved lines. In this chapter we add **hidden layers** and get a neural
network. The name MLP means multi-layer perceptron.

## What you will learn

- why a linear model cannot solve some simple problems
- why you need an activation function between layers
- train an MLP on handwritten digits

## A problem that a straight line cannot solve

Label a point 1 if both coordinates have the same sign, and 0 if not. The classes form a
checkerboard, and no straight line separates them.

```text
          0 | 1
         ---+---
          1 | 0
```

```python
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learn.data import load_digits
from learn.device import pick_device

torch.manual_seed(0)
points = torch.rand(1000, 2) * 2 - 1
same_sign = (points[:, 0] * points[:, 1] > 0).long()


def fit(model, x, y, steps=300):
    """Train on all rows at once and return the accuracy on them."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (model(x).argmax(dim=1) == y).float().mean().item()


print(f"one linear layer:  {fit(nn.Linear(2, 2), points, same_sign):.2f}")

mlp = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
print(f"with hidden layer: {fit(mlp, points, same_sign):.2f}")
```

Output:

```text
one linear layer:  0.69
with hidden layer: 1.00
```

A straight line can cut off one corner of the square, but it always gets many points wrong.
The model with 16 hidden values solves the problem.

We used `Adam` here. It is an optimizer like SGD, but it chooses a suitable step size for
every parameter from its recent gradients. It is a good first choice for hidden layers.

## What the hidden layer does

`ReLU` is a very simple function: negative values become 0, positive values stay.

```python
print(torch.relu(torch.tensor([-2.0, -0.5, 0.0, 1.0, 3.0])))
```

Output:

```text
tensor([0., 0., 0., 1., 3.])
```

Each hidden value is a linear function with a bend at 0. The next layer adds several of
these bent lines together. With enough bends you can build any shape.

## Common mistake: no activation function

If you forget the `ReLU`, there is no error, and the model has the same number of
parameters. But look at the accuracy:

```python
torch.manual_seed(0)
no_relu = nn.Sequential(nn.Linear(2, 16), nn.Linear(16, 2))
print(f"two linear layers, no ReLU: {fit(no_relu, points, same_sign):.2f}")
```

Output:

```text
two linear layers, no ReLU: 0.69
```

Two linear layers one after the other are the same as **one** linear layer. Multiply the
two weight matrices and you get it. In exercise 1 you prove this in code. The fix is the
`nn.ReLU()` that we had before.

Do not put a `ReLU` after the **last** layer. The logits must be allowed to be negative.

## Handwritten digits

Now a real problem: 8 × 8 images, 10 classes. `nn.Flatten` turns each image into 64
numbers. The test digits were written by 13 people who are not in the training data, so
the test asks a useful question: does the model work for new people?

```python
device = pick_device()
train_images, train_labels, test_images, test_labels = [t.to(device) for t in load_digits()]

# The last 800 training rows are our validation set.
train_set = TensorDataset(train_images[:-800], train_labels[:-800])
val_images, val_labels = train_images[-800:], train_labels[-800:]


def accuracy(model, images, labels):
    model.eval()
    with torch.no_grad():
        return (model(images).argmax(dim=1) == labels).float().mean().item()


def train(model, epochs=15):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in DataLoader(train_set, batch_size=64, shuffle=True):
            loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            train_accuracy = accuracy(model, *train_set.tensors)
            val_accuracy = accuracy(model, val_images, val_labels)
            print(f"epoch {epoch:2d}  train {train_accuracy:.3f}  validation {val_accuracy:.3f}")
    return model


torch.manual_seed(0)
print("linear model")
linear = train(nn.Sequential(nn.Flatten(), nn.Linear(64, 10)).to(device))
print("MLP")
mlp = train(
    nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
)
```

Output:

```text
linear model
epoch  5  train 0.924  validation 0.902
epoch 10  train 0.938  validation 0.926
epoch 15  train 0.946  validation 0.941
MLP
epoch  5  train 0.960  validation 0.954
epoch 10  train 0.977  validation 0.967
epoch 15  train 0.983  validation 0.976
```

The MLP is better. We made our choice with the validation set, so now we may look at the
test set, once:

```python
print(f"linear model, new writers: {accuracy(linear, test_images, test_labels):.3f}")
print(f"MLP, new writers:          {accuracy(mlp, test_images, test_labels):.3f}")
```

Output:

```text
linear model, new writers: 0.923
MLP, new writers:          0.950
```

Both models are worse on new writers than on the validation set. The validation rows come
from the training file, which one group of 30 people wrote, so they are more like the
training rows. This is the "same person in both sets" problem from chapter 6. When you
have data from people, machines or places, keep whole groups together when you split.

## Exercises

Run `uv run learn check 09`.

1. `merge_linear`: replace two linear layers with one.
2. `build_mlp`: build a network from a list of sizes.
3. `dead_share`: how many hidden values are never active?
4. `handmade_abs`: choose weights yourself, so that a small network computes |x|.

## Recap

- Without an activation function, many linear layers equal one linear layer.
- `Linear`, `ReLU`, `Linear` is the smallest useful neural network.
- No activation after the last layer.
- Validation data that is too similar to the training data gives a result that is too good.

## Further reading

- [torch.nn](https://docs.pytorch.org/docs/stable/nn.html): all layers and activations
- [Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)

Next: [chapter 10, convolutions](../10_cnn/README.md)
