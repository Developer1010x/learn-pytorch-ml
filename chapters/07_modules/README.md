<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 7. nn.Module and the standard training loop

Until now we made every weight by hand. That does not scale to models with hundreds of
layers. PyTorch gives you three helpers:

| Helper | It replaces |
|---|---|
| `nn.Module` | making and collecting the weights |
| `torch.optim` | the update inside `torch.no_grad()` |
| `nn.CrossEntropyLoss` or `F.cross_entropy` | writing the loss |

## What you will learn

- write a model as a class
- write the training loop that you will use for every model from now on
- understand `model.train()` and `model.eval()`

## A layer is an object that holds its weights

```python
import torch
import torch.nn.functional as F
from torch import nn

from learn.data import NUMERIC, load_penguins
from learn.device import pick_device

torch.manual_seed(0)
layer = nn.Linear(4, 3)  # 4 inputs, 3 outputs
for name, p in layer.named_parameters():
    print(name, tuple(p.shape), "requires_grad:", p.requires_grad)
```

Output:

```text
weight (3, 4) requires_grad: True
bias (3,) requires_grad: True
```

`nn.Linear` computes `x @ weight.T + bias`. It is the same as our `x @ W + b`, but it
stores the weight as (outputs, inputs).

## A model is a class

Make the layers in `__init__`. Use them in `forward`. Then call the model like a
function: `model(x)`. Do not call `model.forward(x)`, because that skips PyTorch's hooks.

```python
class PenguinModel(nn.Module):
    def __init__(self, inputs, classes):
        super().__init__()
        self.linear = nn.Linear(inputs, classes)

    def forward(self, x):
        return self.linear(x)  # logits, no softmax


model = PenguinModel(4, 3)
print(model)
print("numbers to train:", sum(p.numel() for p in model.parameters()))
```

Output:

```text
PenguinModel(
  (linear): Linear(in_features=4, out_features=3, bias=True)
)
numbers to train: 15
```

When you assign a layer to `self`, `nn.Module` registers it. That is how
`model.parameters()` finds every weight, also inside layers inside layers.

## The data, split honestly

As in chapter 6: split first, then compute the mean and standard deviation from the
training rows only.

```python
penguins = load_penguins()
species = sorted({p["species"] for p in penguins})
x = torch.tensor([[p[name] for name in NUMERIC] for p in penguins])
y = torch.tensor([species.index(p["species"]) for p in penguins])

order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
train_rows, val_rows = order[:233], order[233:]
mean, std = x[train_rows].mean(dim=0), x[train_rows].std(dim=0)
x = (x - mean) / std

device = pick_device()
x, y = x.to(device), y.to(device)
x_train, y_train, x_val, y_val = x[train_rows], y[train_rows], x[val_rows], y[val_rows]
print("training rows:", len(x_train), " validation rows:", len(x_val))
```

Output:

```text
training rows: 233  validation rows: 100
```

## The training loop

This is the loop from chapter 4 with the helpers in place. Learn it by heart.

```python
def evaluate(model, x, y):
    model.eval()  # switch layers such as dropout to prediction mode
    with torch.no_grad():
        logits = model(x)
    accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return F.cross_entropy(logits, y).item(), accuracy


def train(model, steps=100, learning_rate=0.1):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    for step in range(1, steps + 1):
        model.train()  # switch back to training mode
        loss = F.cross_entropy(model(x_train), y_train)  # 1. predict, 2. measure
        optimizer.zero_grad()  # reset the old gradients
        loss.backward()  # 3. compute the slopes
        optimizer.step()  # 4. update
        if step % 25 == 0:
            val_loss, val_accuracy = evaluate(model, x_val, y_val)
            print(
                f"step {step:3d}  train loss {loss.item():.3f}  "
                f"val loss {val_loss:.3f}  val accuracy {val_accuracy:.2f}"
            )


torch.manual_seed(0)
model = PenguinModel(4, 3).to(device)
train(model)
```

Output:

```text
step  25  train loss 0.415  val loss 0.362  val accuracy 0.91
step  50  train loss 0.275  val loss 0.239  val accuracy 0.95
step  75  train loss 0.212  val loss 0.184  val accuracy 0.99
step 100  train loss 0.177  val loss 0.152  val accuracy 1.00
```

`model.to(device)` moves all weights. The data must be on the same device.

The validation set has only 100 penguins, so one penguin changes the accuracy by 0.01. Do
not read too much into small differences.

## Training mode and evaluation mode

Some layers behave differently while training. **Dropout** sets random values to 0
during training, so that the model does not depend on any single one. When you make
predictions, dropout must do nothing.

```python
dropout = nn.Dropout(p=0.5)
ones = torch.ones(8)
torch.manual_seed(0)
print("train:", dropout(ones).tolist())
dropout.eval()
print("eval: ", dropout(ones).tolist())
```

Output:

```text
train: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
eval:  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

Which values become 0 is random. In training mode, the values that stay are divided by 0.5,
so that the average is the same in both modes. If you forget `model.eval()`, your
predictions change from call to call. If you forget `model.train()` after an evaluation,
dropout stays off.

## Common mistake: layers in a Python list

We want a model with two layers and put them in a list. Everything looks correct.

```python
class ListModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 16), nn.Linear(16, 3)]  # wrong

    def forward(self, x):
        return self.layers[1](torch.relu(self.layers[0](x)))


print("numbers to train:", sum(p.numel() for p in ListModel().parameters()))
try:
    torch.optim.SGD(ListModel().parameters(), lr=0.1)
except ValueError as err:
    print("ValueError:", err)
```

Output:

```text
numbers to train: 0
ValueError: optimizer got an empty parameter list
```

`nn.Module` does not look inside a Python list, so the model has no parameters. Here the
optimizer complains. If the model also had one normal layer, there would be **no error**,
and the layers in the list would never learn. Use `nn.ModuleList`:

```python
class ModuleListModel(ListModel):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 16), nn.Linear(16, 3)])


print("numbers to train:", sum(p.numel() for p in ModuleListModel().parameters()))
```

Output:

```text
numbers to train: 131
```

Printing the number of parameters is a quick test for this mistake.

## Exercises

Run `uv run learn check 07`.

1. `count_parameters`: only those that will be trained.
2. `MyLinear`: write `nn.Linear` yourself.
3. `train_epoch`: the training loop from memory.
4. `predict_probabilities`: predict without side effects on the model.

## Recap

- Assign layers to `self` in `__init__` and use them in `forward`.
- The loop is: `zero_grad`, `backward`, `step`, with the loss before it.
- `model.train()` before training, `model.eval()` and `torch.no_grad()` before predicting.
- Use `nn.ModuleList`, not a Python list.

## Further reading

- [nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [Notes on modules](https://docs.pytorch.org/docs/stable/notes/modules.html)

Next: [chapter 8, Dataset and DataLoader](../08_data_loading/README.md)
