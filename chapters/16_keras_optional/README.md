<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 16. Optional: the same model in TensorFlow/Keras

PyTorch and TensorFlow solve the same problem. If you know one, you can read the other. In
this chapter we build the MLP from chapter 9 in both, start them from the **same weights**,
and compare.

This chapter needs a large extra download, so it is not part of the normal install:

```bash
uv sync --group keras
uv run --group keras learn run 16
```

## What you will learn

- find the Keras name for each PyTorch idea
- copy weights from one library to the other
- see that the difference is in the style, not in the mathematics

## The dictionary

| PyTorch | Keras |
|---|---|
| `nn.Linear(64, 128)` then `nn.ReLU()` | `layers.Dense(128, activation="relu")` |
| `F.cross_entropy(logits, y)` | `SparseCategoricalCrossentropy(from_logits=True)` |
| your own training loop | `model.compile(...)` then `model.fit(...)` |
| `model.eval()` and a loop | `model.evaluate(...)` |
| `model.eval(); model(x)` | `model.predict(x)` or `model(x, training=False)` |
| images as (batch, channels, rows, columns) | images as (batch, rows, columns, channels) |

```python
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # fewer log messages

import keras
import torch
import torch.nn.functional as F
from keras import layers
from torch import nn

from learn.data import load_digits

print("Keras backend:", keras.backend.backend())
train_images, train_labels, test_images, test_labels = load_digits()
```

Output:

```text
Keras backend: tensorflow
```

## The model, twice

```python
torch.manual_seed(0)
torch_model = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))

keras.utils.set_random_seed(0)
keras_model = keras.Sequential(
    [
        keras.Input(shape=(8, 8)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10),  # logits, no softmax
    ]
)
print("PyTorch parameters:", sum(p.numel() for p in torch_model.parameters()))
print("Keras parameters:  ", keras_model.count_params())
```

Output:

```text
PyTorch parameters: 9610
Keras parameters:   9610
```

## The same weights give the same answer

PyTorch stores a weight as (outputs, inputs) and Keras as (inputs, outputs). So we must
transpose when we copy.

```python
for dense, linear in [
    (keras_model.layers[1], torch_model[1]),
    (keras_model.layers[2], torch_model[3]),
]:
    dense.set_weights([linear.weight.detach().numpy().T, linear.bias.detach().numpy()])

with torch.no_grad():
    torch_logits = torch_model(test_images)
keras_logits = torch.from_numpy(keras_model.predict(test_images.numpy(), verbose=0))
largest = (torch_logits - keras_logits).abs().max().item()
print("same output:", largest < 1e-4)
```

Output:

```text
same output: True
```

## Training

In PyTorch you write the loop. In Keras `fit` contains the loop. Both use Adam with the
same settings. The shuffling is different, so the results are close but not equal.

```python
optimizer = torch.optim.Adam(torch_model.parameters(), lr=0.002, eps=1e-7)  # Keras uses 1e-7
for _ in range(10):
    for rows in torch.randperm(len(train_labels)).split(64):
        loss = F.cross_entropy(torch_model(train_images[rows]), train_labels[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
with torch.no_grad():
    accuracy = (torch_model(test_images).argmax(dim=1) == test_labels).float().mean().item()
print(f"PyTorch, new writers: {accuracy:.2f}")

keras_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.002),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
keras_model.fit(train_images.numpy(), train_labels.numpy(), batch_size=64, epochs=10, verbose=0)
_, accuracy = keras_model.evaluate(test_images.numpy(), test_labels.numpy(), verbose=0)
print(f"Keras, new writers:   {accuracy:.2f}")
```

Output:

```text
PyTorch, new writers: 0.95
Keras, new writers:   0.95
```

## Common mistake: forgetting from_logits

In PyTorch, `F.cross_entropy` always expects logits. In Keras the default is the opposite:
`SparseCategoricalCrossentropy()` expects **probabilities**. If you give it logits, there is
no error, and the loss is wrong:

```python
labels = test_labels[:100].numpy()
logits = keras_model.predict(test_images[:100].numpy(), verbose=0)
wrong = keras.losses.SparseCategoricalCrossentropy()(labels, logits)
right = keras.losses.SparseCategoricalCrossentropy(from_logits=True)(labels, logits)
print("wrong loss is higher:", float(wrong) > float(right))
print(f"right: {float(right):.2f}")
print(
    "same as PyTorch:",
    abs(F.cross_entropy(torch.tensor(logits), test_labels[:100]).item() - float(right)) < 1e-4,
)
```

Output:

```text
wrong loss is higher: True
right: 0.25
same as PyTorch: True
```

The fix is `from_logits=True`, or a softmax as the last layer. Never both.

## Which one should you use?

Use what your team or your project uses. This course teaches PyTorch because you see each
step of the training. Keras is shorter when the standard loop is enough.

## Exercises

Run `uv run --group keras learn check 16`.

1. `keras_mlp`: build a model from a list of sizes.
2. `copy_weights`: move the weights from PyTorch to Keras.
3. `to_keras_images`: change the image layout.

## Recap

- The ideas are the same: layers, loss, optimizer, epochs.
- `Dense` weights are the transpose of `Linear` weights.
- Tell the Keras loss if your model returns logits.

## Further reading

- [The Sequential model](https://keras.io/guides/sequential_model/) in the Keras guides

Next: the [capstone project](../../capstone/README.md)
