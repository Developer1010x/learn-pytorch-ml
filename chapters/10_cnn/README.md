<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 10. Convolutions: models for images

The MLP in chapter 9 first turned each image into a list of 64 numbers. It does not know
which pixels are neighbours. If a digit moves by one pixel, all inputs change. A
**convolution** uses the fact that an image is a grid.

## What you will learn

- compute a convolution by hand
- calculate the output size of a layer
- build a small convolutional network (CNN) and compare it with an MLP

## A small window that slides

A convolution takes a small grid of weights, the **kernel**, and slides it over the
image. At each position it multiplies the overlapping numbers and adds them up.

![A 3 by 3 kernel moves over a 5 by 5 image and gives a 3 by 3 output](conv.svg)

This kernel answers "is it darker on the left than on the right?". It finds vertical
edges.

```python
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learn.data import load_digits
from learn.device import pick_device

image = torch.zeros(5, 5)
image[:, 2:] = 1.0  # left part 0, right part 1
kernel = torch.tensor([[-1.0, 0.0, 1.0]] * 3)

output = torch.zeros(3, 3)
for row in range(3):
    for col in range(3):
        window = image[row : row + 3, col : col + 3]
        output[row, col] = (window * kernel).sum()

print(image)
print(output)
```

Output:

```text
tensor([[0., 0., 1., 1., 1.],
        [0., 0., 1., 1., 1.],
        [0., 0., 1., 1., 1.],
        [0., 0., 1., 1., 1.],
        [0., 0., 1., 1., 1.]])
tensor([[3., 3., 0.],
        [3., 3., 0.],
        [3., 3., 0.]])
```

The output is large where the window touches the edge, and 0 where the image does not
change. Compare with PyTorch. `F.conv2d` wants 4 dimensions: (batch, channels, rows,
columns).

```python
print(torch.equal(output, F.conv2d(image[None, None], kernel[None, None])[0, 0]))
```

Output:

```text
True
```

In a CNN we do not choose the kernels. They are weights, and training finds them. Two
things make convolutions good for images:

- **Shared weights.** The same 9 numbers are used at every position. A pattern that is
  learned in one corner is found everywhere.
- **Few parameters.** The size of the image does not matter.

```python
print("Linear, 8x8 to 8x8:", sum(p.numel() for p in nn.Linear(64, 64).parameters()))
print("Conv, 8x8 to 8x8:  ", sum(p.numel() for p in nn.Conv2d(1, 1, 3, padding=1).parameters()))
```

Output:

```text
Linear, 8x8 to 8x8: 4160
Conv, 8x8 to 8x8:   10
```

## Output size

You need this formula all the time:

```text
output = (input + 2 * padding - kernel) // stride + 1
```

- **padding** adds zeros around the image. With a 3 × 3 kernel, `padding=1` keeps the size.
- **stride** is how far the window moves each time. A stride of 2 halves the size.
- **max pooling** keeps only the largest value of each 2 × 2 block. It also halves the size.

```python
x = torch.zeros(1, 1, 8, 8)
print("padding=0:", tuple(nn.Conv2d(1, 16, 3)(x).shape))
print("padding=1:", tuple(nn.Conv2d(1, 16, 3, padding=1)(x).shape))
print("stride=2: ", tuple(nn.Conv2d(1, 16, 3, padding=1, stride=2)(x).shape))
print("max pool: ", tuple(nn.MaxPool2d(2)(x).shape))
```

Output:

```text
padding=0: (1, 16, 6, 6)
padding=1: (1, 16, 8, 8)
stride=2:  (1, 16, 4, 4)
max pool:  (1, 1, 4, 4)
```

## Common mistake: the wrong size after the convolutions

After the convolutions we flatten and use a `Linear` layer. Many people guess its size.

```python
images, labels, test_images, test_labels = load_digits()
images, test_images = images[:, None], test_images[:, None]  # add the channel dimension

guessed = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(16, 10)
)
try:
    guessed(images[:2])
except RuntimeError as err:
    print("RuntimeError:", err)
```

Output:

```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (2x256 and 16x10)
```

Read the message: `2x256` is what arrived, 2 images with 256 numbers each. `16x10` is the
layer, which expects 16. The right number is channels × rows × columns = 16 × 4 × 4 = 256.
If you are not sure, send one batch through the layers and print each shape:

```python
x = images[:2]
for layer in guessed[:-1]:
    x = layer(x)
    print(f"{type(layer).__name__:10s} {tuple(x.shape)}")
```

Output:

```text
Conv2d     (2, 16, 8, 8)
ReLU       (2, 16, 8, 8)
MaxPool2d  (2, 16, 4, 4)
Flatten    (2, 256)
```

## A CNN for digits

A common pattern: more channels and a smaller grid with each step. This model has fewer
parameters than the MLP from chapter 9.

```python
device = pick_device()
train_set = TensorDataset(images[:-800].to(device), labels[:-800].to(device))
val_images, val_labels = images[-800:].to(device), labels[-800:].to(device)
test_images, test_labels = test_images.to(device), test_labels.to(device)


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 8x8 to 4x4
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 4x4 to 2x2
        nn.Flatten(),
        nn.Linear(32 * 2 * 2, 10),
    )


def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


def accuracy(model, images, labels):
    model.eval()
    with torch.no_grad():
        return (model(images).argmax(dim=1) == labels).float().mean().item()


def train(model, epochs=15):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for _ in range(epochs):
        model.train()
        for batch, labels in DataLoader(train_set, batch_size=64, shuffle=True):
            loss = F.cross_entropy(model(batch), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


results = {}
for name, make in [("MLP", make_mlp), ("CNN", make_cnn)]:
    torch.manual_seed(0)
    model = train(make().to(device))
    results[name] = model
    print(
        f"{name}  parameters {sum(p.numel() for p in model.parameters()):5d}  "
        f"validation {accuracy(model, val_images, val_labels):.3f}  "
        f"new writers {accuracy(model, test_images, test_labels):.3f}"
    )
```

Output:

```text
MLP  parameters  9610  validation 0.980  new writers 0.947
CNN  parameters  6090  validation 0.979  new writers 0.965
```

## What happens when the digit moves?

We move every test image one pixel to the right. The models have not seen moved digits.

```python
moved = F.pad(test_images, (1, 0))[:, :, :, :8]  # one empty column on the left, cut the right
for name, model in results.items():
    print(f"{name}  moved digits: {accuracy(model, moved, test_labels):.3f}")
```

Output:

```text
MLP  moved digits: 0.515
CNN  moved digits: 0.674
```

The CNN loses less, but it also loses a lot. The last `Linear` layer still depends on
the position. "CNNs do not care about position" is only partly true. If moved images are
normal in your problem, add moved copies to the training data. This is called
**data augmentation**, and it is exercise 4.

## Exercises

Run `uv run learn check 10`.

1. `output_size`: the size formula in code.
2. `convolve`: a convolution written with loops.
3. `receptive_field`: how much of the image can one output value see?
4. `random_shift`: data augmentation for a batch.

## Recap

- A convolution slides the same small set of weights over the whole image.
- Output size = (input + 2 × padding - kernel) // stride + 1.
- Images have shape (batch, channels, rows, columns).
- Print the shapes layer by layer when sizes do not match.

## Further reading

- [nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285)
  by Vincent Dumoulin and Francesco Visin

Next: [chapter 11, embeddings](../11_embeddings/README.md)
