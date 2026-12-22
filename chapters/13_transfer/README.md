<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 13. Transfer learning: start from a trained model

You have a new task and only 15 labelled images. That is very little for a CNN that starts
from random weights. But maybe somebody has already trained a model on similar images. Its
first layers can already find edges and curves. **Transfer learning** means that you keep
those layers and train only what is new.

## What you will learn

- replace the last layer of a trained model
- freeze layers, and fine-tune with a small learning rate
- avoid two mistakes that give no error message

## The plan

Usually you download a pretrained model. Here we make our own, so that nothing is hidden.

1. **Pretrain** a CNN on the digits 0 to 6, with many examples. It learns to name them.
2. **New task A**: is the digit even or odd? The images look familiar, but the question is
   new.
3. **New task B**: tell 7, 8 and 9 apart. The question is new and the model has never seen
   these digits.

For each new task we have only 15 labelled images.

```python
import copy

import torch
import torch.nn.functional as F
from torch import nn

from learn.data import load_digits
from learn.device import pick_device

device = pick_device()
train_images, train_labels, test_images, test_labels = load_digits()
train_images, test_images = train_images[:, None].to(device), test_images[:, None].to(device)
train_labels, test_labels = train_labels.to(device), test_labels.to(device)

old, old_test = train_labels <= 6, test_labels <= 6
new, new_test = train_labels >= 7, test_labels >= 7

# Each task: training images and labels, test images and labels, number of classes.
TASK_A = (
    (train_images[old], train_labels[old] % 2),
    (test_images[old_test], test_labels[old_test] % 2),
    2,
)
TASK_B = (
    (train_images[new], train_labels[new] - 7),
    (test_images[new_test], test_labels[new_test] - 7),
    3,
)
print("pretraining images:", old.sum().item())
print("test images: task A", len(TASK_A[1][1]), " task B", len(TASK_B[1][1]))
```

Output:

```text
pretraining images: 2674
test images: task A 1264  task B 533
```

```python
class DigitCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.backbone = nn.Sequential(  # turns an image into 64 useful numbers (features)
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),  # one number per channel
            nn.Flatten(),
        )
        self.head = nn.Linear(64, classes)  # turns the features into scores

    def forward(self, x):
        return self.head(self.backbone(x))


def fit(model, optimizer, images, labels, epochs, frozen_backbone=False):
    model.train()
    if frozen_backbone:
        model.backbone.eval()  # explained in the second "common mistake"
    for _ in range(epochs):
        for rows in torch.randperm(len(labels)).split(64):
            loss = F.cross_entropy(model(images[rows]), labels[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def accuracy(model, images, labels):
    model.eval()
    with torch.no_grad():
        return (model(images).argmax(dim=1) == labels).float().mean().item()


torch.manual_seed(0)
pretrained = DigitCNN(classes=7).to(device)
optimizer = torch.optim.Adam(pretrained.parameters(), lr=0.002)
fit(pretrained, optimizer, train_images[old], train_labels[old], epochs=10)
score = accuracy(pretrained, test_images[old_test], test_labels[old_test])
print(f"pretrained model, naming 0 to 6: {score:.3f}")
```

Output:

```text
pretrained model, naming 0 to 6: 0.993
```

`BatchNorm2d` is new. It scales the values inside the network for each batch, which makes
training faster. It behaves differently in training and evaluation mode, and we come back
to that below.

## Three ways to learn a new task

- **From scratch**: random weights, train everything.
- **Frozen**: keep the pretrained backbone fixed, train only a new head.
- **Fine-tuned**: start from the pretrained backbone, train everything, but with a small
  learning rate for the backbone.

With 15 images the result depends a lot on which images you get. So we repeat each
experiment 5 times with different images and report the mean and the lowest result.

```python
def from_scratch(classes):
    model = DigitCNN(classes).to(device)
    return model, torch.optim.Adam(model.parameters(), lr=0.002)


def frozen(classes):
    model = copy.deepcopy(pretrained)
    model.head = nn.Linear(64, classes).to(device)  # new head
    for p in model.backbone.parameters():
        p.requires_grad = False
    return model, torch.optim.Adam(model.head.parameters(), lr=0.01)


def fine_tuned(classes):
    model = copy.deepcopy(pretrained)
    model.head = nn.Linear(64, classes).to(device)
    groups = [
        {"params": model.backbone.parameters(), "lr": 0.0002},  # small: keep what it knows
        {"params": model.head.parameters(), "lr": 0.01},  # larger: it starts from random
    ]
    return model, torch.optim.Adam(groups)


def pick_images(task, count, seed):
    images, labels = task[0]
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randperm(len(labels), generator=generator)[:count].to(device)
    return images[rows], labels[rows]


for name, task in [
    ("A: even or odd, familiar images", TASK_A),
    ("B: 7, 8 or 9, new images", TASK_B),
]:
    print(name)
    _, test, classes = task
    for make in [from_scratch, frozen, fine_tuned]:
        results = []
        for seed in range(5):
            images, labels = pick_images(task, 15, seed)
            torch.manual_seed(seed)
            model, optimizer = make(classes)
            keep = make is not from_scratch
            fit(model, optimizer, images, labels, epochs=60, frozen_backbone=keep)
            results.append(accuracy(model, *test))
        mean = sum(results) / len(results)
        print(f"  {make.__name__:12s}  mean {mean:.3f}  lowest {min(results):.3f}")
```

Output:

```text
A: even or odd, familiar images
  from_scratch  mean 0.877  lowest 0.805
  frozen        mean 0.982  lowest 0.973
  fine_tuned    mean 0.978  lowest 0.966
B: 7, 8 or 9, new images
  from_scratch  mean 0.874  lowest 0.811
  frozen        mean 0.865  lowest 0.790
  fine_tuned    mean 0.865  lowest 0.792
```

Two different results:

- **Task A**: the pretrained models are much better, and also more reliable (look at the
  lowest result). The backbone already separates the digits 0 to 6, so the new head only
  has to learn which groups are even.
- **Task B**: pretraining did **not** help. The backbone learned what separates 0 to 6, and
  that is not what separates 7, 8 and 9. These small images are also easy to learn, so the
  model from scratch is strong.

Transfer learning is often described as if it always helps. It helps when the pretrained
features fit your question. Always train a simple model from scratch as a comparison.

| Your data | Start with |
|---|---|
| few images, similar to the pretraining images | a frozen backbone |
| more images, or images that are less similar | fine-tuning with a small learning rate |
| very many images, or very different images | training from scratch as well |

## Common mistake: the optimizer still holds the old head

Here the optimizer is created **before** the head is replaced:

```python
images, labels = pick_images(TASK_A, 15, seed=0)

torch.manual_seed(0)
model = copy.deepcopy(pretrained)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # sees the old head
model.head = nn.Linear(64, 2).to(device)  # the optimizer does not know this new head

before = model.head.weight.clone()
fit(model, optimizer, images, labels, epochs=5)
print("new head changed:", not torch.equal(before, model.head.weight))
```

Output:

```text
new head changed: False
```

The new head never learns, and there is no error. Change the model first, then create the
optimizer:

```python
model = copy.deepcopy(pretrained)
model.head = nn.Linear(64, 2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

before = model.head.weight.clone()
fit(model, optimizer, images, labels, epochs=5)
print("new head changed:", not torch.equal(before, model.head.weight))
```

Output:

```text
new head changed: True
```

## Common mistake: a frozen BatchNorm still changes

`requires_grad = False` stops gradients. But BatchNorm also stores a running mean of its
inputs, and in training mode it updates this **without** gradients. To freeze it completely,
put the backbone in evaluation mode after every call to `model.train()`. This is what
`frozen_backbone=True` does in our `fit` function.

```python
for keep in [False, True]:
    model, optimizer = frozen(classes=2)
    norm = model.backbone[1]
    before = norm.running_mean.clone()
    fit(model, optimizer, images, labels, epochs=5, frozen_backbone=keep)
    changed = not torch.equal(before, norm.running_mean)
    print(f"backbone.eval() used: {keep!s:5}  running mean changed: {changed}")
```

Output:

```text
backbone.eval() used: False  running mean changed: True
backbone.eval() used: True   running mean changed: False
```

## With a downloaded model

For photos, use a model that was pretrained on many photos. The package `torchvision` has
several. The steps are the same: load, replace the last layer, freeze, train. The capstone
project does this with your own images: see [capstone](../../capstone/README.md).

Before you use a downloaded model, read its licence, and prepare your images in the same
way as its training images: the same size, the same mean and standard deviation.

## Exercises

Run `uv run learn check 13`.

1. `freeze`: stop the gradients and the BatchNorm updates.
2. `replace_head`: swap the last layer and keep the input size.
3. `parameter_groups`: two learning rates.
4. `cache_features`: run the frozen backbone only once, to train much faster.

## Recap

- A pretrained model helps when its features fit your new question. Measure it.
- Replace the head, then create the optimizer.
- Freeze when you have little data. Fine-tune with a small learning rate when you have more.
- BatchNorm needs `eval()` as well, not only `requires_grad = False`.

## Further reading

- [torchvision models and weights](https://docs.pytorch.org/vision/stable/models.html)
- [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)
  by Jason Yosinski, Jeff Clune, Yoshua Bengio and Hod Lipson

Next: [chapter 14, debugging](../14_debugging/README.md)
