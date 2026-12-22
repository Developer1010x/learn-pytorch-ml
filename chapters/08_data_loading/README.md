<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 8. Dataset and DataLoader

In chapter 7 all the data went through the model in one step. Large datasets do not fit
in memory, and one step per pass over the data is slow learning. So we train on small
groups of rows, called **mini-batches**. One pass over all the data is an **epoch**.

## What you will learn

- describe your data with a `Dataset`
- get shuffled batches with a `DataLoader`
- join examples of different lengths with `collate_fn`

## Dataset: how many, and give me number i

A `Dataset` needs two methods: `__len__` and `__getitem__`. If your data is images on a
disk, `__getitem__` opens one file. The rest of your code does not change.

```python
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from learn.data import load_digits


class DigitDataset(Dataset):
    """8 x 8 images of handwritten digits."""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


train_images, train_labels, test_images, test_labels = load_digits()
dataset = DigitDataset(train_images, train_labels)
image, label = dataset[3]
print("examples:", len(dataset), " image:", tuple(image.shape), " label:", label.item())
for row in image:
    print("".join(" .:*#"[int(value * 4)] * 2 for value in row))
```

Output:

```text
examples: 3823  image: (8, 8)  label: 4
        ::##    
    ..##::**..  
    **::  **..  
  ::########::  
    ....**::    
        **..    
        ##      
        **
```

Always look at a few examples with your own eyes. Many bugs are visible here.

## DataLoader: batches

The `DataLoader` asks the dataset for examples and stacks them. The new first dimension
is the batch dimension.

```python
torch.manual_seed(0)
loader = DataLoader(dataset, batch_size=64, shuffle=True)
images, labels = next(iter(loader))
print("one batch:", tuple(images.shape), tuple(labels.shape))

sizes = [len(labels) for _, labels in loader]
print("batches per epoch:", len(sizes), " size of the last one:", sizes[-1])
```

Output:

```text
one batch: (64, 8, 8) (64,)
batches per epoch: 60  size of the last one: 47
```

The last batch is smaller, because 3823 is not a multiple of 64. Two effects:

- Never write the batch size as a fixed number inside a model. Use `len(x)`.
- If you take the mean of the batch accuracies, the small batch counts too much. Count
  the correct answers and divide by the number of examples.

Other useful settings are `drop_last=True`, which skips the small batch, and
`num_workers`, which loads data in extra processes. Start with `num_workers=0`. Raise it
only if the model waits for data, for example when it opens large image files.

## Common mistake: sorted data without shuffling

Many datasets are sorted: first all the zeros, then all the ones, and so on. Each batch
then shows only one class. We train the same model on the same sorted data, first without
and then with shuffling.

```python
by_label = train_labels.argsort(stable=True)
sorted_dataset = DigitDataset(train_images[by_label], train_labels[by_label])


def train_and_test(shuffle):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(3):  # epochs
        for images, labels in DataLoader(sorted_dataset, batch_size=64, shuffle=shuffle):
            loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        predicted = model(test_images).argmax(dim=1)
    print("accuracy:", round((predicted == test_labels).float().mean().item(), 2))
    shares = predicted.bincount(minlength=10) / len(predicted)
    print("share of each predicted digit:", " ".join(f"{s:.2f}" for s in shares))


print("shuffle=False")
train_and_test(shuffle=False)
print("shuffle=True")
train_and_test(shuffle=True)
```

Output:

```text
shuffle=False
accuracy: 0.24
share of each predicted digit: 0.06 0.00 0.00 0.00 0.02 0.00 0.07 0.00 0.01 0.85
shuffle=True
accuracy: 0.92
share of each predicted digit: 0.10 0.10 0.09 0.09 0.10 0.11 0.10 0.10 0.10 0.11
```

Without shuffling, the last thing the model saw was many nines, so it answers 9 almost every
time. The loss printed during training can look excellent, because within a batch of
only nines, "always answer 9" is right.

Use `shuffle=True` for training. For validation and test data the order does not change
the result, so leave it off.

## Examples of different lengths

Sentences have different lengths, so they cannot be stacked into one tensor.

```python
sentences = [torch.tensor([5, 2]), torch.tensor([7, 1, 4, 9]), torch.tensor([3])]
try:
    next(iter(DataLoader(sentences, batch_size=3)))
except RuntimeError as err:
    print("RuntimeError:", str(err).split(",")[0])
```

Output:

```text
RuntimeError: stack expects each tensor to be equal size
```

A `collate_fn` is a function that joins a list of examples into a batch. Here we fill the
short ones with 0, which is called **padding**, and also return the real lengths. We need
them in chapter 11.

```python
def pad(examples):
    lengths = torch.tensor([len(e) for e in examples])
    return nn.utils.rnn.pad_sequence(examples, batch_first=True, padding_value=0), lengths


batch, lengths = next(iter(DataLoader(sentences, batch_size=3, collate_fn=pad)))
print(batch)
print("lengths:", lengths)
```

Output:

```text
tensor([[5, 2, 0, 0],
        [7, 1, 4, 9],
        [3, 0, 0, 0]])
lengths: tensor([2, 4, 1])
```

## Exercises

Run `uv run learn check 08`.

1. `batches_per_epoch`: predict `len(loader)` with arithmetic.
2. `PenguinDataset`: a dataset that reads rows and turns them into tensors.
3. `epoch_accuracy`: a correct accuracy, also when the last batch is small.
4. `balanced_weights`: help rare classes to appear as often as common ones.

## Recap

- A `Dataset` answers "how many?" and "give me number i".
- A `DataLoader` makes batches. Shuffle the training data.
- The last batch can be smaller.
- Use a `collate_fn` when examples have different sizes.

## Further reading

- [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)

Next: [chapter 9, hidden layers](../09_mlp/README.md)
