<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 2. Broadcasting, indexing and einsum

Python loops over tensors are slow, because Python handles one number at a time.
PyTorch handles the whole tensor in one call. This chapter shows how to say what
you want without a loop.

## What you will learn

- combine tensors of different shapes (broadcasting)
- pick out the values you need (indexing)
- write sums and products clearly (`einsum`)

## Reductions: which dimension disappears?

`sum`, `mean` and `max` reduce a dimension to one number. The `dim` you pass is the
dimension that **disappears**.

```python
import torch

marks = torch.tensor([[80.0, 60.0, 70.0], [90.0, 50.0, 40.0]])  # 2 students, 3 subjects
print("mean per student:", marks.mean(dim=1))  # the 3 subjects disappear
print("mean per subject:", marks.mean(dim=0))  # the 2 students disappear
```

Output:

```text
mean per student: tensor([70., 60.])
mean per subject: tensor([85., 55., 55.])
```

With `keepdim=True` the dimension stays, with size 1. This matters below.

```python
print(marks.mean(dim=1).shape, marks.mean(dim=1, keepdim=True).shape)
```

Output:

```text
torch.Size([2]) torch.Size([2, 1])
```

## Broadcasting

When shapes differ, PyTorch tries to stretch the smaller tensor. The rule:

1. Write the two shapes one above the other, **aligned on the right**.
2. Each pair of sizes must be equal, or one of them must be 1 or missing.
3. A size of 1 (or a missing one) is stretched to match the other.

```text
marks             2  3        marks              2  3
subject bonus        3        student bonus         2
                  ----                           ----
result            2  3        error: 3 and 2 do not match
```

![A row is repeated down the table and a column is repeated across it](broadcast.svg)

```python
subject_bonus = torch.tensor([1.0, 0.0, 5.0])  # shape [3]: one per subject
print(marks + subject_bonus)

student_bonus = torch.tensor([10.0, 0.0])  # shape [2]: one per student
try:
    marks + student_bonus
except RuntimeError as err:
    print("RuntimeError:", err)

print(marks + student_bonus[:, None])  # shape [2, 1]: now it stretches across
```

Output:

```text
tensor([[81., 60., 75.],
        [91., 50., 45.]])
RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1
tensor([[90., 70., 80.],
        [90., 50., 40.]])
```

`x[:, None]` adds a new dimension of size 1. `x.unsqueeze(1)` does the same.

## Common mistake: a wrong shape that gives no error

A model returns predictions with shape `[4, 1]`. The targets have shape `[4]`. We
want the mean squared error. These predictions are perfect, so the error must be 0.

```python
prediction = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
target = torch.tensor([1.0, 2.0, 3.0, 4.0])

difference = prediction - target
print("shape:", tuple(difference.shape), " error:", (difference**2).mean().item())
```

Output:

```text
shape: (4, 4)  error: 2.5
```

Broadcasting made a 4 × 4 table: every prediction minus every target. There is no
error message, and a model trained this way learns to predict the mean. This is one
of the most common silent bugs in PyTorch. Make the shapes equal first:

```python
difference = prediction.squeeze(1) - target
print("shape:", tuple(difference.shape), " error:", (difference**2).mean().item())
```

Output:

```text
shape: (4,)  error: 0.0
```

A good habit is to write `assert prediction.shape == target.shape` before a loss.

## Indexing

There are three kinds of indexing that you will use every day.

```python
x = torch.arange(12).reshape(3, 4)
print("slice:      ", x[:, 1].tolist())  # column 1 of every row
print("mask:       ", x[x > 8].tolist())  # only the values where the condition is true
print("index list: ", x[[0, 2]].tolist())  # rows 0 and 2
```

Output:

```text
slice:       [1, 5, 9]
mask:        [9, 10, 11]
index list:  [[0, 1, 2, 3], [8, 9, 10, 11]]
```

If you give **two** index lists, PyTorch pairs them up. Here we take one value from
each row: row 0 column 3, row 1 column 0, row 2 column 1. Later we use exactly this
to find the score that a model gave to the correct class.

```python
correct_class = torch.tensor([3, 0, 1])
print(x[torch.arange(3), correct_class])
```

Output:

```text
tensor([3, 4, 9])
```

## Matrix multiplication and einsum

`A @ B` multiplies matrices: `[n, k] @ [k, m]` gives `[n, m]`. The inner sizes must
match, and they disappear.

`einsum` says the same with a letter for each dimension. A letter that is missing on
the right of the arrow is multiplied and **summed**.

```python
A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
B = torch.tensor([[10.0, 0.0], [0.0, 1.0]])

print(A @ B)
print(torch.einsum("nk,km->nm", A, B))  # the same
print("row sums:", torch.einsum("nk->n", A))
print("row dot row:", torch.einsum("nk,nk->n", A, B))  # one dot product per row
```

Output:

```text
tensor([[10.,  2.],
        [30.,  4.]])
tensor([[10.,  2.],
        [30.,  4.]])
row sums: tensor([3., 7.])
row dot row: tensor([10.,  4.])
```

`einsum` is most useful with three or more dimensions, where `@` and transposes become
hard to read. We use it for attention in chapter 12.

## Exercises

Run `uv run learn check 02`.

1. `centre_columns`: subtract the mean of each column.
2. `pick_scores`: take the score of the correct class from each row.
3. `pairwise_distances`: the distance between every pair of points, with no loop.
4. `batch_bilinear`: a three-tensor product with `einsum`.

## Recap

- `dim` names the dimension that disappears.
- Broadcasting aligns shapes on the right and stretches sizes of 1.
- `[n, 1]` minus `[n]` gives `[n, n]`. Check shapes before you compute a loss.
- In `einsum`, a letter missing from the output is summed.

## Further reading

- [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)
- [torch.einsum](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html)

Next: [chapter 3, autograd](../03_autograd/README.md)
