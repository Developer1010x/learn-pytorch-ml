<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 1. Tensors: shape, dtype, device and strides

A model is a set of numbers. Your data is a set of numbers. PyTorch keeps both
in one type of object, the **tensor**. If you understand tensors well, most
PyTorch error messages become easy to read.

## What you will learn

- make a tensor and read its shape, dtype and device
- change the shape without changing the numbers
- know when two tensors share the same memory, and why this can surprise you

## A tensor is a grid of numbers

One number is a tensor with 0 dimensions. A list is 1 dimension, a table is 2,
and a batch of colour images is 4: (image, colour channel, row, column).

```python
import torch

number = torch.tensor(7)
row = torch.tensor([1.0, 2.0, 3.0])
table = torch.tensor([[1, 2, 3], [4, 5, 6]])

print("number:", number.shape, "dimensions:", number.ndim)
print("row:   ", row.shape, "dimensions:", row.ndim)
print("table: ", table.shape, "dimensions:", table.ndim)
```

Output:

```text
number: torch.Size([]) dimensions: 0
row:    torch.Size([3]) dimensions: 1
table:  torch.Size([2, 3]) dimensions: 2
```

Read the shape from the outside to the inside. `table` has 2 rows, and each row
has 3 numbers, so its shape is `[2, 3]`.

You will often create tensors without typing the values:

```python
print(torch.zeros(2, 3))
print(torch.arange(6))
torch.manual_seed(0)  # the same "random" numbers every time
print(torch.rand(2, 2))
```

Output:

```text
tensor([[0., 0., 0.],
        [0., 0., 0.]])
tensor([0, 1, 2, 3, 4, 5])
tensor([[0.4963, 0.7682],
        [0.0885, 0.1320]])
```

## dtype: the kind of number

Every number in one tensor has the same type. Python integers become `int64`.
Python decimals become `float32`. Models use `float32` because it is accurate
enough and uses half the memory of `float64`.

```python
print(table.dtype, row.dtype)
print("bytes used:", table.numel() * table.element_size(), "and", row.numel() * row.element_size())
print(table.float() / 2)
```

Output:

```text
torch.int64 torch.float32
bytes used: 48 and 12
tensor([[0.5000, 1.0000, 1.5000],
        [2.0000, 2.5000, 3.0000]])
```

Some operations need decimals. The mean of whole numbers is usually not a whole
number, so PyTorch refuses to guess:

```python
try:
    table.mean()
except RuntimeError as err:
    print("RuntimeError:", err)

print("fixed:", table.float().mean())
```

Output:

```text
RuntimeError: mean(): could not infer output dtype. Input dtype must be either a floating point or complex dtype. Got: Long
fixed: tensor(3.5000)
```

## device: where the numbers live

A tensor lives in the memory of one device: the CPU, an NVIDIA GPU (`cuda`) or
the GPU in an Apple computer (`mps`). Two tensors must be on the same device
before you can combine them. In this course `pick_device()` finds the best one,
and `.to(device)` moves a tensor there. The code then runs on any machine.

```python
from learn.device import pick_device

device = pick_device()
table = table.to(device)
```

```python
print(table.device)
```

Output:

```text
cpu
```

## Strides: how a shape is stored

Computer memory is one long line. A 2 × 3 table is stored as 6 numbers in a row,
together with a rule for finding each one. That rule is the **stride**: how many
steps to move in memory when you move by one along each dimension.

![One line of memory seen as two different tables](strides.svg)

```python
a = torch.arange(6).reshape(2, 3)
print(a)
print("shape", tuple(a.shape), "stride", a.stride())

b = a.T  # transpose: swap rows and columns
print(b)
print("shape", tuple(b.shape), "stride", b.stride())
```

Output:

```text
tensor([[0, 1, 2],
        [3, 4, 5]])
shape (2, 3) stride (3, 1)
tensor([[0, 3],
        [1, 4],
        [2, 5]])
shape (3, 2) stride (1, 3)
```

The transpose did not move any number. It only swapped the two strides, so it is
instant, even for a very large tensor. The result is called a **view**: a new
description of the same memory.

`view`, `reshape`, `.T`, `permute` and slices like `a[0]` give views when they can.
Two methods look similar but behave differently:

- `x.view(...)` always returns a view. If that is impossible, it raises an error.
- `x.reshape(...)` returns a view if possible, and copies the data if not.

```python
try:
    b.view(6)
except RuntimeError as err:
    print("RuntimeError:", str(err).split(" (")[0])

print(b.reshape(6))  # works, because reshape is allowed to copy
```

Output:

```text
RuntimeError: view size is not compatible with input tensor's size and stride
tensor([0, 3, 1, 4, 2, 5])
```

A tensor whose numbers are stored in reading order is **contiguous**. `a` is
contiguous and `b` is not, which is why `b.view(6)` failed.

```python
print(a.is_contiguous(), b.is_contiguous())
```

Output:

```text
True False
```

## Common mistake: changing a view changes the original

We want to keep the first row, then set it to zero in a separate tensor.

```python
scores = torch.tensor([[90, 80, 70], [60, 50, 40]])
first = scores[0]
first[:] = 0  # we think we only change `first`
print(scores)
```

Output:

```text
tensor([[ 0,  0,  0],
        [60, 50, 40]])
```

The original data is damaged and there was no error message. `first` is a view, so
writing to it writes to `scores`. If you plan to write, make a copy with `clone()`:

```python
scores = torch.tensor([[90, 80, 70], [60, 50, 40]])
first = scores[0].clone()
first[:] = 0
print(scores)
```

Output:

```text
tensor([[90, 80, 70],
        [60, 50, 40]])
```

## Common mistake: using reshape to transpose

Both lines below give shape `[3, 2]`, but only one of them swaps rows and columns.

```python
print("reshape:", a.reshape(3, 2).tolist())
print("transpose:", a.T.tolist())
```

Output:

```text
reshape: [[0, 1], [2, 3], [4, 5]]
transpose: [[0, 3], [1, 4], [2, 5]]
```

`reshape` keeps the reading order and cuts the line in new places. A transpose
changes which number is next to which. If you use `reshape` by mistake, the shape
is right, no error appears, and your model trains on mixed-up data.

## Exercises

Run `uv run learn check 01`. The first run creates `work/ch01.py` for your answers.

1. `make_grid`: build a table that counts upwards, as `float32`.
2. `to_channels_first`: change image layout from (row, column, colour) to
   (colour, row, column).
3. `zero_first_row`: return a changed copy and leave the input alone.
4. `strides_for`: work out the strides of a contiguous tensor yourself.

## Recap

- Shape is the size of each dimension, from outside to inside.
- Every tensor has one dtype and one device.
- A view shares memory with the original. Use `clone()` before you write to it.
- `reshape` cuts the same line of numbers in new places. It does not transpose.

## Further reading

- [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html), the official
  list of operations that return views
- [Tensor attributes](https://docs.pytorch.org/docs/stable/tensor_attributes.html): dtype,
  device and layout

Next: [chapter 2, broadcasting, indexing and einsum](../02_broadcasting/README.md)
