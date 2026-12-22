# %% [markdown]
# # 1. Tensors: shape, dtype, device and strides
#
# A model is a set of numbers. Your data is a set of numbers. PyTorch keeps both
# in one type of object, the **tensor**. If you understand tensors well, most
# PyTorch error messages become easy to read.
#
# ## What you will learn
#
# - make a tensor and read its shape, dtype and device
# - change the shape without changing the numbers
# - know when two tensors share the same memory, and why this can surprise you
#
# ## A tensor is a grid of numbers
#
# One number is a tensor with 0 dimensions. A list is 1 dimension, a table is 2,
# and a batch of colour images is 4: (image, colour channel, row, column).

# %%
import torch

number = torch.tensor(7)
row = torch.tensor([1.0, 2.0, 3.0])
table = torch.tensor([[1, 2, 3], [4, 5, 6]])

print("number:", number.shape, "dimensions:", number.ndim)
print("row:   ", row.shape, "dimensions:", row.ndim)
print("table: ", table.shape, "dimensions:", table.ndim)

# %% [markdown]
# Read the shape from the outside to the inside. `table` has 2 rows, and each row
# has 3 numbers, so its shape is `[2, 3]`.
#
# You will often create tensors without typing the values:

# %%
print(torch.zeros(2, 3))
print(torch.arange(6))
torch.manual_seed(0)  # the same "random" numbers every time
print(torch.rand(2, 2))

# %% [markdown]
# ## dtype: the kind of number
#
# Every number in one tensor has the same type. Python integers become `int64`.
# Python decimals become `float32`. Models use `float32` because it is accurate
# enough and uses half the memory of `float64`.

# %%
print(table.dtype, row.dtype)
print("bytes used:", table.numel() * table.element_size(), "and", row.numel() * row.element_size())
print(table.float() / 2)

# %% [markdown]
# Some operations need decimals. The mean of whole numbers is usually not a whole
# number, so PyTorch refuses to guess:

# %%
try:
    table.mean()
except RuntimeError as err:
    print("RuntimeError:", err)

print("fixed:", table.float().mean())

# %% [markdown]
# ## device: where the numbers live
#
# A tensor lives in the memory of one device: the CPU, an NVIDIA GPU (`cuda`) or
# the GPU in an Apple computer (`mps`). Two tensors must be on the same device
# before you can combine them. In this course `pick_device()` finds the best one,
# and `.to(device)` moves a tensor there. The code then runs on any machine.
#
# ```python
# from learn.device import pick_device
#
# device = pick_device()
# table = table.to(device)
# ```

# %%
print(table.device)

# %% [markdown]
# ## Strides: how a shape is stored
#
# Computer memory is one long line. A 2 × 3 table is stored as 6 numbers in a row,
# together with a rule for finding each one. That rule is the **stride**: how many
# steps to move in memory when you move by one along each dimension.
#
# ![One line of memory seen as two different tables](strides.svg)

# %%
a = torch.arange(6).reshape(2, 3)
print(a)
print("shape", tuple(a.shape), "stride", a.stride())

b = a.T  # transpose: swap rows and columns
print(b)
print("shape", tuple(b.shape), "stride", b.stride())

# %% [markdown]
# The transpose did not move any number. It only swapped the two strides, so it is
# instant, even for a very large tensor. The result is called a **view**: a new
# description of the same memory.
#
# `view`, `reshape`, `.T`, `permute` and slices like `a[0]` give views when they can.
# Two methods look similar but behave differently:
#
# - `x.view(...)` always returns a view. If that is impossible, it raises an error.
# - `x.reshape(...)` returns a view if possible, and copies the data if not.

# %%
try:
    b.view(6)
except RuntimeError as err:
    print("RuntimeError:", str(err).split(" (")[0])

print(b.reshape(6))  # works, because reshape is allowed to copy

# %% [markdown]
# A tensor whose numbers are stored in reading order is **contiguous**. `a` is
# contiguous and `b` is not, which is why `b.view(6)` failed.

# %%
print(a.is_contiguous(), b.is_contiguous())

# %% [markdown]
# ## Common mistake: changing a view changes the original
#
# We want to keep the first row, then set it to zero in a separate tensor.

# %%
scores = torch.tensor([[90, 80, 70], [60, 50, 40]])
first = scores[0]
first[:] = 0  # we think we only change `first`
print(scores)

# %% [markdown]
# The original data is damaged and there was no error message. `first` is a view, so
# writing to it writes to `scores`. If you plan to write, make a copy with `clone()`:

# %%
scores = torch.tensor([[90, 80, 70], [60, 50, 40]])
first = scores[0].clone()
first[:] = 0
print(scores)

# %% [markdown]
# ## Common mistake: using reshape to transpose
#
# Both lines below give shape `[3, 2]`, but only one of them swaps rows and columns.

# %%
print("reshape:", a.reshape(3, 2).tolist())
print("transpose:", a.T.tolist())

# %% [markdown]
# `reshape` keeps the reading order and cuts the line in new places. A transpose
# changes which number is next to which. If you use `reshape` by mistake, the shape
# is right, no error appears, and your model trains on mixed-up data.
#
# ## Exercises
#
# Run `uv run learn check 01`. The first run creates `work/ch01.py` for your answers.
#
# 1. `make_grid`: build a table that counts upwards, as `float32`.
# 2. `to_channels_first`: change image layout from (row, column, colour) to
#    (colour, row, column).
# 3. `zero_first_row`: return a changed copy and leave the input alone.
# 4. `strides_for`: work out the strides of a contiguous tensor yourself.
#
# ## Recap
#
# - Shape is the size of each dimension, from outside to inside.
# - Every tensor has one dtype and one device.
# - A view shares memory with the original. Use `clone()` before you write to it.
# - `reshape` cuts the same line of numbers in new places. It does not transpose.
#
# ## Further reading
#
# - [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html), the official
#   list of operations that return views
# - [Tensor attributes](https://docs.pytorch.org/docs/stable/tensor_attributes.html): dtype,
#   device and layout
#
# Next: [chapter 2, broadcasting, indexing and einsum](../02_broadcasting/README.md)
