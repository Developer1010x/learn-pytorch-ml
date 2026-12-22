import torch

from learn.checker import check, close


@check(
    "Exercise 1: attention_weights",
    "Three steps: dot products with @, divide by the square root of the size, softmax.",
    "Swap the last two dimensions of key with key.transpose(-2, -1). Softmax over dim=-1.",
)
def weights(work):
    query = torch.tensor([[[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]]])
    key = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0]]])
    out = work.attention_weights(query, key)
    unscaled = torch.softmax(query @ key.mT, dim=-1)
    if isinstance(out, torch.Tensor) and out.shape == unscaled.shape:
        if torch.allclose(out, unscaled):
            raise AssertionError("Very close. You forgot to divide by the square root of the size.")
        if not torch.allclose(out.sum(dim=-1), torch.ones(1, 2)):
            raise AssertionError("The weights of one query do not add up to 1. Check the softmax.")
    close(out, torch.softmax(query @ key.mT / 2, dim=-1), "attention_weights(query, key)")


@check(
    "Exercise 2: causal_mask",
    "Row i has True in columns 0 to i. This is a lower triangle.",
    "torch.ones(n, n, dtype=torch.bool).tril()",
)
def causal(work):
    expected = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]]).bool()
    close(work.causal_mask(3), expected, "causal_mask(3)")


@check(
    "Exercise 3: padding_mask",
    "Compare the tokens with 0, then add a dimension in the middle.",
)
def padding(work):
    tokens = torch.tensor([[5, 3, 0], [2, 0, 0]])
    expected = torch.tensor([[[1, 1, 0]], [[1, 0, 0]]]).bool()
    close(work.padding_mask(tokens), expected, "padding_mask(tokens)")


@check(
    "Exercise 4a: split_heads",
    "First reshape to (batch, length, heads, part). Then swap two dimensions.",
    "Do not reshape directly to the final shape. Chapter 1 shows why the numbers get mixed up.",
)
def split(work):
    x = torch.arange(48).reshape(2, 4, 6)
    out = work.split_heads(x, 3)
    expected = torch.stack([x[:, :, 0:2], x[:, :, 2:4], x[:, :, 4:6]], dim=1)
    if isinstance(out, torch.Tensor) and torch.equal(out, x.reshape(2, 3, 4, 2)):
        raise AssertionError("The shape is right, but the positions are mixed up.")
    close(out, expected, "split_heads(x, 3)")


@check(
    "Exercise 4b: join_heads",
    "Do the two steps of split_heads in the opposite order.",
    "x.transpose(1, 2) gives (batch, length, heads, part). Then use reshape.",
)
def join(work):
    x = torch.arange(48).reshape(2, 4, 6)
    parts = torch.stack([x[:, :, 0:2], x[:, :, 2:4], x[:, :, 4:6]], dim=1)
    close(work.join_heads(parts), x, "join_heads(split x)")
