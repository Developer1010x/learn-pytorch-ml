import torch

from learn.checker import check, close, same


@check(
    "Exercise 1: build_vocabulary",
    "collections.Counter counts the words. Then sort the (word, count) pairs.",
    "sorted(counts, key=lambda w: (-counts[w], w)) sorts by count, then by alphabet.",
)
def vocabulary(work):
    sentences = [["the", "dog", "saw", "the", "cat"], ["a", "cat", "saw", "a", "bird"], ["the"]]
    expected = {"<pad>": 0, "<unknown>": 1, "the": 2, "a": 3, "cat": 4, "saw": 5}
    same(work.build_vocabulary(sentences, 2), expected, "build_vocabulary(sentences, 2)")


@check(
    "Exercise 2: embed",
    "You can index a tensor with a tensor of whole numbers, of any shape.",
)
def lookup(work):
    table = torch.arange(12.0).reshape(4, 3)
    tokens = torch.tensor([[1, 0], [3, 3]])
    expected = torch.tensor([[[3.0, 4, 5], [0, 1, 2]], [[9, 10, 11], [9, 10, 11]]])
    close(work.embed(table, tokens), expected, "embed(table, tokens)")


@check(
    "Exercise 3: masked_mean",
    "Build a mask of shape (batch, length): True where the position is less than the length.",
    "torch.arange(length)[None, :] < lengths[:, None]. Then add a last dimension of size 1.",
)
def mean(work):
    torch.manual_seed(0)
    vectors = torch.rand(3, 4, 2)
    lengths = torch.tensor([4, 1, 2])
    expected = torch.stack([vectors[i, :n].mean(dim=0) for i, n in enumerate(lengths.tolist())])
    close(work.masked_mean(vectors, lengths), expected, "masked_mean(vectors, lengths)")


@check(
    "Exercise 4: most_similar",
    "First divide every row of the table by its length: table.norm(dim=1, keepdim=True).",
    "Scores are table @ table[word]. Set the score of `word` to -inf, then use topk.",
)
def similar(work):
    table = torch.tensor([[1.0, 0.0], [10.0, 9.0], [0.9, 0.1], [-1.0, 0.0], [0.5, 0.2]])
    out = work.most_similar(table, 0, 3)
    if out == [1, 2, 4]:
        raise AssertionError("Long vectors win here. Scale every vector to length 1 first.")
    same(out, [2, 4, 1], "most_similar(table, 0, 3)")
