<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 12. A small attention model

In chapter 11 we took the mean of all word vectors, so every word had the same
importance. **Attention** lets the model decide, for each input, which positions matter.
It is the main idea in the models behind modern chat assistants.

## What you will learn

- queries, keys and values, with a simple picture
- write attention in five lines
- see on a small task that attention solves what the mean cannot

## A task that needs looking things up

Each example is a small phone book followed by a question. Letters are keys, digits are
values: `B 7 E 2 A 5 E ?`. The question is about `E`, so the answer is 2.

We generate the examples ourselves. With 8 letters and 10 digits there are far too many
combinations to memorise.

```python
import torch
import torch.nn.functional as F
from torch import nn

from learn.device import pick_device

LETTERS = "ABCDEFGH"
PAIRS = 4


def make_batch(n, generator):
    """Tokens 0-9 are digits and tokens 10-17 are letters."""
    keys = torch.rand(n, len(LETTERS), generator=generator).argsort(dim=1)[:, :PAIRS]
    values = torch.randint(0, 10, (n, PAIRS), generator=generator)
    asked = torch.randint(0, PAIRS, (n,), generator=generator)
    rows = torch.arange(n)
    book = torch.stack([keys + 10, values], dim=2).reshape(n, 2 * PAIRS)
    question = keys[rows, asked] + 10
    return torch.cat([book, question[:, None]], dim=1), values[rows, asked]


def to_text(tokens):
    return " ".join(str(t) if t < 10 else LETTERS[t - 10] for t in tokens.tolist())


tokens, answers = make_batch(3, torch.Generator().manual_seed(0))
for row, answer in zip(tokens, answers, strict=True):
    print(to_text(row), "->", answer.item())
```

Output:

```text
C 4 D 1 E 9 G 9 E -> 9
E 9 F 0 G 1 C 2 C -> 2
C 3 D 0 G 5 E 5 E -> 5
```

## Query, key, value

Think of a library. You have a question in your mind (the **query**). Each book has a
label on its back (the **key**) and text inside (the **value**). You compare your query
with every key, and you read mostly the books that match.

![A query is compared with keys, softmax gives weights, values are mixed](attention.svg)

1. Compare the query with every key, using a dot product. A large result is a good match.
2. Divide by the square root of the vector size. This keeps the scores in a useful range.
3. Softmax: the scores become weights that add up to 1.
4. Return the weighted mean of the values.

```python
def attention(query, key, value, mask=None):
    """query (batch, q, size), key and value (batch, k, size). Returns (batch, q, size)."""
    scores = query @ key.transpose(-2, -1) / key.shape[-1] ** 0.5  # (batch, q, k)
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)  # weight 0 after softmax
    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


torch.manual_seed(0)
q, k, v = torch.rand(2, 3, 8), torch.rand(2, 5, 8), torch.rand(2, 5, 8)
ours, weights = attention(q, k, v)
print("output:", tuple(ours.shape), " weights:", tuple(weights.shape))
print("same as PyTorch:", torch.allclose(ours, F.scaled_dot_product_attention(q, k, v)))
```

Output:

```text
output: (2, 3, 8)  weights: (2, 3, 5)
same as PyTorch: True
```

In real projects use `F.scaled_dot_product_attention`. It gives the same result and is
faster.

## Common mistake: softmax over the wrong dimension

`weights` has shape (batch, queries, keys). Each **query** must share its attention over
the keys, so softmax uses the last dimension. With the wrong one there is no error:

```python
scores = torch.tensor([[2.0, 0.0, 0.0], [2.0, 1.0, 0.0]])  # 2 queries, 3 keys
wrong = torch.softmax(scores, dim=0)
right = torch.softmax(scores, dim=1)
print("wrong, sum per query:", wrong.sum(dim=1))
print("right, sum per query:", right.sum(dim=1))
```

Output:

```text
wrong, sum per query: tensor([1.2689, 1.7311])
right, sum per query: tensor([1.0000, 1.0000])
```

Check that the weights of each query add up to 1.

## The model

The tokens become embeddings. The model must also know the **order**: a value belongs to
the letter just before it. Attention alone does not see order, so we add a second
embedding for the position.

In layer 1, each position can look at the others and collect information, for example "the
letter before me is E". In layer 2, the question looks for the matching position.

For comparison, a second model uses the plain mean instead of attention.

```python
class Attention(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.query = nn.Linear(size, size, bias=False)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, size, bias=False)

    def forward(self, x):
        # Self-attention: queries, keys and values all come from the same sequence.
        mixed, self.weights = attention(self.query(x), self.key(x), self.value(x))
        return mixed


class Mean(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.value = nn.Linear(size, size)

    def forward(self, x):
        return self.value(x).mean(dim=1, keepdim=True).expand_as(x)


class LookupModel(nn.Module):
    def __init__(self, mixer, size=64, length=2 * PAIRS + 1):
        super().__init__()
        self.token = nn.Embedding(10 + len(LETTERS), size)
        self.position = nn.Embedding(length, size)
        self.mix1, self.mix2 = mixer(size), mixer(size)
        self.output = nn.Sequential(nn.Linear(size, size), nn.ReLU(), nn.Linear(size, 10))

    def forward(self, tokens):
        x = self.token(tokens) + self.position.weight
        x = x + self.mix1(x)  # "x +" keeps the old information: a residual connection
        x = x + self.mix2(x)
        return self.output(x[:, -1])  # answer at the position of the question


device = pick_device()
val_tokens, val_answers = make_batch(2000, torch.Generator().manual_seed(1))


def train(mixer, steps=600):
    torch.manual_seed(0)
    model = LookupModel(mixer).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(2)
    for _ in range(steps):
        tokens, answers = make_batch(128, generator)
        loss = F.cross_entropy(model(tokens.to(device)), answers.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predicted = model(val_tokens.to(device)).argmax(dim=1).cpu()
    accuracy = (predicted == val_answers).float().mean().item()
    print(f"{mixer.__name__:9s}  loss {loss.item():.2f}  accuracy {accuracy:.2f}")
    return model


train(Mean)
```

Output:

```text
Mean       loss 1.22  accuracy 0.35
```

```python
model = train(Attention)
```

Output:

```text
Attention  loss 0.00  accuracy 1.00
```

The mean model knows which digits are in the book, but not which one belongs to the
question, so it can only guess one of them. The attention model can look it up.

## Look at the attention weights

The question is the last position. Where does it look in layer 2? And where did that
position look in layer 1?

```python
example = val_tokens[:1]
with torch.no_grad():
    answer = model(example.to(device)).argmax(dim=1).item()
parts = to_text(example[0]).split()
layer1, layer2 = model.mix1.weights[0].cpu(), model.mix2.weights[0].cpu()
found = layer2[-1].argmax().item()

print("input:", " ".join(parts), " answer:", answer)
print(f"token  question looks at  position {found + 1} ({parts[found]}) looked at")
for i, token in enumerate(parts):
    print(f"{token:<5}  {layer2[-1, i]:17.2f}  {layer1[found, i]:24.2f}")
```

Output:

```text
input: E 7 B 6 G 1 C 3 G  answer: 1
token  question looks at  position 5 (G) looked at
E                   0.00                      0.02
7                   0.00                      0.00
B                   0.00                      0.00
6                   0.00                      0.06
G                   1.00                      0.02
1                   0.00                      0.69
C                   0.00                      0.17
3                   0.00                      0.00
G                   0.00                      0.04
```

In our run the model did **not** use the plan that we described above. We expected each
digit to look back at its letter. Instead, in layer 1 the letter looked mostly forward, at
its digit. In layer 2 the question found the same letter and took the digit from there.
Both plans work, and nobody told the model which one to use. On your machine you may see
another plan.

Be careful with such pictures. Here the task is simple and we know the answer. In a large
model, attention weights alone do not explain a decision.

## Causal masks

A model that writes text must not look at words that come later. A **causal mask**
allows each position to see only itself and earlier positions:

```python
mask = torch.ones(4, 4, dtype=torch.bool).tril()
print(mask.int())
_, weights = attention(torch.zeros(1, 4, 8), torch.zeros(1, 4, 8), torch.zeros(1, 4, 8), mask)
print(weights[0])
```

Output:

```text
tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000],
        [0.3333, 0.3333, 0.3333, 0.0000],
        [0.2500, 0.2500, 0.2500, 0.2500]])
```

With this mask and more layers you have the core of a GPT model.

## Exercises

Run `uv run learn check 12`.

1. `attention_weights`: from queries and keys to weights.
2. `causal_mask`: who may look at whom?
3. `padding_mask`: ignore the padding in a batch.
4. `split_heads` and `join_heads`: run several attentions in parallel.

## Recap

- Attention is a weighted mean, and the model computes the weights from the input.
- Softmax goes over the keys, the last dimension.
- Attention does not see order. Add position embeddings.
- A mask sets the scores of forbidden positions to minus infinity before the softmax.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) by Ashish Vaswani and
  others, the paper that introduced the transformer
- [F.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [gpt-from-scratch](https://github.com/Developer1010x/gpt-from-scratch): the next step, a
  complete GPT

Next: [chapter 13, transfer learning](../13_transfer/README.md)
