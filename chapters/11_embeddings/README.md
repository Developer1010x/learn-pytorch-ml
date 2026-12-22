<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 11. Embeddings: from words to numbers

A model can only multiply numbers, so words must become numbers first. An **embedding**
gives each word its own small vector, and training decides what is in it.

## What you will learn

- turn text into token numbers
- understand that an embedding is only a table lookup
- handle padding correctly
- look inside a trained model, and find out that it learned a shortcut

## The task: who wrote this sentence?

We have 4,000 sentences: half from *Pride and Prejudice* by Jane Austen, and half from
*The Adventures of Sherlock Holmes* by Arthur Conan Doyle.

```python
import re
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from learn.data import load_sentences
from learn.device import pick_device

pairs = load_sentences()
names = ["Austen", "Doyle"]
for sentence, label in pairs[1:4]:
    print(f"{names[label]}: {sentence}")

train_pairs, val_pairs = pairs[:3200], pairs[3200:]
```

Output:

```text
Austen: If I could but see you as happy!
Doyle: More than once I have surprised her in tears.
Austen: He may live in my memory as the most amiable man of my acquaintance but that is all.
```

## Tokens and the vocabulary

First cut each sentence into **tokens**. Here a token is a lower-case word. The
**vocabulary** is the list of all words we know, and each word has a number. Two numbers
are special:

- 0 is padding, to make sentences equally long
- 1 is "unknown", for words that are not in the vocabulary

We build the vocabulary from the training sentences only.

```python
def tokenize(sentence):
    return re.findall(r"[a-z]+", sentence.lower())


counts = Counter(word for sentence, _ in train_pairs for word in tokenize(sentence))
words = ["<pad>", "<unknown>"] + [word for word, count in counts.most_common() if count >= 3]
number_of = {word: i for i, word in enumerate(words)}


def encode(sentence):
    return torch.tensor([number_of.get(word, 1) for word in tokenize(sentence)])


print("different words:", len(counts), " in the vocabulary:", len(words))
print(encode("The dog saw a xylophone"))
```

Output:

```text
different words: 5236  in the vocabulary: 1824
tensor([   2, 1157,  174,    7,    1])
```

## An embedding is a table

`nn.Embedding(words, size)` is a table with one row for each word. To embed a word, take
its row. Mathematically this equals a one-hot vector times a matrix, but a lookup is much
faster.

```python
torch.manual_seed(0)
table = nn.Embedding(num_embeddings=5, embedding_dim=3)
word = torch.tensor(2)
print("lookup:          ", table(word).tolist() == table.weight[2].tolist())
one_hot = F.one_hot(word, num_classes=5).float()
print("one-hot @ matrix:", torch.equal(one_hot @ table.weight, table.weight[2]))
```

Output:

```text
lookup:           True
one-hot @ matrix: True
```

The numbers in the table are weights. At first they are random. Training changes them.

## From many word vectors to one sentence vector

The simplest way is to take the mean of the word vectors. Then a linear layer decides.
This ignores the word order. "Dog bites man" and "man bites dog" become the same.

## Common mistake: padding inside the mean

In a batch, short sentences are filled with 0. If the mean includes the padding, the same
sentence gives a different result next to a long sentence than next to a short one.

```python
short = torch.tensor([[2, 3, 0, 0, 0, 0]])  # 2 words and 4 paddings
alone = torch.tensor([[2, 3]])
torch.set_printoptions(precision=2, sci_mode=False)
print("alone: ", table(alone).mean(dim=1).detach())
print("padded:", table(short).mean(dim=1).detach())
```

Output:

```text
alone:  tensor([[ 0.00,  0.12, -0.27]])
padded: tensor([[ 1.03, -0.16, -1.54]])
```

To fix it, multiply the padding by 0 and divide by the real number of words:

```python
def masked_mean(vectors, tokens):
    mask = (tokens != 0).unsqueeze(-1)  # shape (batch, length, 1)
    return (vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


print("alone: ", masked_mean(table(alone), alone).detach())
print("padded:", masked_mean(table(short), short).detach())
```

Output:

```text
alone:  tensor([[ 0.00,  0.12, -0.27]])
padded: tensor([[ 0.00,  0.12, -0.27]])
```

`clamp(min=1)` protects us from dividing by 0 if a sentence has no words at all.

## Train the model

```python
class AuthorModel(nn.Module):
    def __init__(self, words, size=32):
        super().__init__()
        self.table = nn.Embedding(words, size)
        self.output = nn.Linear(size, 2)

    def forward(self, tokens):
        return self.output(masked_mean(self.table(tokens), tokens))


def collate(pairs):
    tokens = [encode(sentence) for sentence, _ in pairs]
    labels = torch.tensor([label for _, label in pairs])
    return nn.utils.rnn.pad_sequence(tokens, batch_first=True), labels


device = pick_device()


def accuracy(model, pairs):
    tokens, labels = collate(pairs)
    model.eval()
    with torch.no_grad():
        predicted = model(tokens.to(device)).argmax(dim=1).cpu()
    return (predicted == labels).float().mean().item()


torch.manual_seed(0)
model = AuthorModel(len(words)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
for epoch in range(1, 6):
    model.train()
    for tokens, labels in DataLoader(train_pairs, batch_size=64, shuffle=True, collate_fn=collate):
        loss = F.cross_entropy(model(tokens.to(device)), labels.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(
        f"epoch {epoch}  train {accuracy(model, train_pairs):.3f}  "
        f"validation {accuracy(model, val_pairs):.3f}"
    )
```

Output:

```text
epoch 1  train 0.714  validation 0.705
epoch 2  train 0.798  validation 0.775
epoch 3  train 0.847  validation 0.804
epoch 4  train 0.880  validation 0.822
epoch 5  train 0.910  validation 0.830
```

The training accuracy grows faster than the validation accuracy. You know this sign from
chapter 6: the model starts to overfit.

## What did it learn?

We send each word alone through the model and look at the difference between the two
scores. These are the words that say most clearly "Doyle" and "Austen":

```python
model.eval()
with torch.no_grad():
    logits = model(torch.arange(2, len(words), device=device)[:, None]).cpu()
towards_doyle = logits[:, 1] - logits[:, 0]
ranking = towards_doyle.argsort(descending=True) + 2  # + 2 for the two special tokens
print("Doyle: ", " ".join(words[i] for i in ranking[:12]))
print("Austen:", " ".join(words[i] for i in ranking.flip(0)[:12]))
```

Output:

```text
Doyle:  holmes black note assistant mad case criminal whitney police crime interesting raise
Austen: bennet answer wickham elizabeth darcy jane proud everything consequence added charlotte astonished
```

Several of these words are names, such as Holmes and Elizabeth. Others belong to the topic,
such as police and crime. The model learned what these two **books** are about, and we asked
about the **author**. That is a **shortcut**. It works on this dataset, but the name Holmes
cannot help with a different book by the same author.

How much of the accuracy comes from names? We replace every word that is almost always
written with a capital letter in the middle of a sentence, and test again.

```python
capital, total = Counter(), Counter()
for sentence, _ in train_pairs:
    for word in re.findall(r"[A-Za-z]+", sentence)[1:]:  # skip the first word
        total[word.lower()] += 1
        capital[word.lower()] += word[0].isupper()
proper = {w for w in total if capital[w] / total[w] > 0.9} - {"i"}


def hide_names(sentence):
    return re.sub(r"[A-Za-z]+", lambda m: "Zzz" if m[0].lower() in proper else m[0], sentence)


print("example:", hide_names("Elizabeth saw Mr Darcy in London"))
without_names = [(hide_names(sentence), label) for sentence, label in val_pairs]
print(f"validation, names hidden: {accuracy(model, without_names):.3f}")
```

Output:

```text
example: Zzz saw Zzz Zzz in Zzz
validation, names hidden: 0.772
```

The accuracy falls, but it stays far above 0.5, so names are only a part of it. A high
accuracy does not tell you **why** the model is right. Look inside before you trust it.

## Exercises

Run `uv run learn check 11`.

1. `build_vocabulary`: number the words, with the special tokens first.
2. `embed`: an embedding lookup without `nn.Embedding`.
3. `masked_mean`: with a mask of your own, from memory.
4. `most_similar`: find the nearest words with cosine similarity.

## Recap

- Text becomes tokens, tokens become numbers, numbers become vectors.
- An embedding is a table of weights. Lookup is indexing.
- Padding must not influence the result. Use a mask.
- Check what your model uses. It takes the easiest path, not the one you had in mind.

## Further reading

- [nn.Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
  by Tomas Mikolov, Kai Chen, Greg Corrado and Jeffrey Dean, the word2vec paper

Next: [chapter 12, attention](../12_attention/README.md)
