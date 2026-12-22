# Glossary and cheat sheet

## Words

| Word | Meaning | Chapter |
|---|---|---|
| activation | a simple bend between layers, for example ReLU | 9 |
| attention | a weighted mean; the model computes the weights | 12 |
| autograd | PyTorch computes the gradients for you | 3 |
| baseline | a simple rule that your model must beat | 4 |
| batch, epoch | a small group of examples; one pass over all of them | 8 |
| broadcasting | stretching a size of 1 to match another tensor | 2 |
| convolution | a small set of weights that slides over an image | 10 |
| cross-entropy | -log(probability of the correct class) | 5 |
| data leakage | validation information reaches the model before the test | 6 |
| embedding | a table with one vector of weights per word | 11 |
| fine-tuning | training a pretrained model further, with small steps | 13 |
| gradient | how fast the loss changes when a weight changes | 3 |
| learning rate | the size of each training step | 4 |
| logits | raw scores, before softmax | 5 |
| loss | one number that says how wrong the model is | 4 |
| overfitting | good on training data, bad on new data | 6 |
| parameter | a number that training changes | 7 |
| softmax | turns scores into probabilities that add up to 1 | 5 |
| tensor | a grid of numbers with a shape, a dtype and a device | 1 |
| view | a new description of the same memory | 1 |
| weight decay | a price for large weights | 6 |

## The training loop

```python
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        ...  # measure the validation loss here
```

## Shapes

| Layer or function | Input | Output |
|---|---|---|
| `nn.Linear(a, b)` | `(..., a)` | `(..., b)` |
| `nn.Conv2d(a, b, k)` | `(n, a, h, w)` | `(n, b, h - k + 1, w - k + 1)` |
| `nn.MaxPool2d(2)` | `(n, c, h, w)` | `(n, c, h // 2, w // 2)` |
| `nn.Flatten()` | `(n, c, h, w)` | `(n, c * h * w)` |
| `nn.Embedding(words, d)` | `(n, length)` of int64 | `(n, length, d)` |
| `F.cross_entropy(logits, y)` | `(n, classes)` and `(n,)` of int64 | one number |

## When something is wrong

| You see | Look at |
|---|---|
| `mat1 and mat2 shapes cannot be multiplied` | the input size of the next `Linear`; print shapes |
| `Expected all tensors to be on the same device` | `.to(device)` for the model **and** the data |
| `element 0 of tensors does not require grad` | `no_grad`, `detach` or `item` before the loss |
| loss is `nan` | learning rate, unscaled inputs, `log(0)` |
| loss does not move | `zero_grad` in the wrong place, optimizer with old parameters, zero weights |
| loss stops at a high value | softmax before `F.cross_entropy`, learning rate |
| training good, validation bad | overfitting: more data, weight decay, stop earlier |
| validation too good | data leakage, copies in both sets |
| predictions change on every call | `model.eval()` is missing |
| good in training, bad in use | the scaling is missing, or the new data is different |

## Save and load

```python
torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, "model.pt")
saved = torch.load("model.pt", map_location="cpu", weights_only=True)
model.load_state_dict(saved["state_dict"])
model.eval()
```
