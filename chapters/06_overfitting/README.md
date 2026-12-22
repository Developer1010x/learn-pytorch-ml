<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 6. Overfitting: training, validation and test data

A student who memorises the answers to last year's exam gets full marks on last year's
exam. That tells you nothing about this year's exam. Models have the same problem. It is
called **overfitting**, and it is the main reason why a model looks good at home and then
fails in real use.

## What you will learn

- split data into training, validation and test sets, and what each one is for
- recognise overfitting in the numbers
- reduce it with weight decay
- avoid **data leakage**, the mistake that makes useless models look excellent

## A small experiment

We make our own data here, so that we know the truth: a smooth curve plus some noise. We
train on only 15 points. Then we measure the error on 200 new points from the same curve.

```python
import torch

torch.manual_seed(0)


def measure(x):
    """The true curve plus random noise."""
    return torch.sin(3 * x) + 0.3 * torch.randn(len(x), dtype=torch.float64)


x_train = torch.linspace(-1, 1, 15, dtype=torch.float64)
y_train = measure(x_train)
x_val = torch.rand(200, dtype=torch.float64) * 2 - 1  # anywhere between -1 and 1
y_val = measure(x_val)
```

The model is a polynomial: `w0 + w1·x + w2·x² + ...`. A higher degree means a more
flexible curve. This is still a linear model, because the powers of `x` are only extra
input columns, so we can use the exact formula from chapter 4.

```python
def powers(x, degree):
    return torch.stack([x**k for k in range(degree + 1)], dim=1)


def error(w, x, y):
    return ((powers(x, len(w) - 1) @ w - y) ** 2).mean().item()


print("degree  training error  validation error")
for degree in [0, 1, 3, 5, 8, 11, 14]:
    w = torch.linalg.lstsq(powers(x_train, degree), y_train[:, None]).solution[:, 0]
    print(f"{degree:6d}  {error(w, x_train, y_train):14.3f}  {error(w, x_val, y_val):16.3g}")
```

Output:

```text
degree  training error  validation error
     0           0.651             0.672
     1           0.382             0.292
     3           0.062             0.117
     5           0.053             0.128
     8           0.046             0.131
    11           0.005             0.305
    14           0.000              12.5
```

Read the two columns separately.

- The **training error** always goes down. With degree 14 the curve has 15 free numbers
  for 15 points, so it passes through all of them.
- The **validation error** goes down, then up again. The flexible curve learned the noise
  of these 15 points, and the noise is different in new data.

![Training error keeps falling while validation error falls and then rises](curve.svg)

| What you see | Name | What to try |
|---|---|---|
| both errors are high | underfitting | a more flexible model, longer training |
| training low, validation high | overfitting | more data, a simpler model, weight decay |
| both are low and close | a good fit | stop, and check once on the test set |

## Three sets, three jobs

- **Training set**: the model learns from it.
- **Validation set**: you compare models and settings with it. You look at it often.
- **Test set**: you look at it once, at the end, to report the result.

Why not two sets? When you try 50 settings and keep the best one for the validation set,
part of its good result is luck. The test set was not part of the choice, so its result
is honest. If you look at the test set and then change the model, it is no longer a test
set.

## Weight decay

An overfitted curve bends sharply, and for that it needs large weights. **Weight decay**
adds a price for large weights to the loss. In optimizers it is the `weight_decay`
setting. For this model there is an exact formula, called ridge regression.

```python
def ridge(x, y, degree, decay):
    X = powers(x, degree)
    price = decay * torch.eye(degree + 1, dtype=X.dtype)
    return torch.linalg.solve(X.T @ X + price, X.T @ y)


print(" decay  training error  validation error  largest weight")
for decay in [1e-9, 1e-4, 1e-2, 1.0, 10.0]:
    w = ridge(x_train, y_train, 14, decay)
    train_error, val_error = error(w, x_train, y_train), error(w, x_val, y_val)
    print(f"{decay:6.0e}  {train_error:14.3f}  {val_error:16.3g}  {w.abs().max():14.3g}")
```

Output:

```text
 decay  training error  validation error  largest weight
 1e-09           0.002             0.772        2.05e+03
 1e-04           0.039             0.141            10.3
 1e-02           0.049             0.133            2.53
 1e+00           0.146             0.196            1.17
 1e+01           0.455             0.462           0.321
```

The model has degree 14 in every row. A little decay makes the training error worse and
the validation error better, because the weights stay small. Too much decay makes both
worse: now the model is too stiff to follow the real curve.

## Common mistake: data leakage

Leakage means that information from the validation set reaches the model before the test.
Here is an extreme example. The inputs are random numbers and the labels are coin flips.
There is **nothing** to learn, so an honest accuracy is about 0.5.

There are 2,000 input columns, which is a lot. We keep the 20 columns that agree best with
the labels, then split the data, then train.

```python
torch.manual_seed(0)
inputs = torch.randn(200, 2000)
labels = torch.randint(0, 2, (200,)).float() * 2 - 1  # -1 or +1


def best_columns(x, y, count=20):
    strength = (x * y[:, None]).mean(dim=0).abs()
    return strength.topk(count).indices


def validation_accuracy(columns):
    x, y = inputs[:, columns], labels
    w = torch.linalg.lstsq(x[:100], y[:100, None]).solution  # train on the first 100
    return ((x[100:] @ w).sign()[:, 0] == y[100:]).float().mean().item()


leaky = best_columns(inputs, labels)
print("columns chosen with ALL rows:     ", round(validation_accuracy(leaky), 2))
```

Output:

```text
columns chosen with ALL rows:      0.78
```

This looks like a useful model for coin flips, which is impossible. The columns were
chosen with the validation labels, so the exam questions were known in advance. The fix is
one line: **split first**, and make every choice with the training rows only.

```python
honest = best_columns(inputs[:100], labels[:100])
print("columns chosen with training rows:", round(validation_accuracy(honest), 2))
```

Output:

```text
columns chosen with training rows: 0.48
```

Smaller leaks are more common:

- the mean and standard deviation for scaling are computed on all rows
- the same person, or almost the same photo, is in both the training and test sets
- data with dates is split at random, so the model sees the future

## Exercises

Run `uv run learn check 06`.

1. `split_indices`: three random sets that do not overlap.
2. `scale_with_training`: scale without leakage.
3. `best_epoch`: early stopping, another way to reduce overfitting.
4. `k_fold`: use every row for validation once, when you have little data.

## Recap

- Only the error on new data matters.
- Low training error with high validation error means overfitting.
- Choose with the validation set. Report with the test set, once.
- Split first. Then compute means, choose columns and train.

## Further reading

- [Randomness in PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html): how
  to get the same split and the same result again

Next: [chapter 7, nn.Module and the training loop](../07_modules/README.md)
