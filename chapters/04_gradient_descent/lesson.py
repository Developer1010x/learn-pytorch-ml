# %% [markdown]
# # 4. Gradient descent by hand
#
# Now we train a first model. We write every step ourselves, with no training library,
# so that later you know what the library does.
#
# ## What you will learn
#
# - the four steps of every training loop: predict, measure, compute slopes, update
# - what the learning rate does
# - why inputs should be scaled before training
#
# ## The problem
#
# Scientists measured penguins at Palmer Station, Antarctica. Can we estimate a penguin's
# weight from the length of its flipper (its wing)? This is **regression**: the answer is
# a number, not a category.

# %%
import torch

from learn.data import load_penguins

penguins = load_penguins()
flipper = torch.tensor([p["flipper_length_mm"] for p in penguins])
mass = torch.tensor([p["body_mass_g"] for p in penguins]) / 1000  # grams to kilograms

print("penguins:", len(penguins))
for i in range(3):
    print(f"flipper {flipper[i]:.0f} mm  mass {mass[i]:.2f} kg")

# %% [markdown]
# ## The model and the loss
#
# Our model is a straight line: `prediction = w * x + b`. Training means finding good
# values for `w` and `b`. To compare two lines we need one number that says how bad a
# line is. This is the **loss**. We use the mean squared error: take the differences,
# square them, take the mean.
#
# First we scale the input: subtract the mean and divide by the standard deviation. The
# result has mean 0 and standard deviation 1. The "common mistake" section below shows
# what happens without this step.

# %%
x = (flipper - flipper.mean()) / flipper.std()
print(f"before: from {flipper.min():.0f} to {flipper.max():.0f}")
print(f"after:  from {x.min():.2f} to {x.max():.2f}")

# %% [markdown]
# ## The training loop
#
# Imagine you stand on a hill in thick fog and want to reach the valley. You feel the
# slope under your feet and take a small step downhill, again and again. The gradient is
# the slope. The **learning rate** is the size of your step.
#
# ![Steps moving down a curve towards the lowest point](descent.svg)

# %%
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
learning_rate = 0.1

for step in range(51):
    prediction = w * x + b  # 1. predict
    loss = ((prediction - mass) ** 2).mean()  # 2. measure the error
    w.grad, b.grad = None, None
    loss.backward()  # 3. compute the slopes
    with torch.no_grad():  # 4. take a small step downhill
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad
    if step % 10 == 0:
        print(f"step {step:2d}  loss {loss.item():.3f}  w {w.item():.3f}  b {b.item():.3f}")

# %% [markdown]
# The loss falls quickly and then stops falling. It does not reach 0, because flipper
# length alone cannot explain all of a penguin's weight.
#
# The square root of the loss is in kilograms, so it is easier to understand. For a
# comparison, look at the error if we always answer with the mean weight. Always compare
# a model with a simple rule like this. It is called a **baseline**.

# %%
print(f"typical error of the model:    {loss.item() ** 0.5:.2f} kg")
print(f"typical error of the baseline: {(mass - mass.mean()).pow(2).mean().sqrt():.2f} kg")

# %% [markdown]
# For a straight line there is also an exact formula, called least squares. Gradient
# descent should find the same line. It does. We still use gradient descent for the rest
# of the course, because there is no exact formula for models with hidden layers.

# %%
columns = torch.stack([x, torch.ones_like(x)], dim=1)
exact = torch.linalg.lstsq(columns, mass[:, None]).solution.squeeze(1)
print(f"exact:            w {exact[0]:.3f}  b {exact[1]:.3f}")
print(f"gradient descent: w {w.item():.3f}  b {b.item():.3f}")

# %% [markdown]
# ## The learning rate
#
# Too small, and you walk for a very long time. Too large, and you jump over the valley
# and land higher on the other side. We wrap the loop in a function and try three values.


# %%
def train(x, y, learning_rate, steps):
    """Fit a line and return the loss at every step."""
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    losses = []
    for _ in range(steps):
        loss = ((w * x + b - y) ** 2).mean()
        w.grad, b.grad = None, None
        loss.backward()
        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
        losses.append(loss.item())
    return losses


for learning_rate in [0.001, 0.1, 1.1]:
    losses = train(x, mass, learning_rate, steps=50)
    print(f"learning rate {learning_rate:<5}  first {losses[0]:.2f}  last {losses[-1]:.3g}")

# %% [markdown]
# ## Common mistake: inputs that are not scaled
#
# Here is the same training with the raw flipper length in millimetres. Watch the loss.

# %%
losses = train(flipper, mass, learning_rate=0.1, steps=50)
print("first losses:", [f"{value:.3g}" for value in losses[:4]])
print("last loss:   ", losses[-1])

# %% [markdown]
# `nan` means "not a number". The loss grew until it was too large for `float32`. The
# gradient for `w` is multiplied by the input, and the input is about 200, so each step
# is far too long.
#
# You could use a tiny learning rate, but then `b` almost does not move. Look at the loss
# after many more steps, and compare it with the scaled version:

# %%
raw = train(flipper, mass, learning_rate=0.00002, steps=2000)[-1]
scaled = train(x, mass, learning_rate=0.1, steps=50)[-1]
print(f"raw inputs, 2000 tiny steps: {raw:.3f}")
print(f"scaled inputs, 50 steps:     {scaled:.3f}")

# %% [markdown]
# Scaling your inputs is a cheap fix that you should always try first.
#
# ## Exercises
#
# Run `uv run learn check 04`.
#
# 1. `standardise`: scale each column of a table.
# 2. `descent_step`: one update of all parameters.
# 3. `fit_line`: the full loop, from memory.
# 4. `fit_with_momentum`: a better update rule that remembers its direction.
#
# ## Recap
#
# - Every training loop does this: predict, measure, compute slopes, update.
# - The learning rate is the first thing to change when training goes wrong.
# - A loss that becomes `nan` or grows usually means that the steps are too large.
# - Scale the inputs, and compare with a simple baseline.
#
# ## Further reading
#
# - [torch.optim](https://docs.pytorch.org/docs/stable/optim.html): the update rules that
#   PyTorch provides
# - [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/): the people and the
#   research behind the data
#
# Next: [chapter 5, logistic regression](../05_logistic_regression/README.md)
