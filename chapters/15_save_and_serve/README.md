<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->

# 15. Save, load and serve a model

A trained model that exists only in your notebook helps nobody. In this chapter we save
it, load it in a safe way, and answer requests over HTTP.

## What you will learn

- save the weights **and** everything else that a prediction needs
- why `weights_only=True` matters
- put a model behind a small web server, and reject bad input

## A model to save

We train a small penguin classifier, as in chapter 7. This time we also keep the mean and
standard deviation, because every future input must be scaled in the same way.

```python
import json
import pickle
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from learn.data import NUMERIC, load_penguins

penguins = load_penguins()
species = sorted({p["species"] for p in penguins})
x = torch.tensor([[p[name] for name in NUMERIC] for p in penguins])
y = torch.tensor([species.index(p["species"]) for p in penguins])
mean, std = x.mean(dim=0), x.std(dim=0)


def make_model(hidden):
    return nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 3))


torch.manual_seed(0)
model = make_model(hidden=16)
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
for _ in range(100):
    loss = F.cross_entropy(model((x - mean) / std), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"last training loss: {loss.item():.2f}")
```

Output:

```text
last training loss: 0.02
```

## What to save

`model.state_dict()` is a dictionary from parameter name to tensor. It holds the weights
but not the code. To use them later you need all of this:

- the weights
- the settings to build the same model again (`hidden`)
- the values for scaling the input
- the names of the classes, in the right order

```python
folder = Path(tempfile.mkdtemp())
path = folder / "penguins.pt"
torch.save(
    {
        "state_dict": model.state_dict(),
        "hidden": 16,
        "mean": mean,
        "std": std,
        "species": species,
        "inputs": list(NUMERIC),
    },
    path,
)
for name, value in model.state_dict().items():
    print(name, tuple(value.shape))
```

Output:

```text
0.weight (16, 4)
0.bias (16,)
3.weight (3, 16)
3.bias (3,)
```

## Load with weights_only=True

PyTorch files use Python's `pickle` format, and a pickle file can contain **instructions
to run code**. If you load a file from a stranger with plain pickle, it can do anything
that you can do on your computer. Here is a harmless example. This "model file" only
calls `print`, but it could call any function:

```python
class Surprise:
    def __reduce__(self):  # tells pickle: to load me, call print(...)
        return print, ("!!! this code ran while the file was loading",)


bad_path = folder / "from_a_stranger.pt"
torch.save({"state_dict": Surprise()}, bad_path)

pickle_result = pickle.loads(pickle.dumps(Surprise()))  # what an unsafe load does
```

Output:

```text
!!! this code ran while the file was loading
```

With `weights_only=True`, `torch.load` accepts only tensors and simple types such as
dictionaries, lists, strings and numbers. It refuses the rest:

```python
try:
    torch.load(bad_path, weights_only=True)
except pickle.UnpicklingError as err:
    print("refused:", "Unsupported global" in str(err))

checkpoint = torch.load(path, weights_only=True)
print("our own file loads:", sorted(checkpoint))
```

Output:

```text
refused: True
our own file loads: ['hidden', 'inputs', 'mean', 'species', 'state_dict', 'std']
```

This has been the default since PyTorch 2.6. Write it anyway: it shows your intention,
and it protects people with an older version. It reduces the risk, but it is not a reason
to open files from sources that you do not trust. If a file needs `weights_only=False`,
ask why.

## Predict with the loaded model

```python
class Predictor:
    """Everything that is needed to go from raw measurements to a species."""

    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.model = make_model(saved["hidden"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()  # switch dropout off
        self.mean, self.std = saved["mean"], saved["std"]
        self.species, self.inputs = saved["species"], saved["inputs"]

    def __call__(self, measurements):
        x = (torch.tensor([measurements]) - self.mean) / self.std
        with torch.no_grad():
            p = torch.softmax(self.model(x), dim=1)[0]
        return {"species": self.species[p.argmax()], "probability": round(p.max().item(), 3)}


predictor = Predictor(path)
measurements = [penguins[200][name] for name in NUMERIC]
print("input:  ", dict(zip(NUMERIC, measurements, strict=True)))
print("correct:", penguins[200]["species"])
print("answer: ", predictor(measurements))
```

Output:

```text
input:   {'bill_length_mm': 45.0, 'bill_depth_mm': 15.4, 'flipper_length_mm': 220.0, 'body_mass_g': 5050.0}
correct: Gentoo
answer:  {'species': 'Gentoo', 'probability': 1.0}
```

`map_location="cpu"` loads a model that was saved on a GPU on a machine without one.

## Common mistake: forgetting the scaling

This is the most common reason for "it worked in training but not in production". We give
the raw millimetres and grams to the model:

```python
with torch.no_grad():
    raw_answers = predictor.model(x).argmax(dim=1)
    scaled_answers = predictor.model((x - mean) / std).argmax(dim=1)
print(f"accuracy without scaling: {(raw_answers == y).float().mean():.2f}")
print(f"accuracy with scaling:    {(scaled_answers == y).float().mean():.2f}")
```

Output:

```text
accuracy without scaling: 0.36
accuracy with scaling:    1.00
```

No error, only wrong answers. The fix is what `Predictor` does: the scaling values are in
the same file as the weights, so nobody can forget them.

(These accuracies use the training penguins. We compare two ways of serving here; we do not
measure how good the model is.)

## Serve it over HTTP

Now other programs can send measurements and get an answer. We use only the Python standard
library. Input from outside is never trusted: check it, and answer with a clear message and
the status 400 if it is wrong.

```python
MAX_BODY = 10_000  # bytes


def read_measurements(body, names):
    """Turn a JSON request into a list of numbers, or raise ValueError."""
    try:
        data = json.loads(body)
    except ValueError:  # also covers text that is not valid UTF-8
        raise ValueError("the body is not valid JSON") from None
    if not isinstance(data, dict):
        raise ValueError("send a JSON object")
    values = []
    for name in names:
        value = data.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not 0 < value < 100_000:  # also refuses NaN
            raise ValueError(f"{name} is out of range")
        values.append(float(value))
    return values


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                raise ValueError("the body is empty or too large")
            values = read_measurements(self.rfile.read(length), predictor.inputs)
            status, answer = 200, predictor(values)
        except ValueError as err:
            status, answer = 400, {"error": str(err)}
        body = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # keep the lesson output short


server = HTTPServer(("127.0.0.1", 0), Handler)  # port 0: use any free port
threading.Thread(target=server.serve_forever, daemon=True).start()


def ask(data):
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}", data=json.dumps(data).encode()
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            print(response.status, response.read().decode())
    except urllib.error.HTTPError as err:
        print(err.code, err.read().decode())


good = dict(zip(NUMERIC, measurements, strict=True))
ask(good)
ask(good | {"body_mass_g": "heavy"})
ask([1, 2, 3])
server.shutdown()
server.server_close()
```

Output:

```text
200 {"species": "Gentoo", "probability": 1.0}
400 {"error": "body_mass_g must be a number"}
400 {"error": "send a JSON object"}
```

The address `127.0.0.1` means that only your own computer can reach the server. This is
right for learning. A public service also needs encryption, login, limits on the number of
requests, logs and monitoring, and usually a real web framework.

## Exercises

Run `uv run learn check 15`.

1. `save_checkpoint` and `load_checkpoint`: continue training after a stop.
2. `input_is_usual`: warn when an input is far from the training data.
3. `answer_request`: the core of a server, with input checks.

## Recap

- Save weights, settings, scaling values and class names together.
- Load with `weights_only=True`. Pickle files can run code.
- `model.eval()` and `torch.no_grad()` before you predict.
- Check every input that comes from outside.

## Further reading

- [torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
- [Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html)
- [pickle, with its security warning](https://docs.python.org/3/library/pickle.html)

Next: the [capstone project](../../capstone/README.md), or the optional
[chapter 16, the same model in Keras](../16_keras_optional/README.md)
