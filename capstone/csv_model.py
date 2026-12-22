"""Capstone A: train a model on your own CSV file, then use it.

    uv run python capstone/csv_model.py train data/penguins.csv --target species
    uv run python capstone/csv_model.py predict data/penguins.csv

The first row of the file must hold the column names. The target column decides the task:
numbers with many different values give regression, everything else gives classification.
"""

import argparse
import copy
import csv
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

MISSING = {"", "NA", "N/A", "NaN", "nan", "null", "None"}
MAX_CATEGORIES = 50
DEFAULT_MODEL = Path("runs/csv_model.pt")


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} has no data rows.")
    if any(None in row or None in row.values() for row in rows):
        raise SystemExit(f"{path}: some rows have more or fewer values than the header.")
    return rows


def to_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def plan_columns(rows: list[dict[str, str]], names: list[str]) -> list[dict]:
    """Decide from the TRAINING rows how each column becomes numbers (chapter 6)."""
    plan = []
    for name in names:
        values = [row[name] for row in rows if row[name] not in MISSING]
        numbers = [to_number(v) for v in values]
        if not values:
            print(f"  {name}: skipped, it is empty")
        elif None not in numbers:
            t = torch.tensor(numbers)
            spread = t.std().item() if len(t) > 1 else 0.0
            if spread == 0:
                print(f"  {name}: skipped, it always has the same value")
                continue
            entry = {"name": name, "kind": "number", "mean": t.mean().item(), "std": spread}
            plan.append(entry | {"fill": t.median().item()})
            print(f"  {name}: number")
        elif len(set(values)) > MAX_CATEGORIES:
            print(f"  {name}: skipped, {len(set(values))} different texts (is it a name or an id?)")
        else:
            plan.append({"name": name, "kind": "category", "values": sorted(set(values))})
            print(f"  {name}: category with {len(set(values))} values")
    if not plan:
        raise SystemExit("No usable input column is left.")
    return plan


def encode(rows: list[dict[str, str]], plan: list[dict]) -> torch.Tensor:
    """Scale the numbers. Give each category value its own 0/1 column."""
    columns = []
    for column in plan:
        texts = [row[column["name"]] for row in rows]
        if column["kind"] == "number":
            numbers = [None if t in MISSING else to_number(t) for t in texts]
            filled = [column["fill"] if n is None else n for n in numbers]
            columns.append((torch.tensor(filled) - column["mean"]) / column["std"])
        else:  # a value that was not in the training rows gives zeros everywhere
            columns += [torch.tensor([float(t == v) for t in texts]) for v in column["values"]]
    return torch.stack(columns, dim=1)


def make_model(inputs: int, outputs: int, hidden: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, outputs)
    )


def loss_and_score(output: torch.Tensor, y: torch.Tensor, task: str) -> tuple[torch.Tensor, float]:
    """The score is accuracy for classification and mean absolute error for regression."""
    if task == "classification":
        return F.cross_entropy(output, y), (output.argmax(dim=1) == y).float().mean().item()
    return F.mse_loss(output[:, 0], y), (output[:, 0] - y).abs().mean().item()


def train(path: Path, target: str, ignore: list[str], out: Path, seed: int = 0) -> dict:
    rows = read_rows(path)
    for name in [target, *ignore]:
        if name not in rows[0]:
            raise SystemExit(f"There is no column {name!r}. Columns: {', '.join(rows[0])}")
    rows = [row for row in rows if row[target] not in MISSING]
    unique = list({tuple(row.items()): row for row in rows}.values())
    print(f"{len(unique)} rows ({len(rows) - len(unique)} exact copies removed)")
    if len(unique) < 30:
        raise SystemExit("You need at least 30 different rows with a target value.")

    # Split first. Everything below that is "learned" uses the training rows only.
    torch.manual_seed(seed)
    order = torch.randperm(len(unique)).tolist()
    n_test = n_val = len(unique) * 15 // 100
    parts = {
        "test": [unique[i] for i in order[:n_test]],
        "val": [unique[i] for i in order[n_test : n_test + n_val]],
        "train": [unique[i] for i in order[n_test + n_val :]],
    }
    plan = plan_columns(parts["train"], [n for n in rows[0] if n != target and n not in ignore])
    x = {name: encode(part, plan) for name, part in parts.items()}

    numbers = [to_number(row[target]) for row in unique]
    task = "classification"
    if None not in numbers and len(set(numbers)) > 20:
        task = "regression"
        train_y = torch.tensor([float(row[target]) for row in parts["train"]])
        scale = (train_y.mean().item(), train_y.std().item())
        y = {
            name: (torch.tensor([float(row[target]) for row in part]) - scale[0]) / scale[1]
            for name, part in parts.items()
        }
        classes, unit = [], scale[1]
        baseline = (y["test"] - y["train"].median()).abs().mean().item() * unit
    else:
        classes = sorted({row[target] for row in unique})
        rare = [c for c, n in Counter(row[target] for row in unique).items() if n < 5]
        if len(classes) < 2:
            raise SystemExit("The target has only one value, so there is nothing to learn.")
        if rare:
            print(f"Warning: fewer than 5 rows for {', '.join(rare)}. Results will be unstable.")
        y = {n: torch.tensor([classes.index(r[target]) for r in p]) for n, p in parts.items()}
        scale, unit = (0.0, 1.0), 1.0
        baseline = (y["test"] == y["train"].mode().values).float().mean().item()
    print(f"Task: {task}. Rows: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()))

    hidden = 32
    model = make_model(x["train"].shape[1], max(1, len(classes)), hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    best_loss, best_epoch, best_state = float("inf"), 0, copy.deepcopy(model.state_dict())
    for epoch in range(1, 201):
        model.train()
        for batch in torch.randperm(len(y["train"])).split(32):
            loss, _ = loss_and_score(model(x["train"][batch]), y["train"][batch], task)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss, val_score = loss_and_score(model(x["val"]), y["val"], task)
        if val_loss.item() < best_loss:
            best_loss, best_epoch = val_loss.item(), epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 20 == 0:
            print(f"epoch {epoch:3d}  val loss {val_loss.item():.3f}  score {val_score * unit:.3f}")
        if epoch - best_epoch >= 20:  # early stopping
            break

    model.load_state_dict(best_state)
    with torch.no_grad():
        _, score = loss_and_score(model(x["test"]), y["test"], task)
    name = "accuracy" if task == "classification" else "mean absolute error"
    print(f"Best epoch: {best_epoch}")
    print(f"Test {name}: {score * unit:.3f}   (always the same simple answer: {baseline:.3f})")

    out.parent.mkdir(parents=True, exist_ok=True)
    saved = {"state_dict": best_state, "plan": plan, "hidden": hidden, "target": target}
    torch.save(saved | {"task": task, "classes": classes, "scale": list(scale)}, out)
    print(f"Saved {out}")
    return {"task": task, "score": score * unit, "baseline": baseline}


def predict(path: Path, model_path: Path) -> list[str]:
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    rows = read_rows(path)
    needed = [column["name"] for column in saved["plan"]]
    absent = [name for name in needed if name not in rows[0]]
    if absent:
        raise SystemExit(f"{path} has no column {', '.join(absent)}")
    x = encode(rows, saved["plan"])
    model = make_model(x.shape[1], max(1, len(saved["classes"])), saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        output = model(x)
    if saved["task"] == "classification":
        return [saved["classes"][i] for i in output.argmax(dim=1).tolist()]
    mean, std = saved["scale"]
    return [f"{value:.4g}" for value in (output[:, 0] * std + mean).tolist()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("train")
    command.add_argument("csv", type=Path)
    command.add_argument("--target", required=True, help="the column to predict")
    command.add_argument("--ignore", nargs="*", default=[], help="columns the model may not use")
    command.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    command = commands.add_parser("predict")
    command.add_argument("csv", type=Path)
    command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.command == "train":
        train(args.csv, args.target, args.ignore, args.out)
    else:
        print("\n".join(predict(args.csv, args.model)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
