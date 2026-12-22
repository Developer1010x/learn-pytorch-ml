"""Solutions for chapter 15."""

import json
import math
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn


def save_checkpoint(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int
) -> None:
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}, path
    )


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["epoch"]


def input_is_usual(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, limit: float) -> bool:
    return bool((((x - mean) / std).abs() <= limit).all())


def is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer that is too large for a float
        return False


def answer_request(
    body: bytes, names: list[str], predict: Callable[[list[float]], str]
) -> tuple[int, dict]:
    try:
        data = json.loads(body)
    except ValueError:
        return 400, {"error": "the body is not valid JSON"}
    if not isinstance(data, dict):
        return 400, {"error": "send a JSON object"}
    for name in names:
        if not is_number(data.get(name)):
            return 400, {"error": f"{name} must be a number"}
    return 200, {"answer": predict([float(data[name]) for name in names])}
