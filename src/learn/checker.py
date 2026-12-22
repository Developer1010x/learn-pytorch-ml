"""Check a learner's exercise file and explain what is wrong in plain words.

Each chapter has a checks.py with functions marked by @check. A check receives
the learner's module, calls their functions and raises AssertionError with a
readable message if the answer is not right.
"""

import importlib.util
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch


@dataclass(frozen=True)
class Check:
    title: str
    hints: tuple[str, ...]
    run: Callable[[ModuleType], None]


@dataclass(frozen=True)
class Result:
    check: Check
    status: str  # "pass", "todo", "wrong" or "error"
    message: str = ""


def check(title: str, *hints: str) -> Callable[[Callable[[ModuleType], None]], Check]:
    """Turn a function into a Check. The first hint is shown on every failure."""

    def wrap(function: Callable[[ModuleType], None]) -> Check:
        return Check(title, hints, function)

    return wrap


def show(value: object) -> str:
    """A short, readable form of a value for error messages."""
    if isinstance(value, torch.Tensor):
        if value.numel() <= 12:
            return f"{value.tolist()} (shape {tuple(value.shape)}, {value.dtype})"
        return f"a tensor of shape {tuple(value.shape)}, {value.dtype}"
    return repr(value)


def same(actual: object, expected: object, what: str) -> None:
    """Assert that a plain Python value is exactly right."""
    if actual is None and expected is not None:
        raise AssertionError(f"{what} returned None. Did you forget `return`?")
    if type(actual) is not type(expected) or actual != expected:
        raise AssertionError(f"{what}\n  expected {show(expected)}\n  got      {show(actual)}")


def close(actual: object, expected: torch.Tensor, what: str, tol: float = 1e-4) -> None:
    """Assert that a tensor has the right type, shape, dtype and values, in that order."""
    if actual is None:
        raise AssertionError(f"{what} returned None. Did you forget `return`?")
    if not isinstance(actual, torch.Tensor):
        raise AssertionError(f"{what} should be a tensor, but it is a {type(actual).__name__}.")
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{what} has the wrong shape\n"
            f"  expected {tuple(expected.shape)}\n  got      {tuple(actual.shape)}"
        )
    if actual.dtype != expected.dtype:
        raise AssertionError(
            f"{what} has the wrong dtype\n  expected {expected.dtype}\n  got      {actual.dtype}"
        )
    if not torch.allclose(
        actual.detach().double(), expected.detach().double(), rtol=tol, atol=tol, equal_nan=True
    ):
        raise AssertionError(
            f"{what} has the wrong values\n"
            f"  expected {show(expected.detach())}\n  got      {show(actual.detach())}"
        )


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # multiprocessing and dataclasses look modules up here
    spec.loader.exec_module(module)
    return module


def load_checks(path: Path) -> list[Check]:
    module = load_module(path, f"checks_{path.parent.name}")
    return [value for value in vars(module).values() if isinstance(value, Check)]


def run_check(item: Check, module: ModuleType) -> Result:
    try:
        item.run(module)
    except NotImplementedError:
        return Result(item, "todo", "Not started yet.")
    except AssertionError as err:
        return Result(item, "wrong", str(err))
    except Exception as err:
        # Point at the last line of the learner's own file, not at our code.
        own = [f for f in traceback.extract_tb(err.__traceback__) if f.filename == module.__file__]
        where = f"\n  at line {own[-1].lineno}: {own[-1].line}" if own else ""
        return Result(item, "error", f"{type(err).__name__}: {err}{where}")
    return Result(item, "pass")


def run_checks(checks_file: Path, exercise_file: Path) -> list[Result]:
    module = load_module(exercise_file, f"exercise_{exercise_file.stem}")
    return [run_check(item, module) for item in load_checks(checks_file)]
