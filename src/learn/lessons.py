"""Turn a lesson.py into README.md and lesson.ipynb, and test that they agree.

lesson.py is the only file that a person edits. It uses the "percent" format:

    # %% [markdown]
    # Text, one comment per line.
    # %%
    print("code")
    # %% tags=["loose"]
    print("code whose exact output differs between machines")

The two generated files show the output of a real run. The notebook stores that
output, and the README is rendered from it.
"""

import contextlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

HEADER = re.compile(r'^# %%(?P<markdown> \[markdown\])?(?: tags=\["(?P<tag>\w+)"\])?$')
NUMBER = re.compile(r"-?\d+\.\d+(?:e[+-]?\d+)?|-?\d+e[+-]?\d+|-?\d+")


@dataclass
class Cell:
    kind: str  # "markdown" or "code"
    source: str
    line: int  # line number in lesson.py where the source starts
    loose: bool = False
    output: str = ""


def parse(path: Path) -> list[Cell]:
    cells: list[Cell] = []
    body: list[str] = []

    def close_cell() -> None:
        if cells:
            cells[-1].source = "\n".join(body).strip("\n")

    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        header = HEADER.match(line)
        if header:
            close_cell()
            body = []
            kind = "markdown" if header["markdown"] else "code"
            cells.append(Cell(kind, "", number + 1, loose=header["tag"] == "loose"))
        elif line.startswith("# %%"):
            raise ValueError(f"{path}:{number}: cannot read cell header {line!r}")
        elif not cells:
            raise ValueError(f"{path}:{number}: text before the first cell")
        elif cells[-1].kind == "markdown":
            if not line.startswith("#"):
                if line:
                    raise ValueError(f"{path}:{number}: markdown lines must start with '# '")
                continue
            body.append(line[2:])
        else:
            body.append(line)
    close_cell()
    return cells


def execute(cells: list[Cell], path: Path) -> None:
    """Run the code cells in order, in one namespace, and store what they print."""
    namespace = {"__name__": "__main__", "__file__": str(path)}
    for cell in cells:
        if cell.kind != "code":
            continue
        # Blank lines in front make line numbers in error messages match lesson.py.
        code = compile("\n" * (cell.line - 1) + cell.source, str(path), "exec")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(code, namespace)
        cell.output = printed.getvalue()


def to_notebook(cells: list[Cell]) -> str:
    made = []
    count = 0
    for index, cell in enumerate(cells):
        entry = {
            "cell_type": cell.kind,
            "id": f"cell-{index}",
            "metadata": {"tags": ["loose"]} if cell.loose else {},
            "source": cell.source.splitlines(keepends=True),
        }
        if cell.kind == "code":
            count += 1
            entry["execution_count"] = count
            entry["outputs"] = []
            if cell.output:
                stream = {"name": "stdout", "output_type": "stream"}
                entry["outputs"] = [stream | {"text": cell.output.splitlines(keepends=True)}]
        made.append(entry)
    notebook = {
        "cells": made,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def to_readme(cells: list[Cell]) -> str:
    parts = [
        "<!-- Generated from lesson.py by `uv run learn build`. Edit lesson.py, not this file. -->"
    ]
    for cell in cells:
        if cell.kind == "markdown":
            parts.append(cell.source)
        else:
            parts.append(f"```python\n{cell.source}\n```")
            if cell.output:
                parts.append(f"Output:\n\n```text\n{cell.output.rstrip()}\n```")
    return "\n\n".join(parts) + "\n"


def stored_outputs(notebook: Path) -> list[str]:
    """Return the output of each code cell in a committed notebook."""
    outputs = []
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            outputs.append("".join("".join(o["text"]) for o in cell["outputs"]))
    return outputs


def build(folder: Path) -> None:
    """Run the lesson and write README.md and lesson.ipynb."""
    torch.set_num_threads(1)  # one thread, so that a rebuild gives the same digits
    cells = parse(folder / "lesson.py")
    execute(cells, folder / "lesson.py")
    (folder / "lesson.ipynb").write_text(to_notebook(cells), encoding="utf-8")
    (folder / "README.md").write_text(to_readme(cells), encoding="utf-8")


def out_of_date(folder: Path) -> list[str]:
    """Return the generated files that do not match lesson.py. Does not run the code."""
    cells = parse(folder / "lesson.py")
    code = [cell for cell in cells if cell.kind == "code"]
    notebook = folder / "lesson.ipynb"
    readme = folder / "README.md"
    if not notebook.exists() or not readme.exists():
        return ["README.md", "lesson.ipynb"]
    outputs = stored_outputs(notebook)
    if len(outputs) != len(code):
        return ["lesson.ipynb"]
    for cell, output in zip(code, outputs, strict=True):
        cell.output = output
    wrong = []
    if notebook.read_text(encoding="utf-8") != to_notebook(cells):
        wrong.append("lesson.ipynb")
    if readme.read_text(encoding="utf-8") != to_readme(cells):
        wrong.append("README.md")
    return wrong


def same_output(old: str, new: str, loose: bool) -> bool:
    """Compare printed output, allowing small numeric differences between machines.

    Text and whole numbers must match exactly. Decimal numbers may differ by 5%
    or 0.02. A loose cell only has to print the same number of lines.
    """
    if loose:
        return len(old.splitlines()) == len(new.splitlines())
    if " ".join(NUMBER.sub("#", old).split()) != " ".join(NUMBER.sub("#", new).split()):
        return False
    for a, b in zip(NUMBER.findall(old), NUMBER.findall(new), strict=True):
        if a == b:
            continue
        if "." not in a and "e" not in a:
            return False
        if abs(float(a) - float(b)) > max(0.02, 0.05 * abs(float(a))):
            return False
    return True
