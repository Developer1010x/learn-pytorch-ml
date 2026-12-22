"""Lessons run, print what the pages say, and match the generated files."""

import re

import nbformat
import pytest
import torch

from learn import lessons

SECTIONS = ["What you will learn", "Common mistake", "Exercises", "Recap", "Further reading"]


def test_generated_files_match_the_lesson(chapter):
    assert lessons.out_of_date(chapter.folder) == []


def test_lesson_prints_what_the_page_shows(chapter):
    cells = lessons.parse(chapter.lesson)
    shown = lessons.stored_outputs(chapter.folder / "lesson.ipynb")
    lessons.execute(cells, chapter.lesson)
    torch.set_printoptions(profile="default")  # a lesson may have changed it
    code = [cell for cell in cells if cell.kind == "code"]
    for cell, old in zip(code, shown, strict=True):
        assert lessons.same_output(old, cell.output, cell.loose), (
            f"{chapter.lesson}:{cell.line}\n--- on the page\n{old}\n--- now\n{cell.output}"
        )


def test_lesson_has_all_sections(chapter):
    headings = re.findall(r"^# ## (.+)$", chapter.lesson.read_text(encoding="utf-8"), re.M)
    for section in SECTIONS:
        assert any(h.startswith(section) for h in headings), section


def test_notebook_is_valid(chapter):
    notebook = nbformat.read(chapter.folder / "lesson.ipynb", as_version=4)
    nbformat.validate(notebook)


@pytest.mark.parametrize(
    ("old", "new", "loose", "same"),
    [
        ("loss 0.500", "loss 0.510", False, True),
        ("loss 0.500", "loss 0.700", False, False),
        ("loss 1.5e+05", "loss 1.52e+05", False, True),
        ("shape (2, 3)", "shape (3, 2)", False, False),
        ("count 12", "count 13", False, False),
        ("loss 0.5", "error 0.5", False, False),
        ("a 1\nb 2", "c 9\nd 8", True, True),
        ("a 1\nb 2", "a 1", True, False),
    ],
)
def test_same_output(old, new, loose, same):
    assert lessons.same_output(old, new, loose) is same


def test_out_of_date_notices_a_changed_lesson(tmp_path):
    lesson = tmp_path / "lesson.py"
    lesson.write_text("# %% [markdown]\n# # 1. T\n# %%\nprint(1 + 1)\n")
    lessons.build(tmp_path)
    assert lessons.out_of_date(tmp_path) == []
    assert "```text\n2\n```" in (tmp_path / "README.md").read_text()

    lesson.write_text("# %% [markdown]\n# # 1. T\n# %%\nprint(1 + 2)\n")
    assert lessons.out_of_date(tmp_path) == ["lesson.ipynb", "README.md"]


def test_error_in_a_lesson_points_at_the_right_line(tmp_path):
    lesson = tmp_path / "lesson.py"
    lesson.write_text("# %% [markdown]\n# # 1. T\n# %%\nx = 1\nraise ValueError(x)\n")
    with pytest.raises(ValueError) as caught:
        lessons.execute(lessons.parse(lesson), lesson)
    assert caught.traceback[-1].lineno + 1 == 5
