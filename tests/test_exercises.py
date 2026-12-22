"""Every solution passes every check. Every unsolved exercise fails its check."""

import ast

from learn.checker import run_checks


def signatures(path):
    """Names and arguments of all functions, including the methods of classes."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        for item in node.body if isinstance(node, ast.ClassDef) else [node]:
            if isinstance(item, ast.FunctionDef):
                owner = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
                found[owner + item.name] = ast.unparse(item.args)
    return found


def test_every_solution_passes(chapter):
    results = run_checks(chapter.checks, chapter.solution)
    assert [(r.check.title, r.message) for r in results if r.status != "pass"] == []


def test_every_starter_fails(chapter):
    results = run_checks(chapter.checks, chapter.starter)
    assert len(results) >= 3
    assert [r.check.title for r in results if r.status not in ("todo", "wrong")] == []


def test_every_exercise_has_a_hint_and_is_named_in_the_lesson(chapter):
    lesson = chapter.lesson.read_text(encoding="utf-8")
    for result in run_checks(chapter.checks, chapter.starter):
        assert result.check.hints, result.check.title
        name = result.check.title.split(": ")[1]
        assert f"`{name}`" in lesson, f"{name} is not in the exercise list of the lesson"


def test_solution_has_the_same_functions_as_the_starter(chapter):
    starter, solution = signatures(chapter.starter), signatures(chapter.solution)
    assert starter.items() <= solution.items()
