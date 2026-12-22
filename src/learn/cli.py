"""The `learn` command: list, run and check chapters."""

import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path

from learn import chapters, checker, lessons


def short(path: Path) -> str:
    return os.path.relpath(path, chapters.ROOT)


def list_chapters() -> int:
    for chapter in chapters.all_chapters():
        note = "started" if chapter.work.exists() else ""
        if chapter.number in chapters.NEEDS:
            note = "optional" + (", " + note if note else "")
        print(f"{chapter.number}  {chapter.title:55s} {note}".rstrip())
    return 0


def skip_if_missing(chapter: chapters.Chapter) -> bool:
    if chapter.missing_package:
        print(f"Chapter {chapter.number} is optional and needs {chapter.missing_package}.")
        print("Install it with `uv sync --group keras`, then add `--group keras` after `uv run`.")
        return True
    return False


def run(chapter: chapters.Chapter) -> int:
    if skip_if_missing(chapter):
        return 1
    runpy.run_path(str(chapter.lesson), run_name="__main__")
    return 0


def check(chapter: chapters.Chapter, solution: bool, all_hints: bool) -> int:
    if skip_if_missing(chapter):
        return 1
    if solution:
        target = chapter.solution
    else:
        target = chapter.work
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(chapter.starter, target)
            print(f"Created {short(target)}. Write your answers in that file.")
    print(f"Chapter {chapter.number}: {chapter.title}")
    print(f"Checking {short(target)}\n")

    try:
        results = checker.run_checks(chapter.checks, target)
    except SyntaxError as err:
        print(f"Python cannot read your file: {err.msg} at line {err.lineno}.")
        return 1
    labels = {"pass": "PASS ", "todo": "TODO ", "wrong": "WRONG", "error": "ERROR"}
    for result in results:
        print(f"{labels[result.status]} {result.check.title}")
        if result.status == "pass":
            continue
        if result.status != "todo":
            print("      " + result.message.replace("\n", "\n      "))
        shown = result.check.hints if all_hints else result.check.hints[:1]
        for hint in shown:
            print(f"      Hint: {hint}")

    passed = sum(result.status == "pass" for result in results)
    print(f"\n{passed} of {len(results)} exercises pass.")
    if passed == len(results):
        return 0
    if not all_hints and any(len(r.check.hints) > 1 and r.status != "pass" for r in results):
        print(f"More hints:  uv run learn check {chapter.number} --hints")
    print(f"Stuck?       Read solutions/ch{chapter.number}.py, close it, then write it yourself.")
    return 1


def build(selected: list[chapters.Chapter], check_only: bool) -> int:
    failed = 0
    for chapter in selected:
        if check_only:
            wrong = lessons.out_of_date(chapter.folder)
            if wrong:
                failed = 1
                print(f"{chapter.folder.name}: out of date: {', '.join(wrong)}")
            continue
        if chapter.missing_package:
            print(f"{chapter.folder.name}: skipped, {chapter.missing_package} is not installed")
            continue
        lessons.build(chapter.folder)
        print(f"{chapter.folder.name}: built")
    if check_only:
        print("Run `uv run learn build`." if failed else "Notebooks and pages match the lessons.")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(prog="learn", description="Course helper.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show all chapters")
    for name, text in [("run", "run a chapter's code"), ("check", "check your exercises")]:
        command = commands.add_parser(name, help=text)
        command.add_argument("chapter", help="chapter number, for example 03")
        if name == "check":
            command.add_argument("--hints", action="store_true", help="show every hint")
            command.add_argument("--solution", action="store_true", help="check our solution")
    command = commands.add_parser("build", help="regenerate notebooks and pages (for authors)")
    command.add_argument("chapter", nargs="*", help="chapter numbers; default is all")
    command.add_argument("--check", action="store_true", help="only report files out of date")
    args = parser.parse_args()

    try:
        if args.command == "list":
            return list_chapters()
        if args.command == "build":
            os.environ.setdefault("LEARN_DEVICE", "cpu")
            selected = [chapters.find_chapter(n) for n in args.chapter] or chapters.all_chapters()
            return build(selected, args.check)
        chapter = chapters.find_chapter(args.chapter)
    except LookupError as err:
        print(err, file=sys.stderr)
        return 2
    if args.command == "run":
        return run(chapter)
    return check(chapter, args.solution, args.hints)


if __name__ == "__main__":
    sys.exit(main())
