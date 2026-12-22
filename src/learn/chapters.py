"""Find chapters on disk."""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"  # the learner's own files; Git ignores this folder

# Chapters that need a package outside the main install.
NEEDS = {"16": "tensorflow"}


@dataclass(frozen=True)
class Chapter:
    number: str
    folder: Path

    @property
    def lesson(self) -> Path:
        return self.folder / "lesson.py"

    @property
    def starter(self) -> Path:
        return self.folder / "exercises.py"

    @property
    def checks(self) -> Path:
        return self.folder / "checks.py"

    @property
    def solution(self) -> Path:
        return ROOT / "solutions" / f"ch{self.number}.py"

    @property
    def work(self) -> Path:
        """The learner's own copy of the starter."""
        return WORK / f"ch{self.number}.py"

    @property
    def title(self) -> str:
        """The first Markdown heading of the lesson, without the chapter number."""
        for line in self.lesson.read_text(encoding="utf-8").splitlines():
            if line.startswith("# # "):
                return line.removeprefix("# # ").split(". ", 1)[-1]
        raise ValueError(f"{self.lesson} has no title")

    @property
    def missing_package(self) -> str | None:
        package = NEEDS.get(self.number)
        if package and importlib.util.find_spec(package) is None:
            return package
        return None


def all_chapters() -> list[Chapter]:
    folders = sorted((ROOT / "chapters").glob("[0-9][0-9]_*"))
    return [Chapter(folder.name[:2], folder) for folder in folders]


def find_chapter(number: str) -> Chapter:
    """Accept "3", "03" or "03_autograd"."""
    wanted = number.split("_")[0].zfill(2)
    for chapter in all_chapters():
        if chapter.number == wanted:
            return chapter
    raise LookupError(f"There is no chapter {number!r}. Run `uv run learn list` to see them all.")
