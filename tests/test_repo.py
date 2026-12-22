"""Links, data files, figures and the command line."""

import hashlib
import re
import subprocess
import sys

import pytest

from learn import chapters, cli, data

ROOT = chapters.ROOT


def test_relative_links_exist():
    pages = [p for p in ROOT.rglob("*.md") if ".venv" not in p.parts and "raw" not in p.parts]
    assert len(pages) > 15
    broken = []
    for page in pages:
        text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL)
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if target.startswith(("http", "#")):
                continue
            if not (page.parent / target.split("#")[0]).exists():
                broken.append(f"{page.relative_to(ROOT)}: {target}")
    assert broken == []


def test_every_chapter_is_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for chapter in chapters.all_chapters():
        assert f"(chapters/{chapter.folder.name}/README.md)" in readme


def test_data_files_match_their_checksums():
    listed = (ROOT / "data" / "SHA256SUMS").read_text().split("\n")
    for line in filter(None, listed):
        digest, name = line.split()
        assert hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() == digest, name


def test_datasets_load():
    penguins = data.load_penguins()
    assert len(penguins) == 333
    train_images, train_labels, test_images, _ = data.load_digits()
    assert train_images.shape == (3823, 8, 8) and test_images.shape == (1797, 8, 8)
    assert train_images.min() == 0 and train_images.max() == 1
    assert train_labels.unique().tolist() == list(range(10))
    labels = [label for _, label in data.load_sentences()]
    assert len(labels) == 4000 and sum(labels) == 2000


def test_figures_match_the_script():
    command = [sys.executable, str(ROOT / "scripts" / "make_figures.py"), "--check"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def run_cli(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["learn", *arguments])
    return cli.main()


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    """Send the learner's files to a temporary folder."""
    monkeypatch.setattr(chapters, "WORK", tmp_path)
    return tmp_path


def test_check_creates_a_work_file_and_never_overwrites_it(monkeypatch, workspace, capsys):
    chapter = chapters.find_chapter("1")
    assert run_cli(monkeypatch, "check", "1") == 1
    assert "0 of 4 exercises pass" in capsys.readouterr().out

    solution = (ROOT / "solutions" / "ch01.py").read_text()
    chapter.work.write_text(solution)
    assert run_cli(monkeypatch, "check", "01") == 0
    assert "4 of 4 exercises pass" in capsys.readouterr().out
    assert chapter.work.read_text() == solution


def test_check_explains_a_crash_in_the_learners_code(monkeypatch, workspace, capsys):
    chapters.find_chapter("1").work.write_text("def make_grid(rows, cols):\n    return rows / 0\n")
    assert run_cli(monkeypatch, "check", "1") == 1
    out = capsys.readouterr().out
    assert "ZeroDivisionError" in out and "at line 2: return rows / 0" in out


def test_check_explains_a_syntax_error(monkeypatch, workspace, capsys):
    chapters.find_chapter("1").work.write_text("def make_grid(:\n")
    assert run_cli(monkeypatch, "check", "1") == 1
    assert "at line 1" in capsys.readouterr().out


def test_unknown_chapter(monkeypatch, capsys):
    assert run_cli(monkeypatch, "check", "99") == 2
    assert "There is no chapter" in capsys.readouterr().err
