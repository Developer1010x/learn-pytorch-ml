import os

# Set before torch is imported: one CPU thread, and no GPU, for repeatable numbers.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LEARN_DEVICE"] = "cpu"

import pytest
import torch

from learn.chapters import all_chapters

torch.set_num_threads(1)


def chapter_params():
    """One test parameter per chapter. A chapter whose package is missing is skipped."""
    params = []
    for chapter in all_chapters():
        missing = chapter.missing_package
        marks = [pytest.mark.skip(reason=f"{missing} is not installed")] if missing else []
        params.append(pytest.param(chapter, id=chapter.folder.name, marks=marks))
    return params


def pytest_generate_tests(metafunc):
    if "chapter" in metafunc.fixturenames:
        metafunc.parametrize("chapter", chapter_params())
