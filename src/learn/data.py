"""Load the three small datasets that are bundled in data/.

Sources and licences are recorded in data/README.md.
"""

import csv
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parents[2] / "data"

NUMERIC = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")


def load_penguins() -> list[dict]:
    """Return one dict per penguin, without the 11 rows that have a missing value."""
    with open(DATA / "penguins.csv", newline="") as f:
        rows = [row for row in csv.DictReader(f) if "NA" not in row.values()]
    for row in rows:
        for name in NUMERIC:
            row[name] = float(row[name])
    return rows


def load_digits() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return train images, train labels, test images, test labels.

    Images are float32 in the range 0 to 1 with shape (count, 8, 8). The test
    digits were written by different people from the training digits.
    """
    with np.load(DATA / "digits.npz", allow_pickle=False) as z:
        arrays = {name: torch.from_numpy(z[name]) for name in z.files}
    return (
        arrays["train_images"].float() / 16,
        arrays["train_labels"],
        arrays["test_images"].float() / 16,
        arrays["test_labels"],
    )


def load_sentences() -> list[tuple[str, int]]:
    """Return (sentence, label) pairs. Label 0 is Jane Austen, 1 is Arthur Conan Doyle."""
    lines = (DATA / "authors.tsv").read_text(encoding="utf-8").splitlines()[1:]
    pairs = [line.split("\t") for line in lines]
    return [(sentence, int(author == "doyle")) for author, sentence in pairs]
