"""Rebuild the bundled files in data/ from their original sources.

You do not need this to take the course: the results are already in data/. The
script exists so that anyone can check where the numbers came from.

    uv run python scripts/fetch_data.py            download, verify, rebuild, compare
    uv run python scripts/fetch_data.py --write    the same, then replace the bundled files

Downloads are treated as untrusted: each is checked against a SHA-256 checksum
before it is opened, and nothing inside it is executed.
"""

import argparse
import hashlib
import io
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"

SOURCES = {
    "penguins": (
        "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv",
        "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
    ),
    "digits": (
        "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
    ),
    "austen": (
        "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883",
    ),
    "doyle": (
        "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
        "922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0",
    ),
}
MAX_BYTES = 5_000_000
SENTENCES_PER_AUTHOR = 2000


def download(name: str) -> bytes:
    """Return the verified bytes for one source, using data/raw/<name>/ as a cache."""
    url, expected = SOURCES[name]
    cached = DATA / "raw" / name / "download"
    if cached.exists():
        content = cached.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise ValueError(f"{name}: download is larger than {MAX_BYTES} bytes")
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{name}: checksum mismatch.\n  expected {expected}\n  got      {actual}\n"
            "The source may have published a new edition. The bundled copy still works."
        )
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(content)
    return content


def build_digits(archive: bytes) -> dict[str, np.ndarray]:
    """Each row of the source is 64 pixel values (0 to 16) followed by the digit."""
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for split, member in [("train", "optdigits.tra"), ("test", "optdigits.tes")]:
            text = z.read(member).decode("ascii")
            rows = np.array([[int(v) for v in line.split(",")] for line in text.split()])
            arrays[f"{split}_images"] = rows[:, :64].reshape(-1, 8, 8).astype(np.uint8)
            arrays[f"{split}_labels"] = rows[:, 64].astype(np.int64)
    return arrays


def sentences(raw: bytes, first_words: str) -> list[str]:
    """Split a Project Gutenberg text into plain sentences of 6 to 30 words."""
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    text = text[text.index(first_words) : text.index("*** END OF THE PROJECT GUTENBERG")]
    text = re.sub(r"\[Illustration.*?\]", " ", text, flags=re.DOTALL)
    text = re.sub(r"(?m)^[^a-z]*$", " ", text)  # headings: lines with no lower-case letter
    text = re.sub(r"\s+", " ", text.replace("_", ""))
    # Protect "Mr." and friends so that they do not end a sentence.
    text = re.sub(r"\b(Mr|Mrs|Dr|St)\.", r"\1", text)
    found = []
    for piece in re.split(r"(?<=[.!?])[”’\"']*\s+", text):
        piece = piece.strip(" “”‘’\"'")
        if 6 <= len(piece.split()) <= 30 and "[" not in piece and "]" not in piece:
            found.append(piece)
    return list(dict.fromkeys(found))  # drop repeats, keep order


def build_authors(austen: bytes, doyle: bytes) -> str:
    rng = random.Random(0)
    rows = []
    for name, raw, start in [
        ("austen", austen, "It is a truth universally acknowledged"),
        ("doyle", doyle, "To Sherlock Holmes she is always"),
    ]:
        rows += [f"{name}\t{s}" for s in rng.sample(sentences(raw, start), SENTENCES_PER_AUTHOR)]
    rng.shuffle(rows)
    return "author\tsentence\n" + "\n".join(rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="replace the bundled files")
    args = parser.parse_args()

    raw = {name: download(name) for name in SOURCES}
    penguins = raw["penguins"]
    digits = build_digits(raw["digits"])
    authors = build_authors(raw["austen"], raw["doyle"])

    if args.write:
        (DATA / "penguins.csv").write_bytes(penguins)
        np.savez_compressed(DATA / "digits.npz", **digits)
        (DATA / "authors.tsv").write_text(authors, encoding="utf-8")

    with np.load(DATA / "digits.npz", allow_pickle=False) as bundled:
        same_digits = all(np.array_equal(bundled[k], v) for k, v in digits.items())
    results = {
        "penguins.csv": (DATA / "penguins.csv").read_bytes() == penguins,
        "digits.npz": same_digits,
        "authors.tsv": (DATA / "authors.tsv").read_text(encoding="utf-8") == authors,
    }
    for name, same in results.items():
        print(f"{name:14s} {'matches the source' if same else 'DIFFERS from the source'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
