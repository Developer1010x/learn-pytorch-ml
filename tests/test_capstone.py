import importlib.util
import random

import pytest

from learn.chapters import ROOT
from learn.checker import load_module


@pytest.fixture(scope="module")
def csv_model():
    return load_module(ROOT / "capstone" / "csv_model.py", "csv_model")


def write_csv(path, rows):
    path.write_text("\n".join(",".join(map(str, row)) for row in rows) + "\n")
    return path


def test_classification_on_penguins(csv_model, tmp_path):
    out = tmp_path / "model.pt"
    source = ROOT / "data" / "penguins.csv"  # has missing values and text columns
    result = csv_model.train(source, "species", [], out)
    assert result["task"] == "classification"
    assert result["score"] > result["baseline"] + 0.3
    answers = csv_model.predict(source, out)
    truth = [row["species"] for row in csv_model.read_rows(source)]
    assert len(answers) == len(truth) == 344
    assert sum(a == t for a, t in zip(answers, truth, strict=True)) / 344 > 0.95


def test_regression_beats_the_baseline_and_uses_original_units(csv_model, tmp_path):
    out = tmp_path / "model.pt"
    source = ROOT / "data" / "penguins.csv"
    result = csv_model.train(source, "body_mass_g", ["year"], out)
    assert result["task"] == "regression"
    assert result["score"] < 0.7 * result["baseline"]  # an error, so lower is better
    assert 2000 < float(csv_model.predict(source, out)[0]) < 7000


def test_new_category_and_missing_value_in_prediction(csv_model, tmp_path):
    rng = random.Random(0)
    rows = [["id", "colour", "size", "label"]]
    for i in range(200):
        colour = rng.choice(["red", "blue"])
        rows.append([f"id-{i}", colour, rng.random(), "yes" if colour == "red" else "no"])
    out = tmp_path / "model.pt"
    csv_model.train(write_csv(tmp_path / "a.csv", rows), "label", [], out)
    new = write_csv(tmp_path / "b.csv", [["colour", "size"], ["red", ""], ["green", 0.5]])
    answers = csv_model.predict(new, out)
    assert answers[0] == "yes" and answers[1] in ("yes", "no")


def test_clear_messages_for_bad_files(csv_model, tmp_path):
    small = write_csv(tmp_path / "small.csv", [["a", "b"], [1, 2], [3, 4]])
    with pytest.raises(SystemExit, match="no column 'c'"):
        csv_model.train(small, "c", [], tmp_path / "m.pt")
    with pytest.raises(SystemExit, match="at least 30"):
        csv_model.train(small, "b", [], tmp_path / "m.pt")
    uneven = write_csv(tmp_path / "uneven.csv", [["a", "b"], [1, 2, 3]])
    with pytest.raises(SystemExit, match="more or fewer values"):
        csv_model.train(uneven, "b", [], tmp_path / "m.pt")


@pytest.mark.skipif(
    importlib.util.find_spec("torchvision") is None, reason="torchvision is not installed"
)
def test_images_without_download(tmp_path):
    """Random backbone weights: this tests the code path, not the quality."""
    from PIL import Image

    image_model = load_module(ROOT / "capstone" / "image_model.py", "image_model")
    rng = random.Random(0)
    for name, base in [("dark", 40), ("light", 200)]:
        (tmp_path / "photos" / name).mkdir(parents=True)
        for i in range(12):
            colour = tuple(base + rng.randint(-30, 30) for _ in range(3))
            Image.new("RGB", (64, 48), colour).save(tmp_path / "photos" / name / f"{i}.png")
        copy = (tmp_path / "photos" / name / "0.png").read_bytes()
        (tmp_path / "photos" / name / "copy.png").write_bytes(copy)

    found, classes = image_model.find_images(tmp_path / "photos")
    assert len(found) == 24 and classes == ["dark", "light"]  # the two copies are skipped

    image_model.torch.manual_seed(0)
    backbone = image_model.make_backbone(pretrained=False)
    image_model.make_backbone = lambda pretrained: backbone  # the same random weights twice
    out = tmp_path / "model.pt"
    result = image_model.train(tmp_path / "photos", out, pretrained=False)
    assert 0 <= result["accuracy"] <= 1
    name, probability = image_model.predict(tmp_path / "photos" / "dark" / "1.png", out, False)
    assert name in classes and 0.5 <= probability <= 1
