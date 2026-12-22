"""Capstone B: train an image classifier on your own photos, then use it.

    uv run --group vision python capstone/image_model.py train my_photos
    uv run --group vision python capstone/image_model.py predict some_photo.jpg

Put the photos in one folder per class: my_photos/cat/1.jpg, my_photos/dog/1.jpg, and so on.
The first run downloads a ResNet-18 that was pretrained on photos (about 45 MB).
"""

import argparse
import copy
import hashlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from learn.device import pick_device

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL = Path("runs/image_model.pt")


def find_images(folder: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Return (file, class number) pairs and the class names. Skips exact copies."""
    classes = sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(classes) < 2:
        raise SystemExit(f"{folder} needs one sub-folder per class, and at least two classes.")
    found, seen = [], set()
    for number, name in enumerate(classes):
        files = [p for p in sorted((folder / name).rglob("*")) if p.suffix.lower() in SUFFIXES]
        kept = 0
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest not in seen:  # a copy in both training and test data is a leak
                seen.add(digest)
                found.append((path, number))
                kept += 1
        print(f"  {name}: {kept} images ({len(files) - kept} copies skipped)")
        if kept < 10:
            raise SystemExit(f"Class {name!r} needs at least 10 different images.")
    return found, classes


def make_backbone(pretrained: bool = True) -> nn.Module:
    """A ResNet-18 without its last layer: it turns a photo into 512 features."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Identity()
    return model.eval().requires_grad_(False).to(pick_device())


def features(backbone: nn.Module, paths: list[Path], batch_size: int = 16) -> torch.Tensor:
    """The backbone is frozen, so we run it once per image (chapter 13, exercise 4)."""
    prepare = ResNet18_Weights.DEFAULT.transforms()  # the same steps as in pretraining
    device = next(backbone.parameters()).device
    results = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                upright = ImageOps.exif_transpose(image)  # phones store the rotation separately
                batch.append(prepare(upright.convert("RGB")))
        with torch.no_grad():
            results.append(backbone(torch.stack(batch).to(device)).cpu())
    return torch.cat(results)


def split(labels: torch.Tensor) -> dict[str, torch.Tensor]:
    """About 70% training, 15% validation, 15% test, separately for each class."""
    parts = {"train": [], "val": [], "test": []}
    for c in labels.unique():
        rows = (labels == c).nonzero()[:, 0]
        rows = rows[torch.randperm(len(rows))]
        n = max(1, round(len(rows) * 0.15))
        parts["test"].append(rows[:n])
        parts["val"].append(rows[n : 2 * n])
        parts["train"].append(rows[2 * n :])
    return {name: torch.cat(rows) for name, rows in parts.items()}


def train(folder: Path, out: Path, pretrained: bool = True, seed: int = 0) -> dict:
    found, classes = find_images(folder)
    torch.manual_seed(seed)
    labels = torch.tensor([label for _, label in found])
    rows = split(labels)
    x = features(make_backbone(pretrained), [path for path, _ in found])
    mean, std = x[rows["train"]].mean(dim=0), x[rows["train"]].std(dim=0) + 1e-6
    x = (x - mean) / std

    head = nn.Linear(x.shape[1], len(classes))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.1)
    best_loss, best_state = float("inf"), copy.deepcopy(head.state_dict())
    for epoch in range(1, 101):
        for batch in rows["train"][torch.randperm(len(rows["train"]))].split(16):
            loss = F.cross_entropy(head(x[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_loss = F.cross_entropy(head(x[rows["val"]]), labels[rows["val"]]).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(head.state_dict())
        if epoch % 25 == 0:
            print(f"epoch {epoch:3d}  train loss {loss.item():.3f}  val loss {val_loss:.3f}")

    head.load_state_dict(best_state)
    test = rows["test"]
    with torch.no_grad():
        predicted = head(x[test]).argmax(dim=1)
    accuracy = (predicted == labels[test]).float().mean().item()
    baseline = labels.bincount().max().item() / len(labels)
    print(f"Test accuracy: {accuracy:.3f} on {len(test)} images")
    print(f"Always the most common class: {baseline:.3f}")
    for i, row in enumerate(test.tolist()):  # looking at mistakes teaches you the most
        if predicted[i] != labels[row]:
            print(f"  wrong: {found[row][0]} was called {classes[predicted[i]]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": best_state, "mean": mean, "std": std, "classes": classes}, out)
    print(f"Saved {out}")
    return {"accuracy": accuracy, "baseline": baseline}


def predict(path: Path, model_path: Path, pretrained: bool = True) -> tuple[str, float]:
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    head = nn.Linear(len(saved["mean"]), len(saved["classes"]))
    head.load_state_dict(saved["head"])
    x = (features(make_backbone(pretrained), [path]) - saved["mean"]) / saved["std"]
    with torch.no_grad():
        p = torch.softmax(head(x), dim=1)[0]
    return saved["classes"][p.argmax()], p.max().item()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("train")
    command.add_argument("folder", type=Path)
    command.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    command = commands.add_parser("predict")
    command.add_argument("image", type=Path)
    command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.command == "train":
        train(args.folder, args.out)
    else:
        name, probability = predict(args.image, args.model)
        print(f"{name} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
