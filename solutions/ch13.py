"""Solutions for chapter 13."""

import torch
from torch import nn


def freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False
    module.eval()


def replace_head(model: nn.Module, classes: int) -> None:
    old = model.head
    model.head = nn.Linear(old.in_features, classes, device=old.weight.device)


def parameter_groups(model: nn.Module, backbone_lr: float, head_lr: float) -> list[dict]:
    return [
        {"params": [p for p in part.parameters() if p.requires_grad], "lr": lr}
        for part, lr in [(model.backbone, backbone_lr), (model.head, head_lr)]
    ]


def cache_features(backbone: nn.Module, images: torch.Tensor, batch_size: int) -> torch.Tensor:
    backbone.eval()
    with torch.no_grad():
        return torch.cat([backbone(batch) for batch in images.split(batch_size)])
