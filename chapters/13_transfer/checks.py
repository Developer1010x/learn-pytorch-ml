import torch
from torch import nn

from learn.checker import check, close, same


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.ReLU())
        self.head = nn.Linear(6, 10)

    def forward(self, x):
        return self.head(self.backbone(x))


@check(
    "Exercise 1: freeze",
    "Two things: p.requires_grad = False for every parameter, and module.eval().",
)
def frozen(work):
    model = Tiny()
    work.freeze(model.backbone)
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise AssertionError("Some backbone parameters still need gradients.")
    if not all(p.requires_grad for p in model.head.parameters()):
        raise AssertionError("The head was frozen too.")
    norm = model.backbone[1]
    before = norm.running_mean.clone()
    model.backbone(torch.randn(8, 4) + 5)
    if not torch.equal(before, norm.running_mean):
        raise AssertionError("The BatchNorm running mean still changes. Is it in eval mode?")


@check(
    "Exercise 2: replace_head",
    "model.head.in_features tells you the number of inputs.",
    "nn.Linear(..., device=model.head.weight.device) creates it on the right device.",
)
def head(work):
    model = Tiny()
    old = model.head
    work.replace_head(model, 3)
    if model.head is old:
        raise AssertionError("model.head is still the old layer.")
    same(tuple(model(torch.randn(2, 4)).shape), (2, 3), "the output shape")
    model = Tiny().to("meta")  # a device without real memory, good for tests
    work.replace_head(model, 3)
    same(model.head.weight.device.type, "meta", "the device of the new head")


@check(
    "Exercise 3: parameter_groups",
    'The format is [{"params": [...], "lr": ...}, {"params": [...], "lr": ...}].',
    "[p for p in model.backbone.parameters() if p.requires_grad]",
)
def groups(work):
    model = Tiny()
    model.backbone[0].weight.requires_grad = False
    out = work.parameter_groups(model, 0.001, 0.1)
    same([len(g["params"]) for g in out], [3, 2], "the number of parameters per group")
    same([g["lr"] for g in out], [0.001, 0.1], "the learning rates")
    if out[1]["params"][0] is not model.head.weight:
        raise AssertionError("The second group should hold the head's parameters.")
    torch.optim.Adam(out)


@check(
    "Exercise 4: cache_features",
    "images.split(batch_size) gives the batches. torch.cat joins the results.",
    "Remember backbone.eval() and torch.no_grad().",
)
def features(work):
    torch.manual_seed(0)
    backbone = Tiny().backbone
    images = torch.randn(10, 4)
    expected = backbone.eval()(images).detach()
    sizes = []
    backbone.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
    backbone.train()
    out = work.cache_features(backbone, images, 4)
    close(out, expected, "cache_features(backbone, images, 4)")
    same(sizes, [4, 4, 2], "the batch sizes that reached the backbone")
    if out.requires_grad:
        raise AssertionError("The features still record gradients.")
