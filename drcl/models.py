"""AlexNet and ResNet-18 backbones."""
from __future__ import annotations

import torch
import torch.nn as nn


class AlexNet5(nn.Module):
    def __init__(self, in_ch=3, track=False, dropout=True):
        super().__init__()
        bn2 = lambda c: nn.BatchNorm2d(c, track_running_stats=track)
        bn1 = lambda c: nn.BatchNorm1d(c, track_running_stats=track)
        d = (lambda p: nn.Dropout(p)) if dropout else (lambda p: nn.Identity())
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, bias=False), bn2(64), nn.ReLU(inplace=True), nn.MaxPool2d(2), d(0.2),
            nn.Conv2d(64, 128, 3, bias=False), bn2(128), nn.ReLU(inplace=True), nn.MaxPool2d(2), d(0.2),
            nn.Conv2d(128, 256, 2, bias=False), bn2(256), nn.ReLU(inplace=True), nn.MaxPool2d(2), d(0.5),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
            nn.Linear(256 * 4, 2048, bias=False), bn1(2048), nn.ReLU(inplace=True), d(0.5),
            nn.Linear(2048, 2048, bias=False), bn1(2048), nn.ReLU(inplace=True), d(0.5),
        )
        self.out_dim = 2048

    def forward(self, x):
        return self.features(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride, track):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout, track_running_stats=track)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout, track_running_stats=track)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                       nn.BatchNorm2d(cout, track_running_stats=track))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.short(x))


class ResNet18(nn.Module):
    def __init__(self, in_ch=3, width=64, low_res=True, track=False):
        super().__init__()
        w = width
        if low_res:
            stem = [nn.Conv2d(in_ch, w, 3, 1, 1, bias=False)]
        else:
            stem = [nn.Conv2d(in_ch, w, 7, 2, 3, bias=False)]
        stem += [nn.BatchNorm2d(w, track_running_stats=track), nn.ReLU(inplace=True)]
        if not low_res:
            stem.append(nn.MaxPool2d(3, 2, 1))
        self.stem = nn.Sequential(*stem)
        layers, cin = [], w
        for i, (c, s) in enumerate([(w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)]):
            layers += [BasicBlock(cin, c, s, track), BasicBlock(c, c, 1, track)]
            cin = c
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = cin

    def forward(self, x):
        return torch.flatten(self.pool(self.layers(self.stem(x))), 1)


class FrameAvg(nn.Module):
    """Average features over video frames."""

    def __init__(self, bb: nn.Module, frames: int):
        super().__init__()
        self.bb, self.frames, self.out_dim = bb, frames, bb.out_dim

    def forward(self, x):
        n, c, h, w = x.shape
        f = self.bb(x.reshape(n * self.frames, c // self.frames, h, w))
        return f.reshape(n, self.frames, -1).mean(1)


class MLP(nn.Module):
    """Small net for tests."""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.net(x)


class CLNet(nn.Module):
    """Backbone with task heads."""

    def __init__(self, backbone: nn.Module, head_sizes, bias=True):
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleList([nn.Linear(backbone.out_dim, n, bias=bias) for n in head_sizes])

    def features(self, x):
        return self.backbone(x)

    def forward(self, x, head: int = 0):
        return self.heads[head](self.backbone(x))


def build_model(args, bench) -> CLNet:
    track = args.bn_stats == "running"
    if args.arch == "alexnet":
        bb = AlexNet5(bench.in_ch, track=track, dropout=not args.no_dropout)
        bias = False
    elif args.arch == "resnet18":
        low = bench.img_size <= 64 if args.low_res_stem is None else args.low_res_stem
        bb = ResNet18(bench.in_ch, width=args.width, low_res=low, track=track)
        bias = True
    elif args.arch == "mlp":
        bb = MLP(bench.in_ch * bench.img_size ** 2)
        bias = True
    else:
        raise ValueError(args.arch)
    if args.pretrained:
        sd = torch.load(args.pretrained, map_location="cpu")
        sd = sd.get("state_dict", sd)
        missing, unexpected = bb.load_state_dict(sd, strict=False)
        print(f"loaded pretrained backbone: {len(missing)} missing, {len(unexpected)} unexpected keys")
    if getattr(bench, "frames", 1) > 1:
        bb = FrameAvg(bb, bench.frames)
    return CLNet(bb, bench.head_sizes, bias=bias)
