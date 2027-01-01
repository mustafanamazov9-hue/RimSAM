"""Learned heads operating on frozen MobileSAM TinyViT embeddings."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvGN(nn.Sequential):
    def __init__(self, a, b, k=3, d=1):
        super().__init__(nn.Conv2d(a, b, k, padding=(k//2)*d, dilation=d, bias=False),
                         nn.GroupNorm(4, b), nn.SiLU(inplace=True))


class WheelSemanticHead(nn.Module):
    """Three independent channels: whole-wheel, other body, bumper."""
    def __init__(self):
        super().__init__()
        self.proj = ConvGN(256, 48, 1)
        self.context = nn.Sequential(ConvGN(48, 48, 3), ConvGN(48, 48, 3, 2))
        self.up1 = ConvGN(48, 32)
        self.up2 = ConvGN(32, 16)
        self.out = nn.Conv2d(16, 3, 1)

    def forward(self, x):
        e = self.proj(x)
        e = e + self.context(e)
        e = self.up1(F.interpolate(e, scale_factor=2, mode="bilinear", align_corners=False))
        e = self.up2(F.interpolate(e, scale_factor=2, mode="bilinear", align_corners=False))
        return self.out(e)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(min(8,b), b), nn.GELU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(min(8,b), b), nn.GELU())

    def forward(self, x):
        return self.net(x)


class RimSemantic(nn.Module):
    """Independent whole-wheel and metal-rim replacement-envelope channels."""
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(256, 64, 1, bias=False),
                                    nn.GroupNorm(8, 64), nn.GELU(), nn.Dropout2d(.06))
        self.a = Block(64, 64)
        self.b = Block(64, 32)
        self.c = Block(32, 16)
        self.out = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        a = self.reduce(x)
        a = self.a(a) + a
        b = self.b(F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False))
        c = self.c(F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False))
        return self.out(c)
