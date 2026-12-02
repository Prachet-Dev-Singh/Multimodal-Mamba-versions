"""Standard CNN U-Net (Ronneberger et al., 2015), depth/width configurable
so the same class can be shrunk to fit 4GB VRAM locally (base_channels=16)
or scaled up in the cloud (base_channels=64)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks import DoubleConv, Down, Up, OutConv


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 base_channels: int = 16, depth: int = 4, bilinear: bool = True):
        super().__init__()
        assert depth >= 1
        self.depth = depth

        chs = [base_channels * (2 ** i) for i in range(depth + 1)]  # e.g. [16,32,64,128,256]

        self.stem = DoubleConv(in_channels, chs[0])
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=bilinear) for i in reversed(range(depth))
        ])
        self.out_conv = OutConv(chs[0], num_classes)

    def forward(self, x):
        skips = [self.stem(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_conv(x)

class MultiTaskUNet(nn.Module):
    """UNet variant with a forked decoder for multi-task learning.
    Supports 2 tasks (seg + depth) or 3 tasks (seg + depth + normals for NYUv2)."""
    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 base_channels: int = 16, depth: int = 4, bilinear: bool = True,
                 num_tasks: int = 2):
        super().__init__()
        assert depth >= 1
        self.depth = depth
        self.num_tasks = num_tasks

        chs = [base_channels * (2 ** i) for i in range(depth + 1)]  

        self.stem = DoubleConv(in_channels, chs[0])
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(depth)])

        # Shared decoder (used when num_tasks == 2 for backward compat)
        self.ups = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=bilinear) for i in reversed(range(depth))
        ])
        
        # Forked prediction heads
        self.out_seg = OutConv(chs[0], num_classes)
        self.out_depth = OutConv(chs[0], 1)

        # Optional 3rd task: surface normals (3 channels)
        if num_tasks >= 3:
            self.ups_normals = nn.ModuleList([
                Up(chs[i + 1], chs[i], chs[i], bilinear=bilinear) for i in reversed(range(depth))
            ])
            self.out_normals = OutConv(chs[0], 3)

    def forward(self, x):
        skips = [self.stem(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        shared_feat = skips[-1]

        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        result = {
            "seg": self.out_seg(x),
            "depth": self.out_depth(x),
            "shared_feat": shared_feat,
        }

        if self.num_tasks >= 3:
            x_nor = skips[-1]
            for i, up in enumerate(self.ups_normals):
                skip = skips[-(i + 2)]
                x_nor = up(x_nor, skip)
            result["normals"] = self.out_normals(x_nor)

        return result


if __name__ == "__main__":
    m = UNet(base_channels=16, num_classes=7)
    x = torch.randn(2, 3, 128, 256)
    y = m(x)
    print("UNet output shape:", y.shape)  # expect (2, 7, 128, 256)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Params: {n_params:,}")
