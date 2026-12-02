"""
Mamba-UNet family: original MambaUNet + improved MambaUNetV2.

MambaUNet (original):
  U-shaped encoder-decoder where the CNN encoder + bottleneck blocks of a
  classical U-Net are replaced by Vision-Mamba (SSM) stages, following the
  Mamba-UNet / VM-UNet / U-Mamba family of architectures.

MambaUNetV2 (improved):
  Three targeted fixes for the failure modes diagnosed in the v1 benchmark:

  1. Hybrid CNN+SSM encoder — CNN for early/high-res stages (locality-critical),
     Mamba only for deep stages (where global context actually helps and
     sequences are short enough for the scan to be efficient).

  2. 2D depthwise conv branch fused into each Mamba block — runs on the true
     2D grid in parallel with the 1D scan, restoring the local pixel-adjacency
     that the raster flatten destroys. Global context (SSM) + local context
     (DWConv) blended by a learned scalar alpha per block.

  3. Snake/boustrophedon scan ordering — every row-boundary transition now
     lands on vertically adjacent pixels instead of jumping to the far end of
     the next row.

Both models share the same decoder (Up blocks + OutConv) so the architectural
comparison is isolated to the encoder.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks import (
    DoubleConv, Up, OutConv,
    MambaStage, HybridMambaStage,
    mamba_ssm_available,
)

# Exported for use in train.py / benchmark.py
__all__ = ["MambaUNet", "MambaUNetV2", "MambaUNetV3", "MultiTaskMambaUNetV2", "MultiTaskMambaUNetV3"]


# ---------------------------------------------------------------------------
# Original MambaUNet (unchanged — kept so old checkpoints and benchmarks still work)
# ---------------------------------------------------------------------------
class MambaUNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 d_model: int = 48, depth: int = 4, d_state: int = 16,
                 expand: int = 2, force_fallback: bool = False,
                 scan_directions: int = 2):
        super().__init__()
        self.depth = depth
        self.force_fallback = force_fallback

        # channel schedule mirrors the CNN U-Net: [d_model, 2d, 4d, 8d, 16d]
        chs = [d_model * (2 ** i) for i in range(depth + 1)]

        # full-resolution stem (kept as the shallowest skip connection)
        self.stem = DoubleConv(in_channels, chs[0])

        # encoder: each stage halves H,W and doubles channels via patch-merge,
        # then runs Vision-Mamba blocks at that resolution
        self.stages = nn.ModuleList([
            MambaStage(
                in_ch=chs[i], out_ch=chs[i + 1], depth=2, d_state=d_state,
                expand=expand, downsample=True, force_fallback=force_fallback,
                scan_directions=scan_directions,
            )
            for i in range(depth)
        ])

        # decoder: identical structure to the CNN U-Net's Up blocks, so the
        # architectural difference under test is isolated to the encoder
        self.ups = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_conv = OutConv(chs[0], num_classes)

    def forward(self, x):
        skips = [self.stem(x)]
        for stage in self.stages:
            skips.append(stage(skips[-1]))

        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_conv(x)

    def backend_info(self) -> str:
        if self.force_fallback:
            return "forced pure-PyTorch fallback sequence mixer (local dev mode)"
        if mamba_ssm_available() and torch.cuda.is_available():
            return "real mamba_ssm CUDA selective-scan kernel"
        return "pure-PyTorch fallback sequence mixer (mamba_ssm not available / no CUDA)"


# ---------------------------------------------------------------------------
# MambaUNetV2 — hybrid CNN+SSM encoder with 2D-local conv branch + snake scan
# ---------------------------------------------------------------------------
class MambaUNetV2(nn.Module):
    """
    Improved Mamba-UNet addressing the three root causes identified in the v1
    benchmark (see module docstring above).

    Encoder layout for depth=4 (default):
      stem   : full resolution, CNN DoubleConv  — locality-critical, no SSM
      stage0 : ½  resolution,  CNN              — longest sequences, CNN wins here
      stage1 : ¼  resolution,  CNN              — still locality-dominant
      stage2 : ⅛  resolution,  Mamba + DWConv   — shorter seqs, global context useful
      stage3 : 1/16 resolution, Mamba + DWConv  — bottleneck, short seq, global context
    Decoder : same Up blocks as original (unchanged)

    The split point (how many leading stages are CNN vs Mamba) is controlled
    by `n_cnn_stages` (default 2). Set to 0 for all-Mamba (= enhanced v1),
    set to depth for all-CNN (ablation only).
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 d_model: int = 48, depth: int = 4, d_state: int = 16,
                 expand: int = 2, force_fallback: bool = False,
                 scan_directions: int = 2,
                 n_cnn_stages: int = 2,
                 use_local_conv: bool = True,
                 use_snake_scan: bool = True):
        super().__init__()
        self.depth = depth
        self.force_fallback = force_fallback
        self.n_cnn_stages = n_cnn_stages

        # Channel schedule: same doubling pattern as the original models
        chs = [d_model * (2 ** i) for i in range(depth + 1)]

        # Full-resolution stem — always a CNN DoubleConv (locality is paramount here)
        self.stem = DoubleConv(in_channels, chs[0])

        # Encoder: first n_cnn_stages use CNN, rest use enhanced Mamba
        self.stages = nn.ModuleList()
        for i in range(depth):
            stage_type = "cnn" if i < n_cnn_stages else "mamba"
            self.stages.append(
                HybridMambaStage(
                    in_ch=chs[i],
                    out_ch=chs[i + 1],
                    stage_type=stage_type,
                    d_state=d_state,
                    expand=expand,
                    depth=2,
                    force_fallback=force_fallback,
                    scan_directions=scan_directions,
                    use_local_conv=use_local_conv,
                    use_snake_scan=use_snake_scan,
                )
            )

        # Decoder: identical to original MambaUNet / CNN UNet — not under test
        self.ups = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_conv = OutConv(chs[0], num_classes)

    def forward(self, x):
        skips = [self.stem(x)]
        for stage in self.stages:
            skips.append(stage(skips[-1]))

        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_conv(x)

    def backend_info(self) -> str:
        if self.force_fallback:
            return "forced pure-PyTorch fallback sequence mixer (local dev mode)"
        if mamba_ssm_available() and torch.cuda.is_available():
            return "real mamba_ssm CUDA selective-scan kernel (v2: hybrid CNN+Mamba encoder)"
        return "pure-PyTorch fallback sequence mixer (mamba_ssm not available / no CUDA)"

# ---------------------------------------------------------------------------
# MultiTaskMambaUNetV2 — Multi-task extension (Segmentation + Depth) for the high FPS model
# ---------------------------------------------------------------------------
class MultiTaskMambaUNetV2(nn.Module):
    """
    Extends MambaUNetV2 for Multi-Task Learning.
    Shares the Hybrid CNN+Mamba encoder (with snake scan and local conv),
    but forks into independent decoders for Semantic Segmentation, Depth
    Estimation, and optionally Surface Normals (NYUv2).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 d_model: int = 48, depth: int = 4, d_state: int = 16,
                 expand: int = 2, force_fallback: bool = False,
                 scan_directions: int = 2,
                 n_cnn_stages: int = 2,
                 use_local_conv: bool = True,
                 use_snake_scan: bool = True,
                 num_tasks: int = 2):
        super().__init__()
        self.depth = depth
        self.force_fallback = force_fallback
        self.n_cnn_stages = n_cnn_stages
        self.num_tasks = num_tasks

        chs = [d_model * (2 ** i) for i in range(depth + 1)]

        self.stem = DoubleConv(in_channels, chs[0])

        self.stages = nn.ModuleList()
        for i in range(depth):
            stage_type = "cnn" if i < n_cnn_stages else "mamba"
            self.stages.append(
                HybridMambaStage(
                    in_ch=chs[i],
                    out_ch=chs[i + 1],
                    stage_type=stage_type,
                    d_state=d_state,
                    expand=expand,
                    depth=2,
                    force_fallback=force_fallback,
                    scan_directions=scan_directions,
                    use_local_conv=use_local_conv,
                    use_snake_scan=use_snake_scan,
                )
            )

        # Decoder 1: Segmentation
        self.ups_seg = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_seg = OutConv(chs[0], num_classes)

        # Decoder 2: Depth Estimation
        self.ups_depth = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_depth = OutConv(chs[0], 1) # depth is 1 channel

        # Decoder 3: Surface Normals (optional, for NYUv2)
        if num_tasks >= 3:
            self.ups_normals = nn.ModuleList([
                Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
            ])
            self.out_normals = OutConv(chs[0], 3)

    def forward(self, x):
        skips = [self.stem(x)]
        for stage in self.stages:
            skips.append(stage(skips[-1]))

        # Segmentation Branch
        x_seg = skips[-1]
        for i, up in enumerate(self.ups_seg):
            skip = skips[-(i + 2)]
            x_seg = up(x_seg, skip)
        out_seg = self.out_seg(x_seg)

        # Depth Branch
        x_depth = skips[-1]
        for i, up in enumerate(self.ups_depth):
            skip = skips[-(i + 2)]
            x_depth = up(x_depth, skip)
        out_depth = self.out_depth(x_depth)

        result = {"seg": out_seg, "depth": out_depth, "shared_feat": skips[-1]}

        # Normals Branch (optional)
        if self.num_tasks >= 3:
            x_nor = skips[-1]
            for i, up in enumerate(self.ups_normals):
                skip = skips[-(i + 2)]
                x_nor = up(x_nor, skip)
            result["normals"] = self.out_normals(x_nor)

        return result

    def backend_info(self) -> str:
        return "Multi-Task MambaUNetV2 (hybrid CNN+Mamba encoder, fast inference)"


# ---------------------------------------------------------------------------
# MambaUNetV3 — paper-accurate sequential Conv→SSM encoder (arXiv:2503.17540v1)
# ---------------------------------------------------------------------------
class MambaUNetV3(nn.Module):
    """
    Implements the architectural correction from arXiv:2503.17540v1:

    1. Sequential conv→SSM blocks (HybridMetaBlock): two ConvBNReLU layers
       run on the 2D feature map FIRST, conditioning the input before it is
       flattened and fed to the SSM. The SSM never sees raw high-variance
       token activations — only BN-stabilised conv features.
       This is structurally distinct from VisionMambaBlock's parallel branch.

    2. Single bi-directional scan pair (scan_directions=2, not 4): the
       paper's own ablation (B2 vs B4/B5) shows one fwd+rev pair captures
       the full benefit; extra pairs give no gain and sometimes regress.

    3. Pure-CNN decoder unchanged (paper ablation confirms replacing the
       decoder hurts; best config = SSM encoder + conventional decoder).

    Honest parameter note: HybridMetaBlock is heavier than VisionMambaBlock
    because each block carries 2× full ConvBNReLU at the stage's channel
    width. At d_model=48, depth=4 this is ~66M params vs UNet's ~29M (~2.3x).
    Report params alongside mIoU — any mIoU gain should be checked against
    "did it just get bigger?"
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 d_model: int = 48, depth: int = 4, d_state: int = 16,
                 expand: int = 2, force_fallback: bool = False,
                 n_cnn_stages: int = 0):
        super().__init__()
        self.depth = depth
        self.force_fallback = force_fallback
        self.n_cnn_stages = n_cnn_stages

        # Channel schedule: same as v1/v2
        chs = [d_model * (2 ** i) for i in range(depth + 1)]

        # Full-resolution stem (always CNN)
        self.stem = DoubleConv(in_channels, chs[0])

        # Encoder: first n_cnn_stages use CNN, rest use HybridMetaBlock
        self.stages = nn.ModuleList()
        for i in range(depth):
            stage_type = "cnn" if i < n_cnn_stages else "mamba"
            self.stages.append(
                HybridMambaStage(
                    in_ch=chs[i],
                    out_ch=chs[i + 1],
                    stage_type=stage_type,
                    d_state=d_state,
                    expand=expand,
                    depth=2,
                    force_fallback=force_fallback,
                    block_type="hybrid_meta",   # sequential conv→SSM
                    scan_directions=2,          # single bi-directional pair
                )
            )

        # Decoder: identical pure-CNN Up blocks (not under test)
        self.ups = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_conv = OutConv(chs[0], num_classes)

    def forward(self, x):
        skips = [self.stem(x)]
        for stage in self.stages:
            skips.append(stage(skips[-1]))

        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_conv(x)

    def backend_info(self) -> str:
        if self.force_fallback:
            return "forced pure-PyTorch fallback (local dev mode) | HybridMetaBlock conv->SSM encoder"
        if mamba_ssm_available() and torch.cuda.is_available():
            return "real mamba_ssm CUDA selective-scan kernel | HybridMetaBlock conv->SSM encoder (v3)"
        return "pure-PyTorch fallback | HybridMetaBlock conv->SSM encoder (v3)"


# ---------------------------------------------------------------------------
# MultiTaskMambaUNetV3 — Multi-task extension (Segmentation + Depth)
# ---------------------------------------------------------------------------
class MultiTaskMambaUNetV3(nn.Module):
    """
    Extends MambaUNetV3 for Multi-Task Learning.
    Shares the HybridMetaBlock encoder, but forks into independent
    decoders for Semantic Segmentation, Depth Estimation, and optionally
    Surface Normals (NYUv2).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 7,
                 d_model: int = 48, depth: int = 4, d_state: int = 16,
                 expand: int = 2, force_fallback: bool = False,
                 n_cnn_stages: int = 0,
                 num_tasks: int = 2):
        super().__init__()
        self.depth = depth
        self.force_fallback = force_fallback
        self.n_cnn_stages = n_cnn_stages
        self.num_tasks = num_tasks

        chs = [d_model * (2 ** i) for i in range(depth + 1)]

        self.stem = DoubleConv(in_channels, chs[0])

        self.stages = nn.ModuleList()
        for i in range(depth):
            stage_type = "cnn" if i < n_cnn_stages else "mamba"
            self.stages.append(
                HybridMambaStage(
                    in_ch=chs[i],
                    out_ch=chs[i + 1],
                    stage_type=stage_type,
                    d_state=d_state,
                    expand=expand,
                    depth=2,
                    force_fallback=force_fallback,
                    block_type="hybrid_meta",   
                    scan_directions=2,          
                )
            )

        # Decoder 1: Segmentation
        self.ups_seg = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_seg = OutConv(chs[0], num_classes)

        # Decoder 2: Depth Estimation
        self.ups_depth = nn.ModuleList([
            Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
        ])
        self.out_depth = OutConv(chs[0], 1)

        # Decoder 3: Surface Normals (optional, for NYUv2)
        if num_tasks >= 3:
            self.ups_normals = nn.ModuleList([
                Up(chs[i + 1], chs[i], chs[i], bilinear=True) for i in reversed(range(depth))
            ])
            self.out_normals = OutConv(chs[0], 3)

    def forward(self, x):
        skips = [self.stem(x)]
        for stage in self.stages:
            skips.append(stage(skips[-1]))

        # Segmentation Branch
        x_seg = skips[-1]
        for i, up in enumerate(self.ups_seg):
            skip = skips[-(i + 2)]
            x_seg = up(x_seg, skip)
        out_seg = self.out_seg(x_seg)

        # Depth Branch
        x_depth = skips[-1]
        for i, up in enumerate(self.ups_depth):
            skip = skips[-(i + 2)]
            x_depth = up(x_depth, skip)
        out_depth = self.out_depth(x_depth)

        result = {"seg": out_seg, "depth": out_depth, "shared_feat": skips[-1]}

        # Normals Branch (optional)
        if self.num_tasks >= 3:
            x_nor = skips[-1]
            for i, up in enumerate(self.ups_normals):
                skip = skips[-(i + 2)]
                x_nor = up(x_nor, skip)
            result["normals"] = self.out_normals(x_nor)

        return result

    def backend_info(self) -> str:
        return "Multi-Task " + ("forced pure-PyTorch fallback" if self.force_fallback else ("real mamba_ssm CUDA" if mamba_ssm_available() and torch.cuda.is_available() else "pure-PyTorch fallback")) + " | HybridMetaBlock (v3)"


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    x = torch.randn(2, 3, 128, 256)

    print("--- MambaUNet (v1, all-SSM) ---")
    m = MambaUNet(d_model=48, num_classes=7, force_fallback=True)
    print(f"  shape: {m(x).shape}  params: {sum(p.numel() for p in m.parameters()):,}")

    print("\n--- MambaUNetV2 (hybrid CNN+Mamba, 2D-local, snake scan) ---")
    m2 = MambaUNetV2(d_model=48, num_classes=7, force_fallback=True,
                     n_cnn_stages=2, use_local_conv=True, use_snake_scan=True)
    print(f"  shape: {m2(x).shape}  params: {sum(p.numel() for p in m2.parameters()):,}")

    print("\n--- MambaUNetV3 (sequential conv->SSM HybridMetaBlock, n_cnn_stages=2 ablation) ---")
    m3 = MambaUNetV3(d_model=48, num_classes=7, force_fallback=True, n_cnn_stages=2)
    print(f"  shape: {m3(x).shape}  params: {sum(p.numel() for p in m3.parameters()):,}")
    print(f"  Backend: {m3.backend_info()}")
    
    print("\n--- MultiTaskMambaUNetV3 ---")
    m_mt = MultiTaskMambaUNetV3(d_model=48, num_classes=7, force_fallback=True, n_cnn_stages=2)
    out = m_mt(x)
    print(f"  seg shape: {out['seg'].shape}, depth shape: {out['depth'].shape}  params: {sum(p.numel() for p in m_mt.parameters()):,}")

    print()
    print("All shapes OK!")
    assert m(x).shape == (2, 7, 128, 256)
    assert m2(x).shape == (2, 7, 128, 256)
    assert m3(x).shape == (2, 7, 128, 256)
    assert out['seg'].shape == (2, 7, 128, 256)
    assert out['depth'].shape == (2, 1, 128, 256)
