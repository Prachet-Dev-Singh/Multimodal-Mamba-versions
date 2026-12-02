"""
Shared building blocks for both architectures.

Contains:
  - ConvBNReLU / DoubleConv / Down / Up : standard CNN U-Net blocks
  - VisionMambaBlock : VMamba/Mamba-UNet style block (v1 / v2).
      v2 kwargs: use_local_conv, use_snake_scan — parallel depthwise conv
      branch + boustrophedon scan ordering. Used by MambaUNet v1/v2.
  - HybridMetaBlock : paper-accurate sequential conv→SSM block (v3).
      Two ConvBNReLU layers run first; only their lower-variance output is
      flattened and fed to the SSM. A single outer residual wraps the whole
      unit (identity + out), distinct from VisionMambaBlock's inner residual.
      Implements: arXiv:2503.17540v1 mechanism.
  - MambaStage : stack of either VisionMambaBlock or HybridMetaBlock,
      dispatched via block_type kwarg ("vsm" | "hybrid_meta").
  - HybridMambaStage : CNN or enhanced-Mamba per stage (used by MambaUNetV2).

Dependency strategy (see README section 4):
  We try `import mamba_ssm`. If it's importable AND a CUDA device is
  present AND the config doesn't force the fallback, we use the real
  selective-scan CUDA kernel (`mamba_ssm.Mamba`). Otherwise we transparently
  swap in `_FallbackSSM`, a pure-PyTorch bidirectional GRU-based sequence
  mixer with a *matching input/output signature* (B, L, C) -> (B, L, C), so
  the surrounding VisionMambaBlock code never needs to know which backend
  is active. This lets you develop/debug the full Mamba-UNet architecture
  on a 4GB laptop with no CUDA compilation, then swap to real kernels in
  the cloud purely by config flag.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Try to import the real mamba_ssm CUDA kernel.
# We import directly from mamba_ssm.modules.mamba_simple to avoid pulling in
# mixer_seq_simple which has an unnecessary dependency on transformers.generation.
# ---------------------------------------------------------------------------
try:
    from mamba_ssm.modules.mamba_simple import Mamba as _RealMamba
    _MAMBA_SSM_AVAILABLE = True
except Exception:
    try:
        from mamba_ssm import Mamba as _RealMamba
        _MAMBA_SSM_AVAILABLE = True
    except Exception:
        _RealMamba = None
        _MAMBA_SSM_AVAILABLE = False


def mamba_ssm_available() -> bool:
    return _MAMBA_SSM_AVAILABLE


# ---------------------------------------------------------------------------
# CNN blocks (used by the classical U-Net, and by the Mamba-UNet's stem /
# patch-embed / final upsampling head so both models share identical I/O
# shapes and a fair parameter budget comparison).
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DoubleConv(nn.Module):
    """(Conv -> BN -> ReLU) x2, the standard U-Net encoder/decoder unit."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int | None = None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.net = nn.Sequential(
            ConvBNReLU(in_ch, mid_ch),
            ConvBNReLU(mid_ch, out_ch),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """Downscale by 2 (maxpool) then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """Upscale by 2 (bilinear + conv) then concat skip then DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.reduce = nn.Conv2d(in_ch, in_ch // 2, kernel_size=1)
            up_out_ch = in_ch // 2
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.reduce = nn.Identity()
            up_out_ch = in_ch // 2
        self.conv = DoubleConv(up_out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = self.reduce(x)
        # pad if odd input sizes caused a 1px mismatch
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        if diff_h != 0 or diff_w != 0:
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------------------------------------------------------
# Sequence mixers
# ---------------------------------------------------------------------------
class _FallbackSSM(nn.Module):
    """
    Pure-PyTorch, low-memory stand-in for mamba_ssm.Mamba with the SAME
    (B, L, C) -> (B, L, C) signature. Mirrors Mamba's own internal recipe
    (input projection -> short causal depthwise conv for local context ->
    SiLU gating -> output projection) but omits the actual selective-scan
    recurrence, since a naive RNN-based scan (e.g. nn.GRU) keeps a full
    backprop-through-time graph over L up to ~8k tokens and was measured
    to blow past 3.5GB RAM/VRAM on a single batch=2 forward+backward here
    — unworkable for a 4GB laptop. This depthwise-conv mixer is O(L) memory
    and fast, giving local-context mixing + gating so the surrounding
    U-shaped architecture, training loop, and shapes are fully exercised
    on a laptop. It is NOT a numerical reproduction of the S6 recurrence —
    only the real `mamba_ssm.Mamba` kernel (used automatically in the
    cloud) captures genuine long-range selective-scan dynamics.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 d_conv: int = 4, **_ignored):
        super().__init__()
        hidden = d_model * expand
        self.in_proj = nn.Linear(d_model, hidden)
        self.gate_proj = nn.Linear(d_model, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=d_conv, groups=hidden,
                               padding=d_conv - 1)  # causal: pad left via slicing below
        self.d_conv = d_conv
        self.out_proj = nn.Linear(hidden, d_model)
        self.act = nn.SiLU()

    def forward(self, x):  # x: (B, L, C)
        gate = self.act(self.gate_proj(x))
        h = self.in_proj(x).transpose(1, 2)          # (B, hidden, L)
        h = self.conv(h)[:, :, : x.shape[1]]          # causal crop
        h = h.transpose(1, 2)                          # (B, L, hidden)
        h = self.act(h) * gate
        return self.out_proj(h)


def _make_ssm(d_model: int, d_state: int, expand: int, force_fallback: bool = False):
    use_real = _MAMBA_SSM_AVAILABLE and torch.cuda.is_available() and not force_fallback
    if use_real:
        return _RealMamba(d_model=d_model, d_state=d_state, d_conv=4, expand=expand), True
    return _FallbackSSM(d_model=d_model, d_state=d_state, expand=expand), False


# ---------------------------------------------------------------------------
# v2: Snake/boustrophedon scan helpers
# ---------------------------------------------------------------------------
def _snake_flatten(x: torch.Tensor) -> torch.Tensor:
    """
    Flatten a (B, C, H, W) feature map into (B, L, C) using a boustrophedon
    (snake) row ordering: even rows left→right, odd rows right→left.

    This ensures every row-boundary transition lands on vertically adjacent
    pixels instead of jumping from (row i, col W-1) to (row i+1, col 0),
    which are spatially far apart in plain raster order.

    Zero extra parameters — just a smarter token ordering.
    """
    b, c, h, w = x.shape
    # x: (B, C, H, W) -> (B, H, W, C)
    x_hwc = x.permute(0, 2, 3, 1)
    # Reverse odd rows in-place equivalent using indexing
    rows = []
    for i in range(h):
        row = x_hwc[:, i, :, :]  # (B, W, C)
        if i % 2 == 1:
            row = row.flip(1)    # reverse the width dimension
        rows.append(row)
    # Stack back: (B, H, W, C) -> (B, H*W, C)
    seq = torch.stack(rows, dim=1).flatten(1, 2)  # (B, L, C)
    return seq


def _snake_unflatten(seq: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """
    Inverse of _snake_flatten: (B, L, C) -> (B, C, H, W).
    Un-reverses odd rows to restore spatial order.
    """
    b, l, c = seq.shape
    assert l == h * w
    # Reshape to (B, H, W, C)
    x_hwc = seq.reshape(b, h, w, c)
    rows = []
    for i in range(h):
        row = x_hwc[:, i, :, :]  # (B, W, C)
        if i % 2 == 1:
            row = row.flip(1)
        rows.append(row)
    x_hwc_restored = torch.stack(rows, dim=1)   # (B, H, W, C)
    return x_hwc_restored.permute(0, 3, 1, 2)   # (B, C, H, W)


# ---------------------------------------------------------------------------
# v2: 2D Depthwise Conv branch (local-context parallel arm in VisionMambaBlock)
# ---------------------------------------------------------------------------
class _DepthwiseConvBranch(nn.Module):
    """
    A lightweight 2D depthwise conv branch that operates on the original
    (B, C, H, W) feature map in parallel with the 1D SSM scan.

    Architecture:  DWConv2d(3x3, groups=C) -> BN -> SiLU
    Parameter cost: C*9 (weights) + C (BN) ≈ 10*C extra per block — tiny.

    By running on the true 2D grid this branch retains exact pixel-adjacency
    that the 1D raster/snake flatten necessarily loses, giving the block a
    genuine local 2D receptive field alongside the SSM's global context.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.dw_conv = nn.Conv2d(
            channels, channels,
            kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, C, H, W)"""
        return self.act(self.bn(self.dw_conv(x)))


# ---------------------------------------------------------------------------
# VisionMambaBlock — original + v2 options unified
# ---------------------------------------------------------------------------
class VisionMambaBlock(nn.Module):
    """
    2D feature map -> N 1D scan directions -> SSM mixer -> merge -> MLP,
    with pre-LayerNorm residual connections (VMamba/Mamba-UNet style "VSS
    block"). Operates in channels-last sequence form internally.

    scan_directions=2 (default, cheaper — recommended for the 4GB laptop):
      1. row-major forward:  flatten (H, W) -> L, left-to-right, top-to-bottom
      2. row-major reversed: the same sequence reversed, letting the SSM
         also gather right-to-left / bottom-to-top context since S6/GRU-
         style scans are inherently causal (one direction only).

    scan_directions=4 (closer to the VMamba paper's SS2D, ~2x the compute
    and SSM parameters of the 2-direction mode):
      adds the same forward/reversed pair scanned column-major instead of
      row-major (transpose H<->W before flattening), so every token
      eventually sees context approaching from all four cardinal sweeps.

    All directional outputs are averaged, restoring an (approximately)
    globally-informed receptive field per token in O(L) instead of O(L^2)
    like self-attention.

    v2 kwargs (both default False for full backwards-compatibility):
      use_local_conv : bool
          If True, adds a parallel 2D depthwise conv branch. Its output is
          fused with the SSM output via a learned scalar alpha (initialised
          0.5), so the block learns to blend global SSM context with local
          2D spatial context. This is the primary fix for the 1D-flatten
          adjacency problem.
      use_snake_scan : bool
          If True, uses boustrophedon (snake) row ordering instead of plain
          raster, making every row-boundary transition spatially adjacent.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 mlp_ratio: float = 4.0, force_fallback: bool = False,
                 scan_directions: int = 2,
                 use_local_conv: bool = False,
                 use_snake_scan: bool = False):
        super().__init__()
        assert scan_directions in (2, 4), "scan_directions must be 2 or 4"
        self.scan_directions = scan_directions
        self.use_snake_scan = use_snake_scan
        self.use_local_conv = use_local_conv

        self.norm1_row = nn.LayerNorm(d_model)
        self.ssm_row_fwd, used_a = _make_ssm(d_model, d_state, expand, force_fallback)
        self.ssm_row_bwd, used_b = _make_ssm(d_model, d_state, expand, force_fallback)
        used_flags = [used_a, used_b]
        if scan_directions == 4:
            self.norm1_col = nn.LayerNorm(d_model)
            self.ssm_col_fwd, used_c = _make_ssm(d_model, d_state, expand, force_fallback)
            self.ssm_col_bwd, used_d = _make_ssm(d_model, d_state, expand, force_fallback)
            used_flags += [used_c, used_d]
        self.using_real_kernel = all(used_flags)

        # --- v2: local 2D conv branch ---
        if use_local_conv:
            self.local_conv = _DepthwiseConvBranch(d_model)
            # Learnable fusion scalar: alpha * ssm_out + (1-alpha) * conv_out
            # Initialised to 0.5 so both branches start with equal weight.
            self.alpha = nn.Parameter(torch.tensor(0.5))

        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x):  # x: (B, C, H, W)
        b, c, h, w = x.shape

        # --- SSM branch ---
        if self.use_snake_scan:
            seq_row = _snake_flatten(x)          # (B, L, C), snake order
        else:
            seq_row = x.flatten(2).transpose(1, 2)  # (B, L, C), raster order

        residual = seq_row
        y_row = self.norm1_row(seq_row)

        row_fwd = self.ssm_row_fwd(y_row)
        row_bwd = torch.flip(self.ssm_row_bwd(torch.flip(y_row, dims=[1])), dims=[1])
        outs = [row_fwd, row_bwd]

        if self.scan_directions == 4:
            # column-major: transpose H<->W, flatten, run through separate SSMs,
            # then transpose the result back to row-major order before merging
            y_col = x.transpose(2, 3).flatten(2).transpose(1, 2)  # (B, L, C), column-major
            y_col = self.norm1_col(y_col)  # independent LayerNorm for column direction
            col_fwd = self.ssm_col_fwd(y_col)
            col_bwd = torch.flip(self.ssm_col_bwd(torch.flip(y_col, dims=[1])), dims=[1])
            # un-transpose column-major outputs back to row-major token order
            col_fwd = col_fwd.transpose(1, 2).reshape(b, c, w, h).transpose(2, 3).flatten(2).transpose(1, 2)
            col_bwd = col_bwd.transpose(1, 2).reshape(b, c, w, h).transpose(2, 3).flatten(2).transpose(1, 2)
            outs += [col_fwd, col_bwd]

        ssm_out = torch.stack(outs, dim=0).mean(dim=0)  # (B, L, C)

        # --- v2: parallel 2D local conv branch ---
        if self.use_local_conv:
            conv_out = self.local_conv(x)                # (B, C, H, W)
            # Flatten to match SSM sequence order
            if self.use_snake_scan:
                conv_seq = _snake_flatten(conv_out)
            else:
                conv_seq = conv_out.flatten(2).transpose(1, 2)
            
            alpha = self.alpha.clamp(0.0, 1.0)
            ssm_out = alpha * ssm_out + (1.0 - alpha) * conv_seq

        seq = residual + ssm_out
        seq = seq + self.mlp(self.norm2(seq))

        # Reconstruct 2D map from sequence (undo snake if needed)
        if self.use_snake_scan:
            out_2d = _snake_unflatten(seq, h, w)  # (B, C, H, W)
        else:
            out_2d = seq.transpose(1, 2).reshape(b, c, h, w)

        return out_2d


# ---------------------------------------------------------------------------
# v3: HybridMetaBlock — sequential conv → SSM design from arXiv:2503.17540v1
# ---------------------------------------------------------------------------
class HybridMetaBlock(nn.Module):
    """
    Paper-accurate implementation of the sequential Conv→SSM meta-block.

    Structural difference from VisionMambaBlock (v1/v2):
      - v1/v2: SSM runs on raw block input (high variance), conv is either
        absent (v1) or a parallel branch blended in afterwards (v2).
      - HybridMetaBlock: two full ConvBNReLU layers run FIRST; only their
        output (lower variance, residual-conditioned) is flattened into
        a sequence and fed to the SSM. The SSM never sees the raw input.
      - A single outer residual: out = x_in + f(x_in)  where f = Conv→SSM→MLP.
        This is structurally different from VisionMambaBlock's inner residual
        (which wraps only the SSM output, not the conv pre-processing).

    Why this matters (from the paper's analysis):
      Running SSM on conv-conditioned features provides variance reduction —
      the SSM receives features whose statistics are stabilised by BN, reducing
      the sensitivity of the S6 selective-scan to token-level activation scale.
      This cannot be achieved by a parallel branch, only a serial pre-processing.

    Scan config: single bi-directional pair (forward + exact reverse, i.e.
      scan_directions=2). The paper's ablation (B2 vs B4/B5) shows adding
      more scan-direction pairs gives no further gain and sometimes regresses.

    Parameter note: each block now carries 2× ConvBNReLU at the stage's full
    channel width, so total params are higher than the equivalent VisionMambaBlock
    stage. Report params alongside mIoU when comparing.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 mlp_ratio: float = 4.0, force_fallback: bool = False):
        super().__init__()
        # --- Sequential 2D conv pre-processor ---
        # Two ConvBNReLU layers that run on the (B, C, H, W) feature map first,
        # conditioning the input before it is ever seen by the SSM.
        self.conv_pre = nn.Sequential(
            ConvBNReLU(d_model, d_model),
            ConvBNReLU(d_model, d_model),
        )

        # --- Bi-directional SSM (single pair: fwd + rev) ---
        # Pre-LayerNorm applied to the flattened conv output.
        self.norm_ssm = nn.LayerNorm(d_model)
        self.ssm_fwd, used_a = _make_ssm(d_model, d_state, expand, force_fallback)
        self.ssm_bwd, used_b = _make_ssm(d_model, d_state, expand, force_fallback)
        self.using_real_kernel = used_a and used_b

        # --- MLP head ---
        self.norm_mlp = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, H, W)
        b, c, h, w = x.shape

        # 1. Conv pre-processing on the 2D grid
        conv_out = self.conv_pre(x)                              # (B, C, H, W)

        # 2. Flatten conv output into a sequence for the SSM
        seq = conv_out.flatten(2).transpose(1, 2)               # (B, L, C)

        # 3. Bi-directional SSM scan (forward + reverse, then averaged)
        normed = self.norm_ssm(seq)
        fwd = self.ssm_fwd(normed)
        bwd = torch.flip(self.ssm_bwd(torch.flip(normed, dims=[1])), dims=[1])
        ssm_out = (fwd + bwd) * 0.5                             # (B, L, C)

        # 4. MLP
        seq = ssm_out + self.mlp(self.norm_mlp(ssm_out))        # (B, L, C)

        # 5. Unflatten back to 2D
        inner = seq.transpose(1, 2).reshape(b, c, h, w)         # (B, C, H, W)

        # 6. Single outer residual: wraps the entire conv→SSM→MLP unit
        return x + inner


# ---------------------------------------------------------------------------
# MambaStage — supports both VisionMambaBlock (vsm) and HybridMetaBlock (hybrid_meta)
# ---------------------------------------------------------------------------
class MambaStage(nn.Module):
    """
    A stack of Mamba-family blocks operating at a fixed spatial resolution,
    preceded by a strided-conv patch-merge to halve resolution and double
    channels (mirrors a CNN "Down" stage).

    block_type:
      "vsm"         — VisionMambaBlock (v1 / v2 mode depending on use_local_conv
                      / use_snake_scan kwargs). Default for MambaUNet / V2.
      "hybrid_meta" — HybridMetaBlock (v3). Sequential conv→SSM; scan_directions
                      is ignored (always bi-directional pair only).
    """

    def __init__(self, in_ch: int, out_ch: int, depth: int, d_state: int,
                 expand: int, downsample: bool = True, force_fallback: bool = False,
                 scan_directions: int = 2, block_type: str = "vsm",
                 use_local_conv: bool = False, use_snake_scan: bool = False):
        super().__init__()
        assert block_type in ("vsm", "hybrid_meta"), \
            f"block_type must be 'vsm' or 'hybrid_meta', got {block_type!r}"
        self.block_type = block_type
        if downsample:
            self.patch_merge = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2)
        else:
            self.patch_merge = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

        if block_type == "vsm":
            self.blocks = nn.ModuleList([
                VisionMambaBlock(
                    out_ch, d_state=d_state, expand=expand,
                    force_fallback=force_fallback, scan_directions=scan_directions,
                    use_local_conv=use_local_conv, use_snake_scan=use_snake_scan,
                )
                for _ in range(depth)
            ])
        else:  # hybrid_meta
            self.blocks = nn.ModuleList([
                HybridMetaBlock(
                    out_ch, d_state=d_state, expand=expand,
                    force_fallback=force_fallback,
                )
                for _ in range(depth)
            ])

    def forward(self, x):
        x = self.patch_merge(x)
        for blk in self.blocks:
            x = blk(x)
        return x


# ---------------------------------------------------------------------------
# v2: HybridMambaStage — CNN or enhanced-Mamba per stage (used by MambaUNetV2)
# ---------------------------------------------------------------------------
class HybridMambaStage(nn.Module):
    """
    A single encoder stage that is either a pure CNN (DoubleConv) or an
    enhanced Mamba stage (VisionMambaBlock with use_local_conv + use_snake_scan).

    Choosing stage_type="cnn" for early/high-resolution stages and
    stage_type="mamba" for deeper/global stages addresses the core
    capacity-misallocation problem: each architecture is applied where its
    inductive bias actually helps.

    Both types always include a spatial downsampling step (stride-2 conv or
    MaxPool + DoubleConv) to match the U-Net's encoder resolution schedule.
    """

    def __init__(self, in_ch: int, out_ch: int,
                 stage_type: str,          # "cnn" or "mamba"
                 d_state: int = 16,
                 expand: int = 2,
                 depth: int = 2,
                 force_fallback: bool = False,
                 scan_directions: int = 2,
                 block_type: str = "vsm",  # "vsm" or "hybrid_meta"
                 use_local_conv: bool = True,
                 use_snake_scan: bool = True):
        super().__init__()
        assert stage_type in ("cnn", "mamba"), f"stage_type must be 'cnn' or 'mamba', got {stage_type!r}"
        self.stage_type = stage_type

        if stage_type == "cnn":
            # MaxPool + DoubleConv — identical to the baseline UNet Down block
            self.stage = nn.Sequential(
                nn.MaxPool2d(2),
                DoubleConv(in_ch, out_ch),
            )
        else:
            # Delegate to MambaStage which already handles patch-merge + block_type dispatch
            self.stage = MambaStage(
                in_ch=in_ch,
                out_ch=out_ch,
                depth=depth,
                d_state=d_state,
                expand=expand,
                downsample=True,
                force_fallback=force_fallback,
                scan_directions=scan_directions,
                block_type=block_type,
                use_local_conv=use_local_conv,
                use_snake_scan=use_snake_scan,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage(x)
