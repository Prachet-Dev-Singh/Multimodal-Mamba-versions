"""mIoU (via running confusion matrix), parameter counting, and inference
FPS benchmarking — used by both train.py (per-epoch val mIoU) and
benchmark.py (final CNN-vs-Mamba comparison table)."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class ConfusionMatrixMetric:
    """Accumulates a running confusion matrix across batches/epochs and
    derives per-class IoU + mean IoU on demand. ignore_index pixels are
    excluded before accumulation."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """preds, targets: (B, H, W) integer class ids (preds = argmax of logits)."""
        preds = preds.detach().cpu().numpy().flatten()
        targets = targets.detach().cpu().numpy().flatten()

        valid = targets != self.ignore_index
        preds = preds[valid]
        targets = targets[valid]

        # also guard against any stray out-of-range predicted ids
        valid_range = (preds >= 0) & (preds < self.num_classes)
        preds = preds[valid_range]
        targets = targets[valid_range]

        idx = targets * self.num_classes + preds
        binc = np.bincount(idx, minlength=self.num_classes ** 2)
        self.mat += binc.reshape(self.num_classes, self.num_classes)

    def per_class_iou(self) -> np.ndarray:
        intersection = np.diag(self.mat)
        union = self.mat.sum(axis=1) + self.mat.sum(axis=0) - intersection
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = intersection / np.maximum(union, 1)
        iou[union == 0] = np.nan  # class never appeared in GT or preds
        return iou

    def mean_iou(self) -> float:
        iou = self.per_class_iou()
        return float(np.nanmean(iou))

    def overall_iou(self) -> float:
        intersection = np.diag(self.mat)
        union = self.mat.sum(axis=1) + self.mat.sum(axis=0) - intersection
        total_intersection = intersection.sum()
        total_union = union.sum()
        return float(total_intersection / max(total_union, 1))

    def pixel_accuracy(self) -> float:
        correct = np.diag(self.mat).sum()
        total = self.mat.sum()
        return float(correct / max(total, 1))


class DepthMetric:
    """Accumulates depth metrics (Absolute Relative Error, RMSE, Log RMSE, Sq Rel)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.abs_rel_sum = 0.0
        self.rmse_sq_sum = 0.0
        self.log_rmse_sq_sum = 0.0
        self.sq_rel_sum = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """preds, targets: (B, 1, H, W) floats."""
        valid_mask = targets > 0
        if not valid_mask.any():
            return

        preds = preds[valid_mask]
        targets = targets[valid_mask]

        self.abs_rel_sum += torch.sum(torch.abs(preds - targets) / targets).item()
        self.rmse_sq_sum += torch.sum((preds - targets) ** 2).item()
        self.count += targets.numel()

        # Log RMSE: use log of clamped values to avoid log(0)
        preds_clamp = preds.clamp(min=1e-6)
        targets_clamp = targets.clamp(min=1e-6)
        self.log_rmse_sq_sum += torch.sum((torch.log(preds_clamp) - torch.log(targets_clamp)) ** 2).item()

        # Squared Relative Error
        self.sq_rel_sum += torch.sum(((preds - targets) ** 2) / targets).item()

    def abs_rel(self) -> float:
        if self.count == 0:
            return float('inf')
        return self.abs_rel_sum / self.count

    def rmse(self) -> float:
        if self.count == 0:
            return float('inf')
        return np.sqrt(self.rmse_sq_sum / self.count)

    def log_rmse(self) -> float:
        if self.count == 0:
            return float('inf')
        return np.sqrt(self.log_rmse_sq_sum / self.count)

    def sq_rel(self) -> float:
        if self.count == 0:
            return float('inf')
        return self.sq_rel_sum / self.count


class NormalsMetric:
    """Accumulates surface normal prediction metrics.
    Reports: mean angle error (degrees), median angle error,
    and % within thresholds (11.25°, 22.5°, 30°)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.angle_errors = []

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """preds, targets: (B, 3, H, W) floats (unit normals)."""
        # Create valid mask: GT normals that are not all-zero
        valid_mask = targets.norm(dim=1) > 0.5  # (B, H, W)
        if not valid_mask.any():
            return

        # Normalize predictions to unit vectors
        preds_norm = torch.nn.functional.normalize(preds, p=2, dim=1)

        # Cosine similarity per pixel
        cos_sim = (preds_norm * targets).sum(dim=1)  # (B, H, W)
        cos_sim = cos_sim[valid_mask].clamp(-1.0, 1.0)

        # Angle in degrees
        angles = torch.acos(cos_sim) * (180.0 / np.pi)
        self.angle_errors.append(angles.cpu().numpy())

    def mean_error(self) -> float:
        if not self.angle_errors:
            return float('inf')
        all_angles = np.concatenate(self.angle_errors)
        return float(np.mean(all_angles))

    def median_error(self) -> float:
        if not self.angle_errors:
            return float('inf')
        all_angles = np.concatenate(self.angle_errors)
        return float(np.median(all_angles))

    def within_threshold(self, threshold: float) -> float:
        """Fraction of pixels with angle error ≤ threshold (in degrees)."""
        if not self.angle_errors:
            return 0.0
        all_angles = np.concatenate(self.angle_errors)
        return float(np.mean(all_angles <= threshold))


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


@torch.no_grad()
def benchmark_fps(model: nn.Module, input_shape: tuple[int, int, int, int],
                   device: str = "cuda", n_warmup: int = 10, n_iters: int = 50,
                   amp: bool = True) -> dict:
    """Measures inference throughput. input_shape = (B, C, H, W)."""
    model.eval()
    model.to(device)
    x = torch.randn(*input_shape, device=device)

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    def _run():
        if use_cuda and amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                model(x)
        else:
            model(x)

    for _ in range(n_warmup):
        _run()
    if use_cuda:
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(n_iters):
        _run()
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    batch = input_shape[0]
    total_images = batch * n_iters
    fps = total_images / elapsed
    ms_per_batch = (elapsed / n_iters) * 1000
    return {"fps": fps, "ms_per_batch": ms_per_batch, "batch_size": batch}
