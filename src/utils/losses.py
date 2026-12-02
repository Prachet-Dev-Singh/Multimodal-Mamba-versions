"""Hybrid CE + Dice loss — standard recipe for handling the extreme class
imbalance in urban-scene segmentation (e.g. 'road'/'building' dominate pixel
counts while 'pole'/'traffic light' are rare but important)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Multi-class soft Dice loss, ignore_index-aware."""

    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W), target: (B, H, W) with class ids or ignore_index
        probs = F.softmax(logits, dim=1)

        valid_mask = (target != self.ignore_index)
        safe_target = target.clone()
        safe_target[~valid_mask] = 0  # placeholder, masked out below

        target_onehot = F.one_hot(safe_target, num_classes=self.num_classes)  # (B,H,W,C)
        target_onehot = target_onehot.permute(0, 3, 1, 2).float()             # (B,C,H,W)

        valid_mask_c = valid_mask.unsqueeze(1).float()  # (B,1,H,W), broadcasts over C
        probs = probs * valid_mask_c
        target_onehot = target_onehot * valid_mask_c

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_onehot, dim=dims)
        cardinality = torch.sum(probs + target_onehot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


class HybridLoss(nn.Module):
    """weighted CrossEntropy + Dice."""

    def __init__(self, num_classes: int, ignore_index: int = 255,
                 ce_weight: float = 0.5, dice_weight: float = 0.5,
                 class_weights: torch.Tensor | None = None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=class_weights)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        ce_loss = self.ce(logits, target)
        dice_loss = self.dice(logits, target)
        total = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        return total, {"ce": ce_loss.item(), "dice": dice_loss.item(), "total": total.item()}


def compute_class_weights(loader, num_classes: int, ignore_index: int = 255,
                           device: str = "cpu") -> torch.Tensor:
    """Inverse-frequency class weights, computed once over the training set,
    for extra help with imbalance on top of the Dice term."""
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for _, labels in loader:
        valid = labels[labels != ignore_index]
        if valid.numel() == 0:
            continue
        binc = torch.bincount(valid.flatten(), minlength=num_classes).double()
        counts += binc[:num_classes]
    counts = torch.clamp(counts, min=1.0)
    freq = counts / counts.sum()
    weights = 1.0 / torch.log(1.02 + freq)  # ENet-style weighting, avoids extreme outliers
    weights = weights / weights.mean()
    return weights.float().to(device)
