import torch
import torch.nn as nn
import torch.nn.functional as F

class MTANSegLoss(nn.Module):
    """
    Standard Cross-Entropy Loss for Segmentation as used in MTAN baseline.
    """
    def __init__(self, ignore_index=255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits, target):
        loss = self.ce(logits, target)
        return loss, {"ce": loss.item(), "total": loss.item()}


class MTANDepthLoss(nn.Module):
    """
    Masked L1 Loss for Depth as used in MTAN baseline.
    Only computes loss on valid pixels (gt != 255).
    """
    def __init__(self, ignore_index=255):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.ignore_index = ignore_index

    def forward(self, preds, targets):
        targets = targets.unsqueeze(1) if targets.ndim == 3 else targets
        mask = (targets != self.ignore_index)
        
        if mask.sum() > 0:
            loss = self.l1(preds[mask], targets[mask])
        else:
            loss = torch.tensor(0.0, device=preds.device, requires_grad=True)
            
        # Return in format (loss_tensor, metrics_dict)
        return loss, {"l1": loss.item() if isinstance(loss, torch.Tensor) else loss, "total": loss.item() if isinstance(loss, torch.Tensor) else loss}


class MTANNormalsLoss(nn.Module):
    """
    Surface Normal Loss as used in MTAN baseline.
    Cosine similarity loss: L = 1 - cos(pred, gt), masked on valid pixels.
    """
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        """
        preds:   (B, 3, H, W) predicted normals
        targets: (B, 3, H, W) ground-truth normals
        """
        # Create valid mask: normals are valid where the vector is not all-zero
        valid_mask = (targets.sum(dim=1, keepdim=True) != 0).float()  # (B, 1, H, W)

        if valid_mask.sum() == 0:
            loss = torch.tensor(0.0, device=preds.device, requires_grad=True)
            return loss, {"cosine": 0.0, "total": 0.0}

        # Normalize predictions to unit vectors
        preds_norm = F.normalize(preds, p=2, dim=1)

        # Cosine similarity per pixel
        cos_sim = (preds_norm * targets).sum(dim=1, keepdim=True)  # (B, 1, H, W)

        # Loss = 1 - cos_sim, averaged over valid pixels
        loss_per_pixel = (1.0 - cos_sim) * valid_mask
        loss = loss_per_pixel.sum() / valid_mask.sum().clamp(min=1)

        return loss, {"cosine": loss.item(), "total": loss.item()}


class MTANMultiTaskLoss(nn.Module):
    """
    Wrapper for multi-task loss calculation.
    Supports 2 tasks (seg + depth) or 3 tasks (seg + depth + normals).
    """
    def __init__(self, num_tasks=2, strategy='uniform', temperature=2.0):
        super().__init__()
        self.strategy = strategy
        self.num_tasks = num_tasks
        self.temperature = temperature
        
        # For Uncertainty weighting
        if strategy == 'uncertainty':
            self.log_vars = nn.Parameter(torch.zeros(num_tasks))
            
        # For DWA
        self.register_buffer('loss_t1', torch.ones(num_tasks))
        self.register_buffer('loss_t2', torch.ones(num_tasks))
        self.register_buffer('weights', torch.ones(num_tasks))
        
    def compute_task_losses(self, preds_seg, targets_seg, preds_depth, targets_depth,
                            preds_normals=None, targets_normals=None, ignore_index=255):
        # 1. Segmentation Loss: standard CrossEntropy
        loss_seg = F.cross_entropy(preds_seg, targets_seg, ignore_index=ignore_index)
        
        # 2. Depth Loss: strict masked L1 loss
        targets_depth = targets_depth.unsqueeze(1) if targets_depth.ndim == 3 else targets_depth
        valid_mask = (targets_depth != ignore_index)
        
        if valid_mask.sum() > 0:
            loss_depth = F.l1_loss(preds_depth[valid_mask], targets_depth[valid_mask])
        else:
            loss_depth = torch.tensor(0.0, device=preds_depth.device, requires_grad=True)

        losses = [loss_seg, loss_depth]

        # 3. Surface Normals Loss (optional, for NYUv2)
        if self.num_tasks >= 3 and preds_normals is not None and targets_normals is not None:
            valid_nor = (targets_normals.sum(dim=1, keepdim=True) != 0).float()
            if valid_nor.sum() > 0:
                preds_nor_norm = F.normalize(preds_normals, p=2, dim=1)
                cos_sim = (preds_nor_norm * targets_normals).sum(dim=1, keepdim=True)
                loss_normals = ((1.0 - cos_sim) * valid_nor).sum() / valid_nor.sum().clamp(min=1)
            else:
                loss_normals = torch.tensor(0.0, device=preds_normals.device, requires_grad=True)
            losses.append(loss_normals)

        return torch.stack(losses)

    def forward(self, preds_seg, targets_seg, preds_depth, targets_depth,
                preds_normals=None, targets_normals=None,
                shared_features=None, ignore_index=255):
        losses = self.compute_task_losses(
            preds_seg, targets_seg, preds_depth, targets_depth,
            preds_normals, targets_normals, ignore_index
        )
        
        if self.strategy == 'uniform':
            total_loss = losses.sum()
            return total_loss, losses.detach()
            
        elif self.strategy == 'uncertainty':
            precision = torch.exp(-self.log_vars)
            total_loss = torch.sum(precision[:len(losses)] * losses + self.log_vars[:len(losses)])
            return total_loss, losses.detach()
            
        elif self.strategy == 'dwa':
            total_loss = torch.sum(self.weights[:len(losses)] * losses)
            return total_loss, losses.detach()
            
        elif self.strategy == 'adamtnet':
            if shared_features is None or not torch.is_grad_enabled():
                return losses.sum(), losses.detach()
            
            grads = []
            for i in range(len(losses)):
                grad = torch.autograd.grad(losses[i], shared_features, retain_graph=True, create_graph=True)[0]
                grads.append(torch.norm(grad))
                
            grads = torch.stack(grads)
            mean_grad = grads.mean().detach()
            inv_grads = mean_grad / (grads + 1e-8)
            weights = F.softmax(inv_grads / self.temperature, dim=0) * len(losses)
            
            total_loss = torch.sum(weights.detach() * losses)
            return total_loss, losses.detach()
            
        else:
            raise ValueError(f"Unknown multi-task weighting strategy: {self.strategy}")
            
    def update_dwa_weights(self, epoch_losses):
        if self.strategy != 'dwa':
            return
            
        self.loss_t2.copy_(self.loss_t1)
        self.loss_t1.copy_(epoch_losses)
        
        rates = self.loss_t1 / (self.loss_t2 + 1e-8)
        self.weights = F.softmax(rates / self.temperature, dim=0) * self.num_tasks
