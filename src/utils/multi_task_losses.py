import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    """
    Wrapper for multi-task loss calculation (Segmentation + Depth).
    Supports different weighting strategies:
      - 'uniform': L = L_seg + L_depth
      - 'uncertainty': L = sum( L_k / (2 * exp(s_k)) + s_k / 2 )
      - 'dwa': Dynamic Weight Averaging (calculated per epoch)
      - 'adamtnet': Gradient norm balancing (simplified AdaMT-Net / GradNorm style)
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
        
    def compute_task_losses(self, preds_seg, targets_seg, preds_depth, targets_depth, ignore_index=255):
        # 1. Segmentation Loss: CrossEntropy
        loss_seg = F.cross_entropy(preds_seg, targets_seg, ignore_index=ignore_index)
        
        # 2. Depth Loss: L1 + L2
        # Only compute depth loss where target is valid (e.g., > 0 if depth is positive)
        # MTAN depth is absolute depth. We compute L1 + L2.
        # Ensure target is reshaped to match pred
        targets_depth = targets_depth.unsqueeze(1) if targets_depth.ndim == 3 else targets_depth
        valid_mask = (targets_depth > 0).float()
        
        if valid_mask.sum() > 0:
            diff = torch.abs(preds_depth - targets_depth) * valid_mask
            loss_depth_l1 = diff.sum() / valid_mask.sum()
            loss_depth_l2 = (diff ** 2).sum() / valid_mask.sum()
            loss_depth = loss_depth_l1 + loss_depth_l2
        else:
            loss_depth = torch.tensor(0.0, device=preds_depth.device, requires_grad=True)

        return torch.stack([loss_seg, loss_depth])

    def forward(self, preds_seg, targets_seg, preds_depth, targets_depth, shared_features=None, ignore_index=255):
        losses = self.compute_task_losses(preds_seg, targets_seg, preds_depth, targets_depth, ignore_index)
        
        if self.strategy == 'uniform':
            total_loss = losses.sum()
            return total_loss, losses.detach()
            
        elif self.strategy == 'uncertainty':
            # precision = exp(-log_var)
            precision = torch.exp(-self.log_vars)
            total_loss = torch.sum(precision * losses + self.log_vars)
            return total_loss, losses.detach()
            
        elif self.strategy == 'dwa':
            # Use pre-calculated weights
            total_loss = torch.sum(self.weights * losses)
            return total_loss, losses.detach()
            
        elif self.strategy == 'adamtnet':
            # Requires shared_features (the output of the encoder)
            if shared_features is None or not torch.is_grad_enabled():
                # Fallback to uniform sum during validation or if features are missing
                return losses.sum(), losses.detach()
            
            # Compute gradient of each loss with respect to the shared features
            grads = []
            for i in range(self.num_tasks):
                # Retain graph for the first task so we can backward the second
                grad = torch.autograd.grad(losses[i], shared_features, retain_graph=True, create_graph=True)[0]
                grads.append(torch.norm(grad))
                
            grads = torch.stack(grads)
            # We want to equalize gradient magnitudes.
            # AdaMT-Net / GradNorm approach: compute target gradients.
            mean_grad = grads.mean().detach()
            # The weights are proportional to (mean_grad / grads_i)
            # We use a softmax over the inverse gradients to stabilize
            inv_grads = mean_grad / (grads + 1e-8)
            weights = F.softmax(inv_grads / self.temperature, dim=0) * self.num_tasks
            
            total_loss = torch.sum(weights.detach() * losses)
            return total_loss, losses.detach()
            
        else:
            raise ValueError(f"Unknown multi-task weighting strategy: {self.strategy}")
            
    def update_dwa_weights(self, epoch_losses):
        """
        Updates DWA weights based on average losses from the completed epoch.
        epoch_losses: tensor of shape (num_tasks,)
        """
        if self.strategy != 'dwa':
            return
            
        # Shift history
        self.loss_t2.copy_(self.loss_t1)
        self.loss_t1.copy_(epoch_losses)
        
        # Calculate rate of change r_k
        rates = self.loss_t1 / (self.loss_t2 + 1e-8)
        
        # Apply softmax with temperature
        self.weights = F.softmax(rates / self.temperature, dim=0) * self.num_tasks
