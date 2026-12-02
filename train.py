"""
Config-driven training entrypoint for both the CNN U-Net and Mamba-UNet,
supporting multi-task learning (Segmentation + Depth).

Usage:
    python train.py --config configs/local.yaml --model mamba_unet_v3 --task multi
    python train.py --config configs/local.yaml --model mamba_unet_v3 --task seg
    python train.py --config configs/local.yaml --model mamba_unet_v3 --task depth
"""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.dataset import build_dataloaders
from src.models.unet import UNet, MultiTaskUNet
from src.models.mamba_unet import MambaUNet, MambaUNetV2, MambaUNetV3, MultiTaskMambaUNetV2, MultiTaskMambaUNetV3
from src.utils.config import Config
from src.utils.losses import HybridLoss, compute_class_weights
from src.utils.multi_task_losses import MultiTaskLoss
from src.utils.mtan_losses import MTANSegLoss, MTANDepthLoss, MTANNormalsLoss, MTANMultiTaskLoss
from src.utils.metrics import ConfusionMatrixMetric, DepthMetric, NormalsMetric, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: Config, model_name: str) -> nn.Module:
    task = getattr(cfg, 'task', 'seg')
    num_tasks = getattr(cfg, 'num_tasks', 3 if getattr(cfg, 'dataset', 'cityscapes') == 'nyuv2' else 2)

    if task == 'depth':
        out_channels = 1
    elif task == 'normals':
        out_channels = 3
    else:
        out_channels = cfg.num_classes

    if model_name == "unet":
        if task == 'multi':
            return MultiTaskUNet(
                in_channels=cfg.in_channels,
                num_classes=cfg.num_classes,
                base_channels=cfg.unet_base_channels,
                depth=cfg.unet_depth,
                num_tasks=num_tasks,
            )
        else:
            return UNet(
                in_channels=cfg.in_channels,
                num_classes=out_channels,
                base_channels=cfg.unet_base_channels,
                depth=cfg.unet_depth,
            )
    elif model_name == "mamba_unet":
        return MambaUNet(
            in_channels=cfg.in_channels,
            num_classes=out_channels,
            d_model=cfg.mamba_d_model,
            depth=cfg.mamba_depth,
            d_state=cfg.mamba_d_state,
            expand=cfg.mamba_expand,
            force_fallback=cfg.force_mamba_fallback,
            scan_directions=cfg.mamba_scan_directions,
        )
    elif model_name == "mamba_unet_v2":
        if task == 'multi':
            return MultiTaskMambaUNetV2(
                in_channels=cfg.in_channels,
                num_classes=cfg.num_classes,
                d_model=cfg.mamba_d_model,
                depth=cfg.mamba_depth,
                d_state=cfg.mamba_d_state,
                expand=cfg.mamba_expand,
                force_fallback=cfg.force_mamba_fallback,
                scan_directions=cfg.mamba_scan_directions,
                n_cnn_stages=cfg.mamba_n_cnn_stages,
                use_local_conv=cfg.mamba_use_local_conv,
                use_snake_scan=cfg.mamba_use_snake_scan,
                num_tasks=num_tasks,
            )
        else:
            return MambaUNetV2(
                in_channels=cfg.in_channels,
                num_classes=out_channels,
                d_model=cfg.mamba_d_model,
                depth=cfg.mamba_depth,
                d_state=cfg.mamba_d_state,
                expand=cfg.mamba_expand,
                force_fallback=cfg.force_mamba_fallback,
                scan_directions=cfg.mamba_scan_directions,
                n_cnn_stages=cfg.mamba_n_cnn_stages,
                use_local_conv=cfg.mamba_use_local_conv,
                use_snake_scan=cfg.mamba_use_snake_scan,
            )
    elif model_name == "mamba_unet_v3":
        if task == 'multi':
            return MultiTaskMambaUNetV3(
                in_channels=cfg.in_channels,
                num_classes=cfg.num_classes,
                d_model=cfg.mamba_d_model,
                depth=cfg.mamba_depth,
                d_state=cfg.mamba_d_state,
                expand=cfg.mamba_expand,
                force_fallback=cfg.force_mamba_fallback,
                n_cnn_stages=cfg.mamba_n_cnn_stages,
                num_tasks=num_tasks,
            )
        else:
            return MambaUNetV3(
                in_channels=cfg.in_channels,
                num_classes=out_channels,
                d_model=cfg.mamba_d_model,
                depth=cfg.mamba_depth,
                d_state=cfg.mamba_d_state,
                expand=cfg.mamba_expand,
                force_fallback=cfg.force_mamba_fallback,
                n_cnn_stages=cfg.mamba_n_cnn_stages,
            )
    else:
        raise ValueError(f"Unknown model '{model_name}'")


def resolve_device(cfg: Config) -> torch.device:
    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("[train.py] CUDA requested but not available — falling back to CPU. "
              "Training will be slow; this is expected for shape/logic debugging only.")
        return torch.device("cpu")
    return torch.device(cfg.device)


@torch.no_grad()
def validate(model, loader, device, criterion, cfg) -> dict:
    model.eval()
    
    task = getattr(cfg, 'task', 'seg')
    dataset_name = getattr(cfg, 'dataset', 'cityscapes')
    metrics = {}
    total_loss = 0.0
    n_batches = 0
    
    cm = ConfusionMatrixMetric(cfg.num_classes, cfg.ignore_index) if task in ['seg', 'multi'] else None
    dm = DepthMetric() if task in ['depth', 'multi'] else None
    nm = NormalsMetric() if (task in ['normals', 'multi'] and dataset_name == 'nyuv2') else None
        
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch.get("seg")
        if labels is not None:
            labels = labels.to(device, non_blocking=True)
        depths = batch.get("depth")
        if depths is not None:
            depths = depths.to(device, non_blocking=True)
        normals = batch.get("normals")
        if normals is not None:
            normals = normals.to(device, non_blocking=True)
        
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                             enabled=cfg.amp and device.type == "cuda", dtype=torch.float16):
            if task == 'multi':
                out = model(images)
                has_normals = normals is not None and "normals" in out
                if has_normals:
                    loss, _ = criterion(
                        out["seg"], labels, out["depth"], depths,
                        preds_normals=out["normals"], targets_normals=normals
                    )
                    nm.update(out["normals"], normals)
                else:
                    loss, _ = criterion(out["seg"], labels, out["depth"], depths)
                preds_seg = torch.argmax(out["seg"], dim=1)
                cm.update(preds_seg, labels)
                dm.update(out["depth"], depths)
            elif task == 'seg':
                logits = model(images)
                loss, _ = criterion(logits, labels)
                preds = torch.argmax(logits, dim=1)
                cm.update(preds, labels)
            elif task == 'depth':
                out_depth = model(images)
                loss, _ = criterion(out_depth, depths)
                dm.update(out_depth, depths)
            elif task == 'normals':
                out_normals = model(images)
                loss, _ = criterion(out_normals, normals)
                nm.update(out_normals, normals)
                
        total_loss += loss.item()
        n_batches += 1

    metrics["val_loss"] = total_loss / max(n_batches, 1)
    
    if cm is not None:
        metrics["val_miou"] = cm.mean_iou()
        metrics["val_overall_iou"] = cm.overall_iou()
        metrics["val_pixel_acc"] = cm.pixel_accuracy()
    if dm is not None:
        metrics["val_abs_rel"] = dm.abs_rel()
        metrics["val_rmse"] = dm.rmse()
        metrics["val_log_rmse"] = dm.log_rmse()
        metrics["val_sq_rel"] = dm.sq_rel()
    if nm is not None:
        metrics["val_normals_mean"] = nm.mean_error()
        metrics["val_normals_median"] = nm.median_error()
        metrics["val_normals_11_25"] = nm.within_threshold(11.25)
        metrics["val_normals_22_5"] = nm.within_threshold(22.5)
        metrics["val_normals_30"] = nm.within_threshold(30.0)
        
    # Checkpointing logic:
    if task in ['seg', 'multi']:
        metrics["primary_metric"] = metrics["val_miou"]
    elif task == 'depth':
        metrics["primary_metric"] = -metrics["val_abs_rel"]
    elif task == 'normals':
        metrics["primary_metric"] = -metrics["val_normals_mean"]

    return metrics


def train(cfg: Config, model_name: str, resume_path: str | None = None):
    set_seed(cfg.seed)
    device = resolve_device(cfg)
    task = getattr(cfg, 'task', 'seg')
    weighting = getattr(cfg, 'weighting', 'uniform')

    Path(cfg.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(cfg.log_dir, f"{model_name}_{task}_{weighting}"))

    dataset_name = getattr(cfg, 'dataset', 'cityscapes')
    project_name = getattr(cfg, 'wandb_project', f"{dataset_name}-mamba")
    if os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb.init(
            project=project_name,
            name=f"{model_name}-{task}-{weighting}",
            config=cfg.__dict__,
            sync_tensorboard=True,
        )

    train_loader, val_loader = build_dataloaders(cfg)
    print(f"[train.py] train samples: {len(train_loader.dataset)}, val samples: {len(val_loader.dataset)}")

    model = build_model(cfg, model_name).to(device)
    param_info = count_parameters(model)
    print(f"[train.py] model='{model_name}' (task={task}) params={param_info['total_params']:,}")
    if hasattr(model, "backend_info"):
        print(f"[train.py] Mamba backend: {model.backend_info()}")

    # Setup loss criterion
    dataset_name = getattr(cfg, 'dataset', 'cityscapes')
    num_tasks = getattr(cfg, 'num_tasks', 3 if dataset_name == 'nyuv2' else 2)

    if task == 'multi':
        print(f"[train.py] Using MTANMultiTaskLoss with num_tasks={num_tasks}, strategy='{weighting}'")
        criterion = MTANMultiTaskLoss(num_tasks=num_tasks, strategy=weighting).to(device)
    elif task == 'seg':
        criterion = MTANSegLoss(ignore_index=cfg.ignore_index).to(device)
    elif task == 'depth':
        criterion = MTANDepthLoss(ignore_index=cfg.ignore_index).to(device)
    elif task == 'normals':
        criterion = MTANNormalsLoss().to(device)

    # Pass both model and criterion parameters to optimizer (for uncertainty weighting)
    trainable_params = list(model.parameters())
    if task == 'multi' and hasattr(criterion, 'parameters'):
        trainable_params.extend(list(criterion.parameters()))

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    best_metric = -1e9
    global_step = 0
    start_epoch = 0
    epochs_no_improve = 0
    early_stop_patience = getattr(cfg, "early_stop_patience", 15)

    if resume_path:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        best_metric = ckpt.get("best_metric", -1e9)
        for _ in range(start_epoch):
            scheduler.step()
        print(f"[train.py] resumed from {resume_path} at epoch {start_epoch} (best metric: {best_metric})")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        
        epoch_task_losses = []

        pbar = tqdm(train_loader, desc=f"[{model_name}|{task}] epoch {epoch+1}/{cfg.epochs}")
        for step, batch in enumerate(pbar):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch.get("seg")
            if labels is not None:
                labels = labels.to(device, non_blocking=True)
            depths = batch.get("depth")
            if depths is not None:
                depths = depths.to(device, non_blocking=True)
            normals = batch.get("normals")
            if normals is not None:
                normals = normals.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                                 enabled=cfg.amp and device.type == "cuda", dtype=torch.float16):
                if task == 'multi':
                    out = model(images)
                    has_normals = normals is not None and "normals" in out
                    if weighting == 'adamtnet':
                        shared_feat = out["shared_feat"]
                        if has_normals:
                            loss, task_losses = criterion(
                                out["seg"], labels, out["depth"], depths,
                                preds_normals=out["normals"], targets_normals=normals,
                                shared_features=shared_feat
                            )
                        else:
                            loss, task_losses = criterion(
                                out["seg"], labels, out["depth"], depths,
                                shared_features=shared_feat
                            )
                    else:
                        if has_normals:
                            loss, task_losses = criterion(
                                out["seg"], labels, out["depth"], depths,
                                preds_normals=out["normals"], targets_normals=normals
                            )
                        else:
                            loss, task_losses = criterion(out["seg"], labels, out["depth"], depths)
                    epoch_task_losses.append(task_losses)
                elif task == 'seg':
                    logits = model(images)
                    loss, loss_parts = criterion(logits, labels)
                elif task == 'depth':
                    out_depth = model(images)
                    loss, _ = criterion(out_depth, depths)
                elif task == 'normals':
                    out_normals = model(images)
                    loss, _ = criterion(out_normals, normals)

                loss = loss / cfg.grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % cfg.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * cfg.grad_accum_steps
            global_step += 1

            if global_step % cfg.log_every == 0:
                writer.add_scalar("train/loss_total", loss.item() * cfg.grad_accum_steps, global_step)
                log_dict = {"train/loss_total": loss.item() * cfg.grad_accum_steps, "global_step": global_step}
                if task == 'multi':
                    writer.add_scalar("train/loss_seg", task_losses[0].item(), global_step)
                    writer.add_scalar("train/loss_depth", task_losses[1].item(), global_step)
                    log_dict["train/loss_seg"] = task_losses[0].item()
                    log_dict["train/loss_depth"] = task_losses[1].item()
                    if len(task_losses) >= 3:
                        writer.add_scalar("train/loss_normals", task_losses[2].item(), global_step)
                        log_dict["train/loss_normals"] = task_losses[2].item()
                if os.environ.get("WANDB_API_KEY"):
                    import wandb
                    wandb.log(log_dict, step=global_step)
                pbar.set_postfix(loss=f"{loss.item() * cfg.grad_accum_steps:.4f}")

        scheduler.step()
        
        if task == 'multi' and weighting == 'dwa' and hasattr(criterion, 'update_dwa_weights'):
            avg_epoch_task_loss = torch.stack(epoch_task_losses).mean(dim=0)
            criterion.update_dwa_weights(avg_epoch_task_loss)

        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"[train.py] epoch {epoch+1} done in {epoch_time:.1f}s, avg_loss={avg_loss:.4f}")

        if (epoch + 1) % cfg.val_every == 0:
            val_metrics = validate(model, val_loader, device, criterion, cfg)
            
            val_str = f"[train.py] epoch {epoch+1} val: loss={val_metrics['val_loss']:.4f} "
            if 'val_miou' in val_metrics:
                val_str += f"mIoU={val_metrics['val_miou']:.4f} oIoU={val_metrics['val_overall_iou']:.4f} pixel_acc={val_metrics['val_pixel_acc']:.4f} "
            if 'val_abs_rel' in val_metrics:
                val_str += f"abs_rel={val_metrics['val_abs_rel']:.4f} rmse={val_metrics['val_rmse']:.4f} "
            if 'val_normals_mean' in val_metrics:
                val_str += f"norm_mean={val_metrics['val_normals_mean']:.2f}° norm_med={val_metrics['val_normals_median']:.2f}° 11.25°={val_metrics['val_normals_11_25']*100:.1f}% 30°={val_metrics['val_normals_30']*100:.1f}%"
            print(val_str)
            
            for k, v in val_metrics.items():
                if k != "primary_metric":
                    writer.add_scalar(k.replace('val_', 'val/'), v, epoch + 1)
            
            if os.environ.get("WANDB_API_KEY"):
                import wandb
                wandb.log({**val_metrics, "epoch": epoch + 1}, step=global_step)

            if val_metrics["primary_metric"] > best_metric:
                best_metric = val_metrics["primary_metric"]
                epochs_no_improve = 0
                ckpt_path = os.path.join(cfg.ckpt_dir, f"{model_name}_{task}_best.pt")
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_metric": best_metric,
                    "val_metrics": val_metrics,
                    "config": cfg.__dict__,
                }, ckpt_path)
                print(f"[train.py] ★ New best metric={best_metric:.4f} at epoch {epoch+1}! Saved to {ckpt_path}")
            else:
                epochs_no_improve += 1
                print(f"[train.py] No improvement for {epochs_no_improve}/{early_stop_patience} epochs (best: {best_metric:.4f})")
                if early_stop_patience > 0 and epochs_no_improve >= early_stop_patience:
                    best_ep = (epoch + 1) - epochs_no_improve
                    print(f"[train.py] Early stopping triggered after {epoch+1} epochs! Best epoch was {best_ep} (metric={best_metric:.4f}).")
                    break

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "config": cfg.__dict__,
        }, os.path.join(cfg.ckpt_dir, f"{model_name}_{task}_last.pt"))

    writer.close()
    if os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb.finish()
    print(f"[train.py] training finished. best metric = {best_metric:.4f}")
    return best_metric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="path to a yaml config")
    parser.add_argument("--dataset", type=str, default=None, choices=["cityscapes", "nyuv2"])
    parser.add_argument("--model", type=str, default=None, choices=["unet", "mamba_unet", "mamba_unet_v2", "mamba_unet_v3"])
    parser.add_argument("--task", type=str, default=None, choices=["seg", "depth", "normals", "multi"])
    parser.add_argument("--weighting", type=str, default=None, choices=["uniform", "dwa", "uncertainty", "adamtnet"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config) if hasattr(Config, 'load') else Config()
    model_name = args.model or cfg.model
    if args.dataset is not None:
        cfg.dataset = args.dataset
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.task is not None:
        cfg.task = args.task
    if args.weighting is not None:
        cfg.weighting = args.weighting

    train(cfg, model_name, resume_path=args.resume)


if __name__ == "__main__":
    main()
