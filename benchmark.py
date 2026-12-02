"""
Compares the CNN U-Net and Mamba-UNet on:
  - parameter count
  - inference FPS (at the configured batch size, with AMP)
  - val mIoU (loads the best checkpoint from each, if present; otherwise
    trains briefly / reports random-init mIoU with a warning)

Usage:
    python benchmark.py --config configs/local.yaml
    python benchmark.py --config configs/cloud.yaml --ckpt_dir /ckpts
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from src.data.dataset import build_dataloaders
from src.utils.config import Config
from src.utils.metrics import count_parameters, benchmark_fps, ConfusionMatrixMetric
from train import build_model, resolve_device, validate
from src.utils.mtan_losses import MTANSegLoss, MTANDepthLoss, MTANNormalsLoss, MTANMultiTaskLoss


def load_best_or_warn(model, ckpt_path, device):
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        epoch = state.get("epoch", "n/a")
        print(f"[benchmark.py] loaded checkpoint {ckpt_path} (best_epoch={epoch}, best_metric={state.get('best_metric', 'n/a')})")
        return True, epoch
    print(f"[benchmark.py] WARNING: no checkpoint found at {ckpt_path}. "
          f"Metrics below reflect an UNTRAINED model. Run train.py first for meaningful numbers.")
    return False, None


def run_comparison(cfg: Config, target_model: str | None = None, eval_untrained: bool = False):
    device = resolve_device(cfg)
    _, val_loader = build_dataloaders(cfg)
    task = getattr(cfg, 'task', 'seg')
    dataset_name = getattr(cfg, 'dataset', 'cityscapes')
    num_tasks = getattr(cfg, 'num_tasks', 3 if dataset_name == 'nyuv2' else 2)

    if task == 'multi':
        criterion = MTANMultiTaskLoss(num_tasks=num_tasks).to(device)
    elif task == 'seg':
        criterion = MTANSegLoss(ignore_index=cfg.ignore_index).to(device)
    elif task == 'depth':
        criterion = MTANDepthLoss(ignore_index=cfg.ignore_index).to(device)
    elif task == 'normals':
        criterion = MTANNormalsLoss().to(device)
    else:
        criterion = MTANSegLoss(ignore_index=cfg.ignore_index).to(device)

    models_to_bench = [target_model] if target_model else ["unet", "mamba_unet_v2", "mamba_unet_v3"]
    results = {}
    for model_name in models_to_bench:
        print(f"\n=== {model_name} (task: {task}, dataset: {dataset_name}) ===")
        ckpt_path = os.path.join(cfg.ckpt_dir, f"{model_name}_{task}_best.pt")
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(cfg.ckpt_dir, f"{model_name}_best.pt")

        if not os.path.exists(ckpt_path) and not eval_untrained:
            print(f"[benchmark.py] No checkpoint found at {ckpt_path}. Skipping (use --eval_untrained to evaluate random init).")
            continue

        model = build_model(cfg, model_name).to(device)
        params = count_parameters(model)
        trained, best_epoch = load_best_or_warn(model, ckpt_path, device)

        val_metrics = validate(model, val_loader, device, criterion, cfg)

        fps_metrics = benchmark_fps(
            model,
            input_shape=(cfg.batch_size, cfg.in_channels, cfg.img_height, cfg.img_width),
            device=str(device),
            amp=cfg.amp,
        )

        model_res = {
            "trained_checkpoint_found": trained,
            "best_epoch": best_epoch,
            "total_params": params["total_params"],
            "fps": fps_metrics["fps"],
            "ms_per_batch": fps_metrics["ms_per_batch"],
            "batch_size_used_for_fps": fps_metrics["batch_size"],
            **val_metrics,
        }
        if hasattr(model, "backend_info"):
            model_res["mamba_backend"] = model.backend_info()

        results[model_name] = model_res
        print(json.dumps(results[model_name], indent=2))

    if not results:
        print("[benchmark.py] No models were evaluated.")
        return results

    print("\n=== Summary ===")
    header = f"{'Model':<18}{'Params':>12}{'Loss':>8}"
    if task in ['seg', 'multi']:
        header += f"{'mIoU':>10}{'oIoU':>10}{'PixAcc':>10}"
    if task in ['depth', 'multi']:
        header += f"{'AbsRel':>10}{'RMSE':>10}"
    if task in ['normals', 'multi'] and dataset_name == 'nyuv2':
        header += f"{'NormMean':>10}"
    header += f"{'BestEp':>8}{'FPS':>10}"

    print(header)
    print("-" * len(header))
    for name, r in results.items():
        row = f"{name:<18}{r['total_params']:>12,}{r.get('val_loss', 0.0):>8.4f}"
        if task in ['seg', 'multi']:
            row += f"{r.get('val_miou', 0.0)*100:>9.2f}%{r.get('val_overall_iou', 0.0)*100:>9.2f}%{r.get('val_pixel_acc', 0.0)*100:>9.2f}%"
        if task in ['depth', 'multi']:
            row += f"{r.get('val_abs_rel', 0.0):>10.4f}{r.get('val_rmse', 0.0):>10.4f}"
        if task in ['normals', 'multi'] and dataset_name == 'nyuv2':
            row += f"{r.get('val_normals_mean', 0.0):>9.2f}°"
        row += f"{str(r.get('best_epoch', '-')):>8}"
        row += f"{r.get('fps', 0.0):>10.1f}"
        print(row)

    out_path = os.path.join(cfg.log_dir, f"benchmark_{dataset_name}_{task}.json")
    os.makedirs(cfg.log_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")

    return results


def plot_comparison(results: dict, out_dir: str) -> str:
    """3-panel bar chart: mIoU (higher better), params in millions (lower
    better), FPS throughput (higher better). Saved to <out_dir>/benchmark_plot.png"""
    import matplotlib
    matplotlib.use("Agg")  # headless-safe, no display server needed
    import matplotlib.pyplot as plt

    names = list(results.keys())
    mious = [results[n]["val_miou"] for n in names]
    params_m = [results[n]["total_params"] / 1e6 for n in names]
    fps = [results[n]["fps"] for n in names]
    colors = ["#4C72B0", "#DD8452"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].bar(names, mious, color=colors[: len(names)])
    axes[0].set_title("Val mIoU (higher is better)")
    axes[0].set_ylabel("mIoU")

    axes[1].bar(names, params_m, color=colors[: len(names)])
    axes[1].set_title("Parameters (lower is better)")
    axes[1].set_ylabel("Millions of params")

    axes[2].bar(names, fps, color=colors[: len(names)])
    axes[2].set_title("Inference FPS (higher is better)")
    axes[2].set_ylabel("Frames / sec")

    for ax in axes:
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("CNN U-Net vs Mamba-UNet")
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, "benchmark_plot.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, choices=["unet", "mamba_unet_v2", "mamba_unet_v3"])
    parser.add_argument("--eval_untrained", action="store_true")
    parser.add_argument("--ckpt_dir", type=str, default=None, help="override ckpt_dir from config")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    if args.ckpt_dir:
        cfg.ckpt_dir = args.ckpt_dir

    run_comparison(cfg, target_model=args.model, eval_untrained=args.eval_untrained)


if __name__ == "__main__":
    main()
