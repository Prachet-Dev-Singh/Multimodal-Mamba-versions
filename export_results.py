import wandb

def export_true_best_runs(project_path="prachetdevsingh-lnmiit/cityscapes-mamba"):
    print(f"Fetching full history from W&B project: {project_path} (this takes a few seconds)...")
    api = wandb.Api()
    runs = api.runs(project_path)
    results = []
    
    for run in runs:
        # Fetch the entire history of metrics across all epochs
        history = run.history(keys=['val_miou', 'val_pixel_acc', 'val_abs_rel', 'val_rmse'])
        if history.empty:
            continue
            
        name_parts = run.name.replace("-run", "").split("-")
        if len(name_parts) >= 3:
            weighting = name_parts[-1]
            task = name_parts[-2]
            model = "-".join(name_parts[:-2])
        else:
            model = run.config.get('model', 'N/A')
            task = run.config.get('task', 'N/A')
            weighting = run.config.get('weighting', 'N/A')
            
        # Calculate the TRUE BEST metrics from the history!
        best_miou = history['val_miou'].max() if 'val_miou' in history.columns else "N/A"
        best_pacc = history['val_pixel_acc'].max() if 'val_pixel_acc' in history.columns else "N/A"
        
        # For error metrics, the minimum is the best
        best_abs_rel = history['val_abs_rel'].min() if 'val_abs_rel' in history.columns else "N/A"
        best_rmse = history['val_rmse'].min() if 'val_rmse' in history.columns else "N/A"
            
        results.append({
            "Model": model,
            "Task": task,
            "Weighting": weighting,
            "mIoU": best_miou,
            "Pixel Acc": best_pacc,
            "Abs Rel": best_abs_rel,
            "RMSE": best_rmse,
        })

    results.sort(key=lambda x: (x["Model"], x["Task"]))
    
    print("\n| Model | Task | Weighting | TRUE Best mIoU | TRUE Best Pixel Acc | TRUE Best Abs Rel | TRUE Best RMSE |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        miou = f"{r['mIoU']:.4f}" if isinstance(r['mIoU'], float) else r['mIoU']
        pacc = f"{r['Pixel Acc']:.4f}" if isinstance(r['Pixel Acc'], float) else r['Pixel Acc']
        absr = f"{r['Abs Rel']:.4f}" if isinstance(r['Abs Rel'], float) else r['Abs Rel']
        rmse = f"{r['RMSE']:.4f}" if isinstance(r['RMSE'], float) else r['RMSE']
        print(f"| {r['Model']} | {r['Task']} | {r['Weighting']} | {miou} | {pacc} | {absr} | {rmse} |")

if __name__ == "__main__":
    export_true_best_runs()
