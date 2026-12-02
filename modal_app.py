"""
Modal deployment for the full-scale training run on an L4 (or T4) GPU.

Builds container images:
  1. download_image: lightweight CPU image for downloading NYUv2 from Hugging Face into the Modal volume.
  2. cuda_image: CUDA 12.1 + PyTorch 2.4.0 + causal-conv1d + mamba-ssm for training and benchmarking.

Persists the datasets and checkpoints on Modal Volumes so repeated runs
don't re-upload data and checkpoints survive across runs.

Usage:
    # 1. Download NYUv2 dataset directly into the persistent Modal Volume (one-time):
    python -m modal run modal_app.py::download_nyuv2

    # 2. Train on NYUv2:
    python -m modal run modal_app.py --config configs/nyuv2_cloud.yaml --model unet --task multi --epochs 40
    python -m modal run modal_app.py --config configs/nyuv2_cloud.yaml --model mamba_unet_v2 --task multi --epochs 40
    python -m modal run modal_app.py --config configs/nyuv2_cloud.yaml --model mamba_unet_v3 --task multi --epochs 40

    # 3. Benchmark NYUv2:
    python -m modal run modal_app.py::run_benchmark --config-path configs/nyuv2_cloud.yaml
"""
import os

import modal

APP_NAME = "mamba-unet-comparison"
app = modal.App(APP_NAME)

# ---------------------------------------------------------------------------
# Persistent storage: dataset + checkpoints survive across container restarts
# ---------------------------------------------------------------------------
cityscapes_volume = modal.Volume.from_name("cityscapes-data", create_if_missing=True)
nyuv2_volume = modal.Volume.from_name("nyuv2-data", create_if_missing=True)
ckpt_volume = modal.Volume.from_name("cityscapes-ckpts", create_if_missing=True)

VOLUMES = {
    "/data/cityscapes": cityscapes_volume,
    "/data/nyuv2": nyuv2_volume,
    "/ckpts": ckpt_volume,
}

# ---------------------------------------------------------------------------
# 1. Download Image (Lightweight CPU image — fast build, no CUDA or Rust needed)
# ---------------------------------------------------------------------------
download_image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("pip>=24.0", "wheel", "setuptools")
    .pip_install("datasets>=2.14.0", "tqdm>=4.66.0", "numpy<2.0.0")
    .add_local_file("download_nyuv2.py", remote_path="/workspace/download_nyuv2.py")
)

# ---------------------------------------------------------------------------
# 2. CUDA Image for GPU Training & Benchmarking
# ---------------------------------------------------------------------------
cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "build-essential", "clang")
    .pip_install("pip>=24.0", "wheel", "setuptools")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "numpy<2.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "tensorboard>=2.15.0",
        "wandb",
        "ninja>=1.11.0",
        "packaging>=23.0",
        "transformers==4.41.2",
    )
    .run_commands(
        # build causal-conv1d first (mamba-ssm depends on it at import time)
        "pip install causal-conv1d>=1.4.0 torch==2.4.0 --no-build-isolation",
        # then mamba-ssm's selective-scan CUDA kernel
        "pip install mamba-ssm>=2.2.2 torch==2.4.0 --no-build-isolation",
    )
    .add_local_dir(".", remote_path="/workspace", ignore=["data", "checkpoints", "outputs", ".git"])
)

GPU_TYPE = "L4"  # 24GB VRAM


@app.function(
    image=download_image,
    volumes=VOLUMES,
    timeout=60 * 45,  # 45 minutes
)
def download_nyuv2():
    """Downloads official MTAN NYUv2 dataset from Hugging Face directly into /data/nyuv2 volume."""
    import sys
    sys.path.insert(0, "/workspace")
    from download_nyuv2 import prepare_nyuv2

    print("[modal_app.py] Starting NYUv2 MTAN dataset download into /data/nyuv2...")
    prepare_nyuv2("/data/nyuv2")
    nyuv2_volume.commit()
    print("[modal_app.py] NYUv2 dataset successfully downloaded and committed to nyuv2-data volume!")


@app.function(
    image=cuda_image,
    gpu=GPU_TYPE,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=60 * 60 * 6,  # 6 hours
    memory=32768,
)
def run_training(
    config_path: str = "configs/nyuv2_cloud.yaml",
    model: str = "mamba_unet_v3",
    epochs: int | None = None,
    task: str | None = None,
    weighting: str | None = None,
    dataset: str | None = None,
):
    import subprocess
    import sys

    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    # Sanity check the CUDA-built mamba kernel is actually importable in this container
    try:
        from mamba_ssm.modules.mamba_simple import Mamba  # noqa: F401
        print("[modal_app.py] mamba_ssm CUDA kernel import OK")
    except Exception as e:
        print(f"[modal_app.py] WARNING: mamba_ssm import failed ({e}); "
              f"MambaUNet will silently use the pure-PyTorch fallback mixer.")

    cmd = [sys.executable, "train.py", "--config", config_path, "--model", model]
    if dataset is not None:
        cmd += ["--dataset", dataset]
    if epochs is not None:
        cmd += ["--epochs", str(epochs)]
    if task is not None:
        cmd += ["--task", task]
    if weighting is not None:
        cmd += ["--weighting", weighting]

    print(f"[modal_app.py] running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)

    ckpt_volume.commit()  # persist checkpoints written to CKPT_MOUNT
    if result.returncode != 0:
        raise RuntimeError(f"train.py exited with code {result.returncode}")


@app.function(
    image=cuda_image,
    gpu=GPU_TYPE,
    volumes=VOLUMES,
    timeout=60 * 30,
)
def run_benchmark(config_path: str = "configs/nyuv2_cloud.yaml", model: str | None = None):
    import subprocess
    import sys

    os.chdir("/workspace")
    cmd = [sys.executable, "benchmark.py", "--config", config_path]
    if model is not None:
        cmd += ["--model", model]
    print(f"[modal_app.py] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    ckpt_volume.commit()


@app.function(
    image=cuda_image,
    volumes=VOLUMES,
    timeout=60 * 5,
)
def read_checkpoint(ckpt_path: str = "/ckpts/nyuv2/mamba_unet_v2_multi_best.pt"):
    import torch
    import os
    import json
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found at: {ckpt_path}")
        return
    data = torch.load(ckpt_path, map_location="cpu")
    print(f"\n=== Checkpoint: {ckpt_path} ===")
    print(f"Best Epoch:  {data.get('epoch')}")
    print(f"Best Metric: {data.get('best_metric'):.4f}")
    if "val_metrics" in data:
        print("\nFull Val Metrics at Best Epoch:")
        for k, v in data["val_metrics"].items():
            if isinstance(v, float):
                print(f"  {k:<20}: {v:.4f}")
            else:
                print(f"  {k:<20}: {v}")
    print("=" * 45)
    ckpt_volume.commit()


@app.local_entrypoint()
def main(
    config: str = "configs/nyuv2_cloud.yaml",
    model: str = "mamba_unet_v3",
    epochs: int = None,
    task: str = "multi",
    weighting: str = None,
    dataset: str = None,
):
    """
    Entry point for `modal run modal_app.py`.
    Examples:
        python -m modal run modal_app.py::download_nyuv2
        python -m modal run modal_app.py --config configs/nyuv2_cloud.yaml --model unet --task multi --epochs 40
        python -m modal run modal_app.py --config configs/nyuv2_cloud.yaml --model mamba_unet_v2 --task multi --epochs 40
        python -m modal run modal_app.py --config configs/nyuv2_cloud.yaml --model mamba_unet_v3 --task multi --epochs 40
        python -m modal run modal_app.py::run_benchmark --config-path configs/nyuv2_cloud.yaml
    """
    run_training.remote(
        config_path=config,
        model=model,
        epochs=epochs,
        task=task,
        weighting=weighting,
        dataset=dataset,
    )
