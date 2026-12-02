"""
Typed config object loaded from YAML. Keeps train.py / benchmark.py /
modal_app.py all reading the exact same schema so local <-> cloud configs
are drop-in swaps.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import yaml


@dataclass
class Config:
    # --- data ---
    data_root: str = "data/cityscapes"
    dataset: str = "cityscapes"        # "cityscapes" | "nyuv2"
    nyuv2_tasks: list = field(default_factory=lambda: ["seg", "depth", "normals"])
    num_classes: int = 7
    img_height: int = 128
    img_width: int = 256
    ignore_index: int = 255
    num_workers: int = 2

    # --- training ---
    batch_size: int = 2
    grad_accum_steps: int = 8          # effective batch = batch_size * grad_accum_steps
    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 1e-4
    amp: bool = True
    device: str = "cuda"               # falls back to cpu automatically if unavailable
    seed: int = 42
    ckpt_dir: str = "checkpoints"
    log_dir: str = "outputs/logs"
    log_every: int = 20
    val_every: int = 1
    grad_clip_norm: float = 1.0
    early_stop_patience: int = 0

    # --- loss ---
    ce_weight: float = 0.5
    dice_weight: float = 0.5

    # --- model: shared ---
    model: str = "unet"                # "unet" | "mamba_unet"
    task: str = "seg"                  # "seg" | "depth" | "normals" | "multi"
    num_tasks: int = 2                 # 2 for Cityscapes (seg+depth), 3 for NYUv2 (seg+depth+normals)
    weighting: str = "uniform"         # "uniform" | "dwa" | "uncertainty" | "adamtnet"
    in_channels: int = 3

    # --- model: CNN U-Net ---
    unet_base_channels: int = 16       # 16 locally, 64 in the cloud
    unet_depth: int = 4

    # --- model: Mamba-UNet ---
    mamba_d_model: int = 48            # 48 locally, 192 in the cloud
    mamba_depth: int = 4
    mamba_d_state: int = 16
    mamba_expand: int = 2
    mamba_scan_directions: int = 2     # 2 (row fwd+rev) or 4 (+ column fwd+rev, closer to VMamba)
    force_mamba_fallback: bool = False # force pure-pytorch mixer even if mamba_ssm is importable
    # v2 improvements
    mamba_use_local_conv: bool = True  # parallel 2D depthwise conv branch in each VisionMambaBlock
    mamba_use_snake_scan: bool = True  # boustrophedon row ordering (every row-boundary is vertically adjacent)
    mamba_n_cnn_stages: int = 2        # first N encoder stages use CNN; rest use Mamba (0=all-Mamba, depth=all-CNN)
    mamba_block_type: str = "vsm"      # "vsm" (v1/v2 VisionMambaBlock) | "hybrid_meta" (v3 sequential Conv→SSM)

    # --- loss: class weighting ---
    use_class_weights: bool = False    # inverse-frequency CE weights (src/utils/losses.py), opt-in

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        return Config(**raw)


if __name__ == "__main__":
    # Round-trip sanity check ONLY — writes to a scratch path, never touches
    # configs/local.yaml or configs/cloud.yaml, so running this doesn't
    # clobber the tuned project configs.
    import argparse
    parser = argparse.ArgumentParser(description="Config save/load round-trip smoke test")
    parser.add_argument("--out", default="configs/_roundtrip_check.yaml",
                         help="scratch path to write/read back; defaults to a throwaway file")
    args = parser.parse_args()

    cfg = Config()
    cfg.save(args.out)
    reloaded = Config.load(args.out)
    assert asdict(cfg) == asdict(reloaded), "round-trip mismatch!"
    print(f"Config round-trip OK ({args.out})")
