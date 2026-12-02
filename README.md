# Cityscapes Semantic Segmentation: CNN U-Net vs Mamba-UNet

Comparative study of a classical CNN U-Net against a State-Space-Model (Mamba)
based U-Net on the **downsampled MTAN Cityscapes** dataset
(`lorenmt/mtan`, ~651 MB, 128x256 pre-resized `.npy` tensors).

Designed to be developed/debugged on a **4GB VRAM laptop (RTX 3050 Ti)** and
trained at full scale on **Modal (L4/T4, 24GB/16GB VRAM)**.

---

## 1. Directory Structure

```
cityscapes-seg/
├── README.md
├── requirements.txt
├── requirements-cloud.txt        # adds mamba-ssm / causal-conv1d (CUDA build)
├── configs/
│   ├── local.yaml                 # tiny batch, tiny model, AMP, grad-accum
│   └── cloud.yaml                 # full batch, full model, Modal L4/T4
├── src/
│   ├── data/
│   │   └── dataset.py             # MTAN Cityscapes .npy Dataset/DataLoader
│   ├── models/
│   │   ├── blocks.py              # shared conv blocks + Vision-Mamba (SS2D) block
│   │   ├── unet.py                # classical CNN U-Net
│   │   └── mamba_unet.py          # Mamba-UNet (SSM encoder/bottleneck)
│   └── utils/
│       ├── losses.py              # CE + Dice hybrid loss
│       ├── metrics.py             # mIoU, param count, FPS benchmark
│       └── config.py              # yaml config loader + dataclass
├── train.py                       # single entrypoint, config-driven
├── benchmark.py                   # compares both models: mIoU / params / FPS
├── scripts/
│   └── download_data.sh           # fetch + unzip MTAN cityscapes
└── modal_app.py                   # Modal deployment (image build + L4 training)
```

## 2. Dataset layout expected (MTAN `lorenmt/mtan` cityscapes)

After extraction you get (this loader auto-detects either):

```
cityscapes/
├── train/
│   ├── image/       0.npy, 1.npy, ...      # (H, W, 3) float, 0..1 or 0..255
│   ├── label_7/      0.npy, ...             # (H, W) int, 7-class coarse labels
│   ├── label_19/      0.npy, ...            # (H, W) int, 19-class fine labels (if present)
│   └── depth/        0.npy, ...             # (H, W) float (unused here)
└── val/
    └── ... (same layout)
```

The MTAN preprocessing resizes Cityscapes to **128x256**. The loader in
`src/data/dataset.py` is layout-agnostic: it globs `image/*.npy`, and pairs
each with the corresponding label file by matching the numeric stem, so it
works whether you have `label_7` or `label_19` (7-class is the common
MTAN multi-task benchmark split; set `num_classes` in the config to match
whichever directory you have).

Run `scripts/download_data.sh` to fetch and unpack the archive into
`data/cityscapes/`.

## 3. Local (4GB VRAM) vs Cloud (L4/T4) strategy

| | Local (RTX 3050 Ti, 4GB) | Cloud (Modal L4, 24GB) |
|---|---|---|
| batch size | 2 (configs/local.yaml) | 16–32 (configs/cloud.yaml) |
| grad accumulation | 8 steps (effective batch 16) | 1 step |
| AMP | on (`torch.autocast` + `GradScaler`) | on |
| base channels | 16 (U-Net), d_model=48 (Mamba) | 64 (U-Net), d_model=192 (Mamba) |
| image size | 128x256 (native MTAN size) | 128x256 |
| mamba-ssm | **fallback mode** (pure PyTorch bidirectional scan, no compiled CUDA kernel — `mamba-ssm` wheel build is impractical on a 4GB laptop / long compile) | real `mamba_ssm.Mamba` CUDA kernels |
| purpose | correctness debugging, shape checks, overfit-one-batch sanity test | full training runs, real mIoU numbers |

The Mamba block (`src/models/blocks.py::VisionMambaBlock`) auto-detects
whether `mamba_ssm` is importable and CUDA is available; otherwise it drops
back to a pure-PyTorch selective-scan-free approximation (`nn.GRU`-based
bidirectional sequence mixer) so **the exact same code runs locally and in
the cloud** — only the internal sequence-mixing op changes.

## 4. mamba-ssm / causal-conv1d integration

`mamba-ssm` ships custom CUDA kernels (`selective_scan_cuda`) built against a
specific `torch`+`cuda` ABI, and `causal-conv1d` is a required companion
kernel. Building from source needs `nvcc` matching the installed torch CUDA
version and takes several minutes — not something to do inside a 4GB laptop
dev loop. Strategy:

- **Local**: don't install `mamba-ssm` at all. `blocks.py` catches the
  `ImportError` and uses the GRU fallback automatically — you can still
  debug the full U-shaped architecture, tensor shapes, loss, and training
  loop.
- **Cloud (Modal)**: `modal_app.py`'s `modal.Image` installs prebuilt wheels
  where possible, and falls back to `pip install mamba-ssm --no-build-isolation`
  with `ninja` + matching `torch` already present in the image (build order
  matters: torch first, then causal-conv1d, then mamba-ssm).

## 5. Quickstart

```bash
# local debug run (tiny model, tiny batch, CPU or 4GB GPU)
python train.py --config configs/local.yaml --model unet
python train.py --config configs/local.yaml --model mamba_unet

# opt-in: inverse-frequency class weights on top of the CE+Dice hybrid loss
python train.py --config configs/local.yaml --model unet --use_class_weights

# resume an interrupted run from its last checkpoint
python train.py --config configs/local.yaml --model unet --resume checkpoints/unet_last.pt

# compare both architectures (mIoU / params / FPS), also saves a bar-chart
# comparison to outputs/logs/benchmark_plot.png
python benchmark.py --config configs/local.yaml

# full cloud run
modal run modal_app.py --config configs/cloud.yaml --model mamba_unet
```

## 6. Vision-Mamba scan directions

`mamba_scan_directions` (2 or 4, in the config) controls how many 1D sweeps
each `VisionMambaBlock` runs over the flattened feature map:

- **2** (row-major forward + reversed) — cheaper, used in `configs/local.yaml`
  since it's ~1.5x fewer params and ~1.7x faster than 4-direction in the
  pure-PyTorch fallback mixer, keeping laptop dev loops fast.
- **4** (adds column-major forward + reversed) — closer to VMamba's SS2D,
  used in `configs/cloud.yaml` where the real `mamba_ssm` CUDA kernel and
  L4 VRAM budget can absorb the extra cost.
