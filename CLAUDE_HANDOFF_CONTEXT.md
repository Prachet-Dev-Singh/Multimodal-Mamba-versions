# Research Project Handoff Context: CNN U-Net vs. Mamba-UNet vs. MTMamba (Multi-Task Dense Scene Understanding)

> **Purpose of this document:** Provide a complete, self-contained technical briefing so a new AI engineering/research session (Claude) has full awareness of the project goals, both codebases, every architecture in our comparison tables, verified benchmark results, infrastructure setups (Modal & Kaggle), known caveats, and next upgrade paths.

---

## 1. Project Overview & Research Objective

This research investigates **State Space Models (SSMs / Mamba)** versus classical **Convolutional Neural Networks (CNNs)** and **Transformer/Foundation Backbones** on dense multi-task pixel prediction benchmarks:
1. **Cityscapes MTAN** (`lorenmt/mtan` downsampled): $128 \times 256$ resolution, **7 semantic classes** (`flat`, `construction`, `object`, `nature`, `sky`, `human`, `vehicle`), **2 tasks** (Semantic Segmentation + Depth Estimation), **2,975 train / 500 val images**.
2. **NYUv2 MTAN** (`lorenmt/mtan` / Hugging Face `tanganke/nyuv2` mirror): $288 \times 384$ resolution, **13 indoor semantic classes** (`bed`, `books`, `ceiling`, `chair`, `floor`, `furniture`, `objects`, `painting`, `sofa`, `table`, `tv`, `wall`, `window`), **3 tasks** (Semantic Segmentation + Metric Depth Estimation + 3D Surface Normals), **795 train / 654 val scenes**.

### Non-Negotiable Scientific Constraints
* **Strict Epoch Parity (Supervisor Requirement):** Models must be compared using epoch-aligned training budgets rather than arbitrary fixed iteration counts across mismatched batch sizes.
* **100% Authentic Metrics Only:** Every reported metric must come directly from actual training/evaluation logs or saved checkpoints. Unmeasured cells must remain blank (`—`), never guessed or extrapolated.
* **Parameter Transparency:** Parameter counts are measured directly from instantiated PyTorch models and reported alongside accuracy so architectural gains are separated from parameter scaling.
* **Standardized Benchmark Schema:** All comparison tables track `Loss`, `mIoU`, `Overall IoU`, `Pixel Acc`, `Abs Rel (%)`, `RMSE`, `Normals Mean Deg` (on NYUv2), `Best Epoch`, `Total Params`, and `Params (M)`.

---

## 2. Repository & Infrastructure Topology

There are **two separate codebases** on disk, trained on two cloud platforms:

| Aspect | Codebase 1: `CNN_vs_Mamba_UNet` (Custom Lightweight Models) | Codebase 2: `MTMamba` (Foundation Backbone Models) |
| :--- | :--- | :--- |
| **Local Path** | `c:\Users\prach\Downloads\CNN_vs_Mamba_UNet` | `c:\Users\prach\Downloads\MTMamba` |
| **GitHub Status** | **On GitHub:** `https://github.com/Prachet-Dev-Singh/Multimodal-Mamba-versions` *(public, `main`)* | **On GitHub:** `https://github.com/Prachet-Dev-Singh/MTMamba-MTAN` *(public, `main`, synced)* |
| **Architectures** | `unet`, `mamba_unet` (v1), `mamba_unet_v2`, `mamba_unet_v3` (+ `MultiTask*` variants) | `MTMamba` with `Swin-Large` and `ResNet-50` backbones + CTM decoder |
| **Compute Platform** | **Modal** (`modal_app.py`), `1× NVIDIA L4 (24 GB VRAM)`, 32 GB RAM | **Kaggle**, `2× NVIDIA T4 (15–16 GB VRAM each)`, DDP |
| **Environment** | CUDA 12.1.1, PyTorch 2.4.0, `causal-conv1d>=1.4.0`, `mamba-ssm>=2.2.2`, `transformers==4.41.2` | Micromamba Python 3.10, PyTorch + CUDA 11.8, `numpy<2.0`, `mmsegmentation==1.2.2` |
| **WandB Projects** | `cityscapes-mamba` (Cityscapes), `nyuv2-mamba` (NYUv2) | `MTMamba-Cityscapes`, `MTMamba-NYUv2` |
| **Modal Profile/Volumes**| Active profile: `prachet-cool-guy`; Volumes: `cityscapes-data`, `nyuv2-data`, `cityscapes-ckpts` (stored under `/ckpts/nyuv2`) | N/A (trained on Kaggle; `mtmamba_modal.py` also exists in repo) |

---

## 3. Architectures in the Comparison Tables (Full Technical Specs)

All custom U-Net variants share a 4-stage downsampling encoder + 4-stage upsampling decoder with skip connections. What evolves across iterations is the **encoder building block** and **multi-task decoder branching**.

### A. Classical CNN U-Net (`unet` / `MultiTaskUNet`)
* **Files:** `src/models/unet.py`, `src/models/blocks.py`
* **Encoder:** Stem `DoubleConv(3 -> base)` + 4 `Down` stages (`MaxPool2d(2)` + `DoubleConv`). With `unet_base_channels=64, unet_depth=4`, channel widths are `[64, 128, 256, 512, 1024]`.
* **Decoder & Multi-Task Design:**
  * Single-task `UNet`: 4 bilinear `Up` stages + `OutConv(64, out_channels)`.
  * `MultiTaskUNet` (`num_tasks=2` on Cityscapes): Shares the `self.ups` decoder trunk across segmentation and depth, forking only at the final `1×1` heads (`out_seg`, `out_depth`) $\rightarrow$ `28,949,128` params.
  * `MultiTaskUNet` (`num_tasks=3` on NYUv2): Keeps shared `self.ups` for Seg+Depth and adds an independent `self.ups_normals` decoder branch + `out_normals` (`3` channels) $\rightarrow$ **`39,051,153` params (39.05 M)**.

### B. Mamba-UNet v1 (`MambaUNet` — Naive All-SSM Baseline)
* **Files:** `src/models/mamba_unet.py`, `src/models/blocks.py`
* **Encoder:** Full-res CNN stem (`DoubleConv`), followed by 4 `MambaStage`s (`patch_merge` stride-2 `2×2` conv + 2× `VisionMambaBlock` with raster flatten, no local DWConv branch).
* **Why it was superseded:** Running SSM scans at high spatial resolutions (up to 32k tokens) caused high latency (~192 FPS vs 354 FPS for CNN), and 1D raster flattening broke 2D pixel adjacency (`0.7945` mIoU vs CNN `0.8066`). Kept for backward compatibility.

### C. Mamba-UNet v2 (`MambaUNetV2` / `MultiTaskMambaUNetV2` — Parallel Hybrid + Snake Scan)
* **Files:** `src/models/mamba_unet.py`, `src/models/blocks.py`
* **Cloud Channel Schedule:** `d_model=32, depth=4, expand=2, d_state=16` $\rightarrow$ `[32, 64, 128, 256, 512]`.
* **Hybrid Encoder Split (`mamba_n_cnn_stages=2`):**
  * **Stem + Stages 0–1:** Pure 2D CNN (`DoubleConv` / `MaxPool2d + DoubleConv`), preserving speed and local 2D inductive bias on high-resolution feature maps.
  * **Stages 2–3 (Bottleneck):** `VisionMambaBlock` with three fixes:
    1. **Deep-only SSM:** Short sequence lengths for fast selective scan.
    2. **Parallel 2D Depthwise Conv Branch (`use_local_conv=True`):** `_DepthwiseConvBranch` (`DWConv2d 3×3 -> BN -> SiLU`) runs in parallel on the 2D grid and fuses with bidirectional SSM via a learned clamped scalar $\alpha \in [0, 1]$: $\alpha \cdot \text{SSM}(x) + (1 - \alpha) \cdot \text{DWConv}(x)$.
    3. **Boustrophedon / Snake Scan (`use_snake_scan=True`):** Odd rows are reversed (`_snake_flatten` / `_snake_unflatten`) so row-boundary transitions connect vertically adjacent pixels.
* **Multi-Task Decoders:** Unlike `MultiTaskUNet`, `MultiTaskMambaUNetV2` gives **every task a completely independent CNN `Up` decoder branch** (`ups_seg`, `ups_depth`, and `ups_normals` when `num_tasks >= 3`).
* **Parameter Counts:** Cityscapes 2-task: `19,180,972` (**19.18 M**); NYUv2 3-task: `21,707,829` (**21.71 M**).

### D. Mamba-UNet v3 (`MambaUNetV3` / `MultiTaskMambaUNetV3` — Sequential Conv $\rightarrow$ SSM Meta Block)
* **Files:** `src/models/mamba_unet.py`, `src/models/blocks.py`
* **Inspiration:** *arXiv:2503.17540v1* ("Mamba for Medical Image Segmentation").
* **Cloud Channel Schedule:** `d_model=32, depth=4, n_cnn_stages=2` $\rightarrow$ `[32, 64, 128, 256, 512]` *(Note: `MambaUNetV3.__init__` defaults `n_cnn_stages=0`, so `n_cnn_stages=2` must be passed explicitly via config/train.py)*.
* **Core Block (`HybridMetaBlock`):**
  * Runs **two sequential `ConvBNReLU` layers first** (`self.conv_pre`) on the 2D feature map to stabilize activation variance before flattening into tokens.
  * Applies a single **bi-directional SSM pair** (`fwd` + `bwd` averaged; raster flatten, `scan_directions=2` always).
  * Applies `LayerNorm + MLP`, unflattens to 2D, and wraps the entire Conv $\rightarrow$ SSM $\rightarrow$ MLP block in a **single outer residual** (`x + inner`).
* **Multi-Task Decoders:** Independent CNN `Up` decoder branches per task (`ups_seg`, `ups_depth`, `ups_normals`).
* **Parameter Counts (`n_cnn_stages=2`):** Cityscapes single-task: `28.44M`; Cityscapes 2-task: `31,586,216` (**31.59 M**); NYUv2 3-task: `33,493,553` (**33.49 M**).

### E. Legacy `mTAN Baseline`
* Reported in Part 1 (`33,415,206` params) from the `lorenmt/mtan` architecture (SegNet + task-specific attention modules) for Cityscapes reference.

### F. Foundation MTMamba Framework (`MTMamba` — ResNet-50 & Swin-Large)
* **Files:** `MTMamba/models/MTMamba.py`, `MTMamba/models/CTM.py`, `MTMamba/models/utils.py`, `MTMamba/models/resnet_backbone.py`, `MTMamba/utils/common_config.py`
* **Paper:** Lin et al., *MTMamba: Enhancing Multi-Task Dense Scene Understanding by Mamba-Based Decoders* (ECCV 2024 / TPAMI 2025).
* **Backbones:**
  * **Swin-Large:** `mmseg` `SwinTransformer` (`embed_dims=192`, `depths=(2,2,18,2)`, `num_heads=(6,12,24,48)`, `window_size=8` for Cityscapes $\le 256$ or `12` for NYUv2 $288\times 384$, ImageNet-22K $\rightarrow$ 1K pretrained).
  * **ResNet-50:** `torchvision` ResNet-50 (`num_features=[256, 512, 1024, 2048]`, ImageNet-1K pretrained).
* **Decoder:** Across 3 coarse-to-fine stages, each task gets `PatchExpand` + skip `Linear` concatenation + `2× STMBlock` (4-way `SS2D`) + shared `1× CTMBlock` (Cross-Task Mamba: concatenates all tasks along channels into `op_share` 4-way `SS2D`, then blends shared features $x$ with task-specific `SS2D` features $x_t$ via a learned sigmoid gate $g = \sigma(\text{in\_proj}_t(z))$: $g \odot x + (1-g) \odot x_t$), followed by `FinalPatchExpand_X4` + `1×1 Conv2d` + bilinear upsampling.
* **Parameter Counts:**
  * Cityscapes 2-task: Swin-Large = `252,097,916` (252.10 M), ResNet-50 = `123,175,496` (123.18 M).
  * NYUv2 3-task: ResNet-50 = `171,942,481` (171.94 M); Swin-Large = not instantiated locally (`mmseg` missing on Windows; strictly $> 252.10\text{ M}$ due to added 3rd task decoder).

---

## 4. Complete Verified Benchmark Tables

### Part 1: Cityscapes MTAN — Without MTAN Losses (Initial Cloud Baselines)
*(128×256, 7 classes, 500 val images)*

| Model Name | Task | Loss | mIoU ↑ | Overall IoU ↑ | Pixel Acc ↑ | Abs Rel (%) ↓ | RMSE ↓ | Best Epoch | Total Params | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mamba-v2-depth** | Depth | 0.0136 | — | — | — | 23.2693 | 0.0265 | — | **16,654,181** | 16.65 M |
| **Mamba-v2-combined** | Combined | — | 0.7726 | 0.9397 | — | 29.7454 | 0.0258 | — | **19,180,972** | 19.18 M |
| **Mamba-v2-seg** | Segmentation | 0.2125 | 0.7766 | — | 0.9392 | — | — | — | **16,654,379** | 16.65 M |
| **Mamba-v3-combined** | Combined | -2.6729 | 0.7851 | 0.9424 | — | 23.5940 | 0.0249 | — | **31,586,216** | 31.59 M |
| **Mamba-v3-combined-adamtnet** | Combined | 0.8108 | 0.4648 | 0.8215 | — | 27.6078 | 0.0270 | — | **31,586,216** | 31.59 M |
| **Mamba-v3-depth** | Depth | 0.0140 | — | — | — | 26.1400 | 0.0263 | — | **28,439,905** | 28.44 M |
| **Mamba-v3-seg** | Segmentation | 0.1851 | 0.7790 | — | 0.9392 | — | — | — | **28,440,103** | 28.44 M |
| **mTAN Baseline** | Segmentation | — | 0.7072 | 0.8566 | — | — | — | — | **33,415,206** | 33.42 M |
| **mTAN Baseline** | Depth | — | — | — | — | 134.9987 | 0.0351 | — | **33,415,206** | 33.42 M |

---

### Part 2: Cityscapes MTAN — With MTAN Losses & DWA
*(128×256, 7 classes, Modal L4 GPU, max 200 epochs, early stopping patience=15)*

| Model Name | Task | Loss | mIoU ↑ | Overall IoU ↑ | Pixel Acc ↑ | Abs Rel (%) ↓ | RMSE ↓ | Best Epoch | Total Params | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mamba_unet_v3** | Segmentation | 0.1812 | 0.7867 | 0.8942 | 0.9442 | — | — | 68 | **28,440,103** | 28.44 M |
| **mamba_unet_v3** | Depth | 0.0184 | — | — | — | 7.6844 | 0.0367 | 42 | **28,439,905** | 28.44 M |
| **mamba_unet_v3** | Multi (DWA) | 0.2053 | 0.7627 | 0.8824 | 0.9375 | 9.1401 | 0.0354 | 34 | **31,586,216** | 31.59 M |
| **mamba_unet_v2** | Segmentation | 0.2000 | 0.7653 | 0.8833 | 0.9380 | — | — | 34 | **16,654,379** | 16.65 M |
| **mamba_unet_v2** | Depth | 0.0179 | — | — | — | 7.5707 | 0.0359 | 35 | **16,654,181** | 16.65 M |
| **mamba_unet_v2** | Multi (DWA) | 0.2543 | 0.7740 | 0.8857 | 0.9394 | 8.0570 | 0.0341 | 67 | **19,180,972** | 19.18 M |
| **unet** | Segmentation | 0.1756 | **0.8105** | 0.9026 | 0.9488 | — | — | 74 | **28,949,063** | 28.95 M |
| **unet** | Depth | 0.0169 | — | — | — | **6.6794** | 0.0349 | 57 | **28,948,673** | 28.95 M |
| **unet** | Multi (DWA) | 0.1882 | 0.8103 | **0.9037** | **0.9494** | 19.4266 | 0.0355 | 73 | **28,949,128** | 28.95 M |

---

### Part 3: Cityscapes MTAN — Foundation Backbone Multi-Task Models (MTMamba Framework)
*(128×256, 7 classes, 500 val images, 2× T4 GPUs on Kaggle, 15,000 iters, evaluated with `evaluate_complete.py`)*

| Model Name | Task | Loss | mIoU ↑ | Overall IoU ↑ | Pixel Acc ↑ | Abs Rel (%) ↓ | RMSE ↓ | Best Epoch | Total Params | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MTMamba (Swin-Large)** | Multi (SemSeg + Depth) | **0.2120** | **0.7869** | **0.8953** | **0.9448** | **23.0350** | 0.0241 | Epoch 31 | **252,097,916** | 252.10 M |
| **MTMamba (ResNet-50)** | Multi (SemSeg + Depth) | 0.2153 | 0.7672 | 0.8840 | 0.9384 | 24.5784 | **0.0238** | Epoch 25 | **123,175,496** | 123.18 M |

*Auxiliary Cityscapes metrics:*
* Swin-Large: Log-scheme loss `-6.1405`, Log RMSE `1.3065`, Sq Rel `4.4253`. Class IoUs: `flat` 97.40%, `construction` 85.90%, `object` 42.90%, `nature` 87.66%, `sky` 91.76%, `human` 60.54%, `vehicle` 84.70%.
* ResNet-50: Log-scheme loss `-6.1120`, Log RMSE `1.1720`, Sq Rel `4.3216`. Class IoUs: `flat` 97.13%, `construction` 84.62%, `object` 38.01%, `nature` 85.71%, `sky` 90.19%, `human` 57.69%, `vehicle` 83.69%.

---

### Part 4: NYUv2 MTAN — Multi-Task Benchmark (Seg + Depth + Surface Normals)
*(288×384, 13 classes, 795 train / 654 val scenes)*

| Model Name | Task | Loss | mIoU ↑ | Overall IoU ↑ | Pixel Acc ↑ | Abs Rel (%) ↓ | RMSE ↓ | Normals Mean Deg ↓ | Best Epoch | Total Params | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **unet** | Multi (DWA) | **2.6082** | 0.3716 | **0.4626** | **0.6326** | 28.3032 | 1.0759 | 41.5196° | **Epoch 98** *(of 113)* | 39,051,153 | 39.05 M |
| **mamba_unet_v2** | Multi (DWA) | 2.9284 | 0.3566 | 0.4516 | 0.6222 | 26.6346 | 1.0218 | 41.1961° | **Epoch 83** *(of 98)* | **21,707,829** | **21.71 M** |
| **mamba_unet_v3** | Multi (DWA) | 2.7588 | 0.3533 | 0.4398 | 0.6110 | 24.3315 | 1.0004 | 43.0499° | **Epoch 89** *(of 104)* | 33,493,553 | 33.49 M |
| **MTMamba (ResNet-50)** | Multi (3-Task) | — | 0.4576 | — | — | 18.5028 | 0.6352 | 30.6613° | Epoch 40 *(of 40)* | 171,942,481 | 171.94 M |
| **MTMamba (Swin-Large)** | Multi (3-Task) | — | **0.6529** | — | — | **12.5884** | **0.4777** | **27.9989°** | Epoch 36 *(of 40)* | — *(>252.10 M)* | — |

#### Detailed Authentic NYUv2 Metrics Recorded:
* **CNN U-Net (Multi DWA, Modal L4, 37.3s/ep, effective batch 16):** Best Epoch 98 (early stopped at 113). Log RMSE `1.3298`, Sq Rel `0.3657`, Normals Median `37.1046°`, `<11.25°` `8.33%`, `<22.5°` `26.50%`, `<30°` `39.03%`. Checkpoint: `/ckpts/nyuv2/unet_multi_best.pt`.
* **Mamba-UNet V2 (Multi DWA, Modal L4, 33.8s/ep, effective batch 16):** Best Epoch 83 (early stopped at 98). Log RMSE `1.7305`, Sq Rel `0.3354`, Normals Median `36.7356°`, `<11.25°` `12.65%`, `<22.5°` `29.91%`, `<30°` `40.88%`. Checkpoint: `/ckpts/nyuv2/mamba_unet_v2_multi_best.pt`.
* **Mamba-UNet V3 (Multi DWA, Modal L4, 26.7s/ep, effective batch 16):** Best Epoch 89 (early stopped at 104). Log RMSE `1.8493`, Sq Rel `0.2938`, Normals Median `38.9181°`, `<11.25°` `10.86%`, `<22.5°` `27.32%`, `<30°` `38.02%`. Checkpoint: `/ckpts/nyuv2/mamba_unet_v3_multi_best.pt`.
* **MTMamba (ResNet-50, Kaggle 2× T4, 8.29h, 40 epochs / 16,000 iters, eff batch 2):** Log RMSE `0.2345`, Sq Rel `0.1471`. Class IoUs: `bed` 40.61%, `books` 23.13%, `ceiling` 47.34%, `chair` 49.06%, `floor` 83.06%, `furniture` 49.45%, `objects` 40.38%, `painting` 46.92%, `sofa` 38.36%, `table` 30.38%, `tv` 23.93%, `wall` 73.61%, `window` 48.62%. *(Interactive session ended; checkpoint lost, so Loss / Overall IoU / Pixel Acc are `—`).*
* **MTMamba (Swin-Large, Kaggle 2× T4, 40 epochs / 16,000 iters):** Best Epoch 36 (`best_imp`: `-0.2996`). Log RMSE `0.1687`, Sq Rel `0.0762`. *(Reported via standard meter dict; `Loss`, `Overall IoU`, `Pixel Acc`, and exact 3-task param count require `evaluate_complete.py` + `mmseg` against the saved `.pth.tar` checkpoint if preserved in Kaggle/WandB).*

---

## 5. Key Files & Recent Changes Made

### Inside `c:\Users\prach\Downloads\CNN_vs_Mamba_UNet`
* `src/data/dataset.py`: Added `MTANNYUv2Dataset` (13 classes, metric depth, 3-ch normals with $n_x \to -n_x$ on horizontal flip) and updated `build_dataloaders(cfg)` to dispatch on `cfg.dataset`.
* `src/models/unet.py` & `src/models/mamba_unet.py`: Added optional 3rd decoder (`ups_normals` + `out_normals`) when `num_tasks >= 3` to `MultiTaskUNet`, `MultiTaskMambaUNetV2`, and `MultiTaskMambaUNetV3`.
* `src/models/blocks.py`: Direct `from mamba_ssm.modules.mamba_simple import Mamba` import to avoid `transformers.generation` `GenerateDecoderOnlyOutput` errors when loading real CUDA selective-scan kernels.
* `src/utils/mtan_losses.py`: Added `MTANNormalsLoss` (masked cosine similarity $1 - \cos$) and updated `MTANMultiTaskLoss` to support 3 tasks (`seg`, `depth`, `normals`) with `uniform`, `dwa`, `uncertainty`, and `adamtnet` weighting.
* `src/utils/metrics.py`: Expanded `DepthMetric` (`log_rmse`, `sq_rel`) and added `NormalsMetric` (mean/median angle error + $11.25^\circ, 22.5^\circ, 30^\circ$ thresholds).
* `src/utils/config.py` & `configs/nyuv2_cloud.yaml`: Added `dataset`, `nyuv2_tasks`, `num_tasks` fields; created `configs/nyuv2_cloud.yaml` (`288×384`, `13` classes, `batch_size=4`, `grad_accum_steps=4` for effective batch `16`, `epochs=200`, `early_stop_patience=15`, `weighting=dwa`).
* `train.py` & `benchmark.py`: Full 3-task NYUv2 training, validation logging, early-stopping diagnostics, `val_metrics` checkpoint persistence, and dynamic WandB project naming (`{dataset}-mamba`).
* `modal_app.py` & `download_nyuv2.py`: Split CPU `download_image` (`download_nyuv2`) from `cuda_image` (`transformers==4.41.2`, `mamba-ssm`), mounted `nyuv2-data`, and added `read_checkpoint` utility.
* `scripts/test_nyuv2_setup.py`: Verification script testing config loading, 3-task forward/backward passes at `288×384`, losses, metrics, and parameter counts.

---

## 6. Known Caveats, Subtle Code Details & High-Value Upgrade Opportunities

If the user asks to analyze discrepancies, improve NYUv2 scores, or upgrade architectures, start here:

1. **NYUv2 Invalid Depth Masking Mismatch (`CNN_vs_Mamba_UNet` vs `MTMamba`):**
   * In `MTMamba/data/nyuv2_mtan.py`, invalid Kinect depth (`<= 0.0`) is explicitly remapped to `255.0` so `L1Loss` ignores missing depth holes.
   * In `CNN_vs_Mamba_UNet/src/data/dataset.py`, `MTANNYUv2Dataset` currently loads raw `depth` **without** remapping `dep <= 0` to `255.0`, while `MTANMultiTaskLoss` / `MTANDepthLoss` masks `targets_depth != ignore_index` (`255`) rather than `(targets_depth > 0) & (targets_depth != ignore_index)`. (`DepthMetric` already masks `targets > 0`). Fixing this mask in `dataset.py` and `mtan_losses.py` prevents penalizing invalid zero-depth pixels during training!
2. **Decoder Structural Asymmetry (`MultiTaskUNet` vs `V2`/`V3`):**
   * `MultiTaskUNet` shares one `self.ups` decoder between `seg` and `depth` and only creates a separate trunk (`self.ups_normals`) for the 3rd task, whereas `MultiTaskMambaUNetV2` and `MultiTaskMambaUNetV3` create 3 completely separate full decoder trunks (`ups_seg`, `ups_depth`, `ups_normals`). Unifying or ablating shared vs. split decoders could make comparisons cleaner.
3. **NYUv2 Single-Task Baselines Missing:**
   * Unlike Cityscapes Part 2 (which has `seg`, `depth`, and `multi` runs for `unet`, `v2`, `v3`), NYUv2 Part 4 currently only has `multi (DWA)` runs for `unet`, `v2`, and `v3`. Running single-task (`--task seg`, `--task depth`, `--task normals`) on Modal would quantify negative transfer vs. multi-task gain on NYUv2.
4. **Why Pretrained MTMamba Wins on NYUv2 (37.16% vs 65.29% mIoU):**
   * NYUv2 has only **795 training images** at high visual complexity (13 indoor classes). Training U-Net / Mamba-UNet from random initialization overfits quickly (~epoch 83–98), whereas MTMamba starts from **ImageNet-1K/22K pretrained backbones** (ResNet-50 / Swin-Large) and adds **Cross-Task Mamba (`CTMBlock`)** feature exchange in the decoder.
   * **High-impact upgrade ideas for custom U-Nets:** (a) Use a pretrained CNN/ConvNeXt/VMamba encoder, (b) add Cross-Task Interaction / CTM-like gated fusion in the decoder instead of independent decoders, (c) add stronger data augmentation (random scale/crop + color jitter) to combat the 795-image NYUv2 overfitting bottleneck, (d) add Surface Normals L2-normalization directly on decoder outputs + higher-res supervision.
5. **Missing Metrics Recovery:**
   * **MTMamba Swin-Large NYUv2:** If the `.pth.tar` checkpoint was backed up to Kaggle Output or WandB (`MTMamba-NYUv2`), run `MTMamba/evaluate_complete.py --config configs/mtmamba_nyuv2_mtan_swin.yml --checkpoint <path>` to extract `Loss`, `Overall IoU`, `Pixel Acc`, and print exact 3-task Swin-Large params.
6. **Inference FPS on NYUv2 ($288\times 384$):**
   * `benchmark.py` supports `--config configs/nyuv2_cloud.yaml --model <name>` to benchmark FPS alongside validation metrics, though NYUv2 FPS numbers haven't been collected and tabulated yet.
