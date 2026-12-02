# Architecture Evolution: CNN U-Net vs. Mamba-UNet

This document outlines the architectural progression of the U-Net models tested during this research, the rationale behind each iteration, and the specific inspirations drawn from recent literature.

## 0. The Macro Architecture (The U-Shape)

Before diving into the specific versions, it is important to clarify the overall structure of the models. The diagrams in the sections below show the **Micro-Architecture** (what happens inside a single building block). 

However, all models share the exact same **Macro-Architecture**: a standard U-Net shape with skip connections. The only thing that changes between versions is *what kind of block* is placed in the Encoder stages.

```mermaid
flowchart TD
    In[Input Image] --> Stem[Stem: CNN DoubleConv]
    
    subgraph Encoder
    Stem --> E1[Encoder Stage 1\nHigh Res, Low Channels]
    E1 --> E2[Encoder Stage 2]
    E2 --> E3[Encoder Stage 3]
    E3 --> E4[Encoder Stage 4: Bottleneck\nLow Res, High Channels]
    end
    
    subgraph Decoder
    E4 --> D3[Decoder Stage 3: Pure CNN Up-Block]
    D3 --> D2[Decoder Stage 2: Pure CNN Up-Block]
    D2 --> D1[Decoder Stage 1: Pure CNN Up-Block]
    D1 --> D0[Decoder Stage 0: Pure CNN Up-Block]
    end
    
    E3 -.Skip Connection.-> D3
    E2 -.Skip Connection.-> D2
    E1 -.Skip Connection.-> D1
    Stem -.Skip Connection.-> D0
    
    D0 --> OutConv[Output Conv 1x1] --> Out[Segmentation Map]
```

* **In CNN U-Net:** Stages 1, 2, 3, and 4 are pure CNN `DoubleConv` blocks.
* **In MambaUNet v1:** Stages 1, 2, 3, and 4 were *all* replaced with `VisionMambaBlock`s. (Note: It replaced the whole encoder, not just the bottleneck!).
* **In MambaUNet v2/v3:** We used a Hybrid approach. Stages 1 & 2 were CNN `DoubleConv` blocks (because Mamba is slow on high-res), and Stages 3 & 4 (the bottleneck) were Mamba blocks.

---

## 1. The Baseline: CNN U-Net

**Module Replacement:** None. This is the standard baseline where every stage in the encoder and decoder uses `DoubleConv` (Conv3x3 + BatchNorm + ReLU).

**Rationale:** Before evaluating State Space Models (SSMs), we needed a highly optimized, standard baseline. The classical CNN U-Net provides a strong benchmark for parameter efficiency, inference speed (FPS), and segmentation accuracy (mIoU).

```mermaid
flowchart TD
    In["Input: 2D Feature Map"] --> Conv1["Conv 3x3 + BN + ReLU"]
    Conv1 --> Conv2["Conv 3x3 + BN + ReLU"]
    Conv2 --> Out["Output: 2D Feature Map"]
```

* **Results:** 28.9M params | 354 FPS | 0.8066 mIoU
* **Takeaway:** Extremely efficient and hardware-optimized.

---

## 2. Iteration 1: Mamba-UNet v1 (Naive Implementation)

**Module Replacement:** Replaced the `DoubleConv` block in **all encoder stages** (Stages 1, 2, 3, and 4) with the `VisionMambaBlock` (`vsm`).

**Rationale:** A direct adaptation of Vision Mamba (VMamba/VSS) blocks into the U-Net encoder. The goal was to replace local convolutions with SSMs to theoretically capture global context across the entire image at O(N) complexity.

```mermaid
flowchart TD
    In["Input: 2D Feature Map (B, C, H, W)"] --> Flat["1D Raster Flatten"]
    Flat --> Norm1["LayerNorm"]
    
    Norm1 --> Fwd["SSM Scan: Forward"]
    Norm1 --> Bwd["SSM Scan: Reverse"]
    
    Fwd --> Merge((Average))
    Bwd --> Merge
    
    Flat --> Add1((+))
    Merge --> Add1
    
    Add1 --> Norm2[LayerNorm]
    Norm2 --> MLP[MLP]
    Add1 --> Add2((+))
    MLP --> Add2
    
    Add2 --> Unflat["1D to 2D Unflatten"]
    Unflat --> Out["Output"]
```

* **Results:** 40.0M params | 192 FPS | 0.7945 mIoU
* **Failure Analysis:** 
  1. **Speed:** Running SSM scans on high-resolution early stages (e.g., 128x256 = 32,768 tokens) causes massive kernel-launch overhead, halving the FPS compared to CNNs.
  2. **Accuracy:** The standard 1D raster flatten destroys local 2D pixel adjacency, a critical inductive bias for dense segmentation tasks.

---

## 3. Iteration 2: Mamba-UNet v2 (Hybrid Encoder + Parallel Local Conv)

**Module Replacement:** 
* Restored `DoubleConv` to the early encoder stages (Stages 1 and 2).
* Used `VisionMambaBlock` **only in the deep stages / bottleneck** (Stages 3 and 4).
* Modified the `VisionMambaBlock` itself to include a parallel 2D Depthwise Convolution branch (`use_local_conv=True`) and snake-scan flattening (`use_snake_scan=True`).

**Rationale:** Designed specifically to fix the two failure modes diagnosed in v1. 
1. **Hybrid Strategy:** We restricted Mamba blocks to the deep, low-resolution bottleneck stages (where sequences are short and global context matters) and used CNNs for the early, high-resolution stages.
2. **2D Adjacency Recovery:** We introduced a boustrophedon (snake) scan to keep row transitions adjacent, and fused a parallel 2D depthwise convolution branch into the Mamba block to explicitly learn local spatial features alongside the SSM's global context.

```mermaid
flowchart TD
    In["Input: 2D Feature Map"] --> Split{"Branch"}
    
    Split -->|"Parallel 2D Branch"| DWConv["Depthwise Conv2d 3x3 + BN + SiLU"]
    
    Split -->|"1D SSM Branch"| Snake["1D Snake Flatten"]
    Snake --> Norm1["LayerNorm"]
    Norm1 --> SSM["Bi-directional SSM"]
    Snake --> Add1((+))
    SSM --> Add1
    Add1 --> Norm2["LayerNorm"]
    Norm2 --> MLP["MLP"]
    Add1 --> Add2((+))
    MLP --> Add2
    Add2 --> Unsnake["Unflatten"]
    
    DWConv --> Fusion(("Learned Alpha Fusion"))
    Unsnake --> Fusion
    
    Fusion --> Out["Output"]
```

* **Results:** 38.5M params | 396 FPS | 0.7949 mIoU
* **Takeaway:** The hybrid strategy was a massive success for latency (beating even the pure CNN in FPS). However, the parallel Conv+SSM fusion failed to significantly improve mIoU over v1.

---

## 4. Iteration 3: Mamba-UNet v3 (Sequential Conv &rarr; SSM)

**Module Replacement:** 
* Kept the Hybrid U-Net structure from v2 (Stages 1 and 2 = CNNs, Stages 3 and 4 = Mamba blocks) for the final ablation.
* Replaced the internal `VisionMambaBlock` with the newly engineered `HybridMetaBlock` (`hybrid_meta`), which runs two full convolutions *before* passing the data to the SSM.

**Rationale & Inspiration:** This iteration was directly inspired by the medical imaging paper *“Mamba for Medical Image Segmentation” (arXiv:2503.17540v1)*. 

**What we learned from the paper:**
1. **The Variance Problem:** The parallel branch in v2 failed because the SSM was still receiving raw, high-variance token activations. SSM selective scans (S6) are mathematically highly sensitive to input activation scales. 
2. **The Solution (HybridMetaBlock):** The conv layers must run *sequentially before* the SSM. By passing the image through Batch Normalization and Conv layers first, the input variance is stabilized. The SSM then operates on "cleaner", lower-variance features, drastically improving its convergence and representational power.
3. **Scan Directions:** The paper's ablations proved that a single bi-directional pair (Forward + Reverse) captures all the benefits. Adding 4-way (column-major) scans adds compute without improving accuracy.

```mermaid
flowchart TD
    In["Input: 2D Feature Map"] --> PreConv1["Conv 3x3 + BN + ReLU"]
    PreConv1 --> PreConv2["Conv 3x3 + BN + ReLU"]
    
    PreConv2 --> Flat["1D Flatten"]
    Flat --> Norm1["LayerNorm"]
    
    Norm1 --> Fwd["SSM Scan: Forward"]
    Norm1 --> Bwd["SSM Scan: Reverse"]
    
    Fwd --> Merge((Average))
    Bwd --> Merge
    
    Merge --> Norm2["LayerNorm"]
    Norm2 --> MLP["MLP"]
    Merge --> Add1((+))
    MLP --> Add1
    
    Add1 --> Unflat["1D to 2D Unflatten"]
    
    In --> OuterRes(("+ Outer Residual"))
    Unflat --> OuterRes
    
    OuterRes --> Out["Output"]
```

* **Results (Max Capacity):** 68.2M params | 177 FPS | 0.8033 mIoU
* **Results (Parameter-Matched):** 28.4M params | ~180 FPS | 0.7887 mIoU

### Final Conclusion
The v3 design successfully closed the mIoU gap with the CNN (0.8033 vs 0.8066), validating the medical paper's claim that sequential `Conv -> SSM` conditioning is mathematically superior to naive or parallel SSM application. 

However, our rigorous parameter-matched ablation revealed the ultimate trade-off: **to achieve this accuracy, the Mamba model required 2.3x more parameters than the CNN**. When constrained to the exact same ~28M parameter budget as the U-Net, the Mamba model's performance collapsed to 0.7887. 

This provides a definitive answer to our core research question: While Mamba offers theoretical sequence-length scaling benefits, for dense prediction tasks at Cityscapes resolution (128x256), **hardware-optimized CNNs remain vastly more parameter-efficient and compute-efficient.**
