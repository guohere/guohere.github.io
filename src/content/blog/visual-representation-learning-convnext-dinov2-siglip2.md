---
title: 'ConvNeXt vs. DINOv2 vs. SigLIP 2: Probing Visual Representations Across Fine-Grained, Texture, and Industrial OOD Benchmarks'
titleDe: 'ConvNeXt vs. DINOv2 vs. SigLIP 2: Visuelle Repräsentationen im Vergleich bei Feinklassifikation, Textur & industrieller Anomalieerkennung'
description: 'A first-principles architectural guide and empirical benchmark of three vision representation paradigms (Supervised CNN ConvNeXt, Self-Supervised ViT DINOv2+Reg, and Contrastive ViT SigLIP 2), exposing the Anisotropy Paradox, corruption leaderboard flips, and why robotics VLAs like OpenVLA fuse DINOv2 + SigLIP.'
descriptionDe: 'Eine fundierte Architektur-Einführung und empirische Benchmark-Studie dreier Vision-Paradigmen (Supervised CNN ConvNeXt, Self-Supervised ViT DINOv2+Reg und Contrastive ViT SigLIP 2), inklusive Anisotropie-Paradoxon, Korruptions-Robustheit und Lehren für Robotik-VLAs wie OpenVLA.'
pubDate: 2026-12-11
category: 'Projects'
tags: ['Computer Vision', 'DINOv2', 'SigLIP 2', 'ConvNeXt', 'OOD Detection', 'VLA']
featured: true
---

Choosing a vision encoder is one of the highest-leverage decisions in modern computer vision and Vision-Language-Action (VLA) robotics. Yet on standard ImageNet-style leaderboards, almost every strong pretrained backbone saturates above `99%`, hiding massive differences in **embedding geometry**, **spatial layout sensitivity**, **anomaly calibration**, and **corruption robustness**.

To separate these paradigms systematically, I built **[`visual_representation_learning`](https://github.com/guohere/visual_representation_learning)**: a controlled `224×224` representation probing, one-class anomaly detection, and corruption stress-testing lab (plus an interactive Gradio/UMAP explorer) comparing three fundamentally different vision encoders across **Imagenette**, **FGVC-Aircraft (100 variants)**, **DTD (47 textures)**, and **MVTec-AD (5 industrial defect categories)**.

---

## 1. Foundations: Three Vision Representation Paradigms (Architecture, Pros & Cons)

Before looking at numbers, it helps to understand **how** these three models are built and trained, because nearly every empirical quirk we observed later traces directly back to their inductive biases and training objectives.

### 1.1 ConvNeXt-Tiny: Modernized Supervised CNN (`convnext_tiny.fb_in22k_ft_in1k`)
- **Architecture & Training:** Introduced by Meta AI (*CVPR 2022*), **ConvNeXt** takes a classic hierarchical ResNet and modernizes it with Vision Transformer design choices (a `4×4` patchify stem, large **`7×7` depthwise convolutions**, inverted bottleneck MLPs, `LayerNorm`, and `GELU`), while remaining a **100% pure CNN**. This checkpoint is trained with **supervised class labels** (`ImageNet-22k → ImageNet-1k`).
- **Pros:** Strong built-in spatial locality and translation equivariance; fast, edge-friendly inference; excels when objects are well-aligned and defects are crisp local structures.
- **Cons:** Supervised cross-entropy causes **intra-class collapse**, where the encoder learns to discard fine-grained visual variations that aren’t needed to separate ImageNet classes. Local high-frequency filters also degrade sharply under blur and sensor noise.

### 1.2 DINOv2-Small+Reg: Self-Supervised ViT with Registers (`vit_small_patch14_reg4_dinov2.lvd142m`)
- **Architecture & Training:** A compact Vision Transformer (`14×14` patches, ~22M params) trained on `142M` curated images (`LVD-142M`) with **zero text captions or class labels**. It combines image-level self-distillation (DINO) with patch-level masked image modeling (iBOT) and KoLeo feature-spread regularization so embeddings fill the hypersphere evenly. The **`reg4`** upgrade (*ICLR 2024*) appends **4 learnable register tokens** during forward passes so the ViT has a clean global scratchpad instead of stuffing global context into high-norm artifact patches.
- **Pros:** Preserves rich **dense geometry, object parts, and spatial layout**; forms a well-spread, isotropic embedding manifold that stays remarkably stable under blur, noise, and low light.
- **Cons:** No native zero-shot language alignment; global pooled features remain sensitive to **360° global rotation**; aggressive high-LR fine-tuning on small datasets can distort its carefully learned pretrained geometry.

### 1.3 SigLIP 2-Base: Language-Aligned Contrastive ViT (`vit_base_patch16_siglip_224.v2_webli`)
- **Architecture & Training:** Google DeepMind’s **SigLIP 2** (*Feb 2025*) is the vision backbone family powering modern VLAs like **PaliGemma, SmolVLA, and $\pi_0$**. Starting from SigLIP v1’s pairwise sigmoid image–text contrastive loss on `WebLI`, SigLIP 2 unifies three training signals into one `ViT-Base` (`16×16` patches): **(1) Sigmoid contrastive alignment**, **(2) LocCa** autoregressive captioning & referring-expression localization, and **(3) SILC/TIPS** EMA self-distillation + masked prediction.

![SigLIP 2 Unified Training Architecture](https://paper-assets.alphaxiv.org/figures/2502.14786/x1.png)

*Figure 1: SigLIP 2 combines SigLIP v1’s pairwise sigmoid image–text loss with LocCa autoregressive captioning/localization and SILC/TIPS EMA self-distillation. Source: Tschannen et al., [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786).*

- **Pros:** Strongest out-of-the-box semantic concepts and zero-shot/k-NN transfer; learns exceptional **viewpoint and 360° rotation invariance** from web-scale image–text pairs.
- **Cons:** Contrastive vision–language training compresses embeddings into an **anisotropic "narrow cone"** (making raw cosine distance poorly calibrated), and language supervision still shows a **spatial-rearrangement blind spot** (swapped wires or misplaced pins often describe the same words!).

### Summary Comparison

| Dimension | **ConvNeXt-Tiny** *(Supervised CNN)* | **DINOv2-Small+Reg** *(Self-Supervised ViT)* | **SigLIP 2-Base** *(Contrastive ViT)* |
| :--- | :--- | :--- | :--- |
| **Supervision Signal** | ImageNet-22k → 1k class labels | Pure visual SSL (DINO + iBOT + KoLeo) | Image–text sigmoid + LocCa + SILC/TIPS |
| **Inductive Bias** | Local hierarchical receptive fields | Dense patch geometry & spatial structure | Semantic concepts & viewpoint invariance |
| **Key Strength** | Fast baseline; aligned structural anomalies; gains most from fine-tuning | Corruption robustness (`95–99%` retention), fine-grained linear probe, layout OOD | Zero-shot k-NN semantics, texture categories, 360° rotation invariance |
| **Main Blind Spot** | Intra-class collapse; high-frequency blur/noise sensitivity | 360° global rotation (pooled); small-data high-LR fine-tuning | Narrow-cone anisotropy (OOD false alarms); spatial-layout swaps |

---

## 2. Experimental Protocol (`visual_representation_learning`)

All three backbones were evaluated on Colab GPUs (`Tesla T4` for Imagenette; `NVIDIA L4` for FGVC-Aircraft, DTD, and MVTec-AD) using identical splits, controlled `224×224` input resolution, deterministic `severity = 2` corruptions (`blur`, `noise`, `low_light`, `crop`), and three structured probing suites:

1. **Adaptation Ladder (`src/experiments/probing.py`):** Compares **0-param weighted k-NN** → **Linear Probe** → **PyTorch `last_block` Fine-Tuning**.
2. **Normal-Only One-Class Anomaly Detection (`src/experiments/one_class.py`):** Fits **Mahalanobis Distance (Ledoit-Wolf shrinkage covariance)**, **k-NN Cosine Density (`k=5`)**, and **One-Class SVM (RBF)** strictly on normal training embeddings (zero anomalies seen during fit).
3. **Corruption Drift & False-Alarm Calibration (`src/experiments/robustness.py`):** Measures raw cosine drift $1 - \cos(z_{\text{clean}}, z_{\text{corrupt}})$, linear-probe accuracy retention, and **Normal False-Alarm Rate** (the fraction of corrupted *normal* images crossing the 95th-percentile clean Mahalanobis threshold):

```python
# Core one-class calibration & corruption false-alarm test (one_class.py & robustness.py)
lw = LedoitWolf().fit(Z_normal_train)                           # shrinkage covariance Σ^-1
score = lambda Z: mahalanobis_sq(Z, mean=lw.location_, prec=lw.precision_)

clean_scores   = score(Z_normal_val_clean)
corrupt_scores = score(Z_normal_val_corrupt)

thresh_95        = percentile(clean_scores, 95)                 # 5% clean FPR operating point
false_alarm_rate = mean(corrupt_scores > thresh_95)             # % normal images flagged as OOD!
z_shift          = (mean(corrupt_scores) - mean(clean_scores)) / std(clean_scores)
cosine_drift     = mean(1.0 - sum(Z_clean * Z_corrupt, axis=-1))
```

---

## 3. Empirical Results Across Four Benchmarks

### 3.1 Imagenette & The Anisotropy Paradox

On coarse natural objects (`Imagenette`, 10 classes), all three models saturate near `99.1%–99.7%` clean accuracy and `0.992–1.000` far-OOD AUROC. The real surprise appears when we compare **raw cosine drift** against **calibrated OOD false-alarm rate** under blur and Gaussian noise:

![Imagenette Raw Cosine Drift vs Normal False-Alarm Rate](https://raw.githubusercontent.com/guohere/visual_representation_learning/master/assets/figures/imagenette_anisotropy_paradox.png)

*Figure 2: **The Anisotropy Paradox on Imagenette.** Looking only at raw cosine drift (left), SigLIP 2 appears twice as stable as DINOv2 under blur (`0.24` vs. `0.43`). Once calibrated against the normal manifold (right), SigLIP 2 triggers **`100%` OOD false alarms (`+4.63σ`)** under blur and **`77%` (`+2.85σ`)** under noise.*

| Backbone | k-NN (`0` params) | Linear Probe | Fine-Tune (`last_block`, 3 ep) | Blur Retention | Blur Drift | Blur False-Alarm (`z`-shift) | Noise Retention | Noise False-Alarm (`z`-shift) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `99.6%` | **`99.7%`** | `98.9%` *(overfit)* | `85.9%` | `0.555` | `55%` (`+2.13σ`) | `98.3%` | **`18%`** (`+1.01σ`) |
| **DINOv2-Small+Reg** | `99.1%` | `98.8%` | `98.8%` | **`91.9%`** | `0.426` | `55%` (`+2.36σ`) | **`98.6%`** | `23%` (`+1.08σ`) |
| **SigLIP 2-Base** | `99.5%` | **`99.7%`** | **`99.7%`** | `87.4%` | **`0.241`** | **`100%`** (`+4.63σ`) | `93.6%` | **`77%`** (`+2.85σ`) |

**Why does this happen?** Contrastive vision–language models pack all image embeddings tightly inside a narrow cone of the hypersphere. Because pairwise distances inside that cone are tiny, a seemingly small raw cosine shift (`0.241`) ejects embeddings **`+4.63` standard deviations** off the normal manifold, turning a slightly blurry camera frame into a `100%` false-alarm storm!

---

### 3.2 Fine-Grained Recognition: FGVC-Aircraft (100 Variants)

To break ImageNet saturation, we tested **FGVC-Aircraft** (100 visually similar aircraft variants requiring subtle wing, fuselage, and engine geometry):

![FGVC-Aircraft Adaptation Regimes and Corruption Robustness](https://raw.githubusercontent.com/guohere/visual_representation_learning/master/assets/figures/aircraft_benchmark.png)

*Figure 3: FGVC-Aircraft adaptation regimes (left) and linear-probe accuracy under corruptions (right).*

| Backbone | k-NN (`0.07s`) | Linear Probe (`~11s`) | Fine-Tune `last_block` (`5 ep`) | Blur Acc (Ret.) | Noise Acc (Ret.) | Low-Light Acc (Ret.) | Crop Acc (Ret.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `34.2%` | `53.3%` | `57.3%` *(+4.0)* | `41.5%` (`77.9%`) | `38.5%` (`72.3%`) | `50.3%` (`94.3%`) | `40.9%` (`76.6%`) |
| **DINOv2-Small+Reg** | `43.5%` | **`66.8%`** | `62.7%` *(-4.1)* | **`65.3%`** (**`97.8%`**) | **`62.7%`** (`93.8%`) | **`63.4%`** (`94.9%`) | **`49.4%`** (`74.0%`) |
| **SigLIP 2-Base** | **`53.7%`** | `64.1%` | **`64.7%`** *(+0.6)* | `53.9%` (`84.0%`) | `60.3%` (**`94.0%`**) | `62.4%` (**`97.3%`**) | `48.7%` (`75.9%`) |

Three crisp patterns jump out:
1. **Supervised collapse hurts frozen CNNs:** ConvNeXt starts far behind in 0-param k-NN (`34.2%` vs. SigLIP 2’s `53.7%`), and gains the most from `last_block` fine-tuning (`+4.0%`).
2. **DINOv2-Small+Reg dominates fine-grained linear probing & blur:** With only ~22M parameters, DINOv2 leads Linear Probe (`66.8%`) and retains **`97.8%`** of its accuracy under blur (`65.3%` vs. ConvNeXt’s `41.5%` / `77.9%` retention).
3. **Fine-tuning isn’t automatically free:** On small-data 30-shot-per-class Aircraft, `last_block` fine-tuning at `lr = 3e-4` actually **degraded DINOv2 by `-4.1%`** (`66.8% → 62.7%`) by disrupting its dense pretrained features.

---

### 3.3 Surface Texture Bias: DTD (47 Describable Textures)

**DTD** probes pure surface patterns (*striped, knitted, cracked, pitted*) with no canonical object shapes, closely mirroring industrial surface inspection:

![DTD Clean Adaptation and Corruption Leaderboard Flip](https://raw.githubusercontent.com/guohere/visual_representation_learning/master/assets/figures/dtd_benchmark.png)

*Figure 4: On clean DTD textures, SigLIP 2 leads by `+5.0%` (`84.2%` vs. `79.2%`), but under blur and Gaussian noise **DINOv2 flips the leaderboard** and overtakes SigLIP 2 by `+5.7` to `+7.2` percentage points.*

| Backbone | k-NN (`0.1s`) | Linear Probe (`~11s`) | Fine-Tune `last_block` (`5 ep`) | Blur Acc (Ret.) | Noise Acc (Ret.) | Low-Light Acc (Ret.) | Crop Acc (Ret.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `75.3%` | `78.5%` | `80.7%` | `65.9%` (`83.9%`) | `72.7%` (`92.7%`) | `74.7%` (`95.3%`) | `76.3%` (`97.3%`) |
| **DINOv2-Small+Reg** | `79.6%` | `79.2%` | `81.8%` | **`75.6%`** (**`95.5%`**) | **`77.1%`** (**`97.3%`**) | `77.9%` (**`98.4%`**) | `79.0%` (**`99.7%`**) |
| **SigLIP 2-Base** | **`79.8%`** | **`84.2%`** | **`85.4%`** | `68.4%` (`81.2%`) | `71.4%` (`84.8%`) | **`79.9%`** (`94.9%`) | **`81.3%`** (`96.7%`) |

Notice how cleanly **language supervision helps on clean semantic textures** (SigLIP 2 hits `85.4%` fine-tuned because words like *"honeycombed"* or *"crosshatched"* live directly in web captions), yet **DINOv2 maintains `95.5%–99.7%` retention across every single corruption**, beating SigLIP 2 by `+7.2 pp` under blur and `+5.7 pp` under noise!

---

### 3.4 Real Industrial Near-OOD: MVTec-AD (5 Categories, Normal-Only Fit)

Finally, we tested real manufacturing anomaly detection across 5 **MVTec-AD** categories covering distinct failure physics (`bottle` broken glass, `carpet` fabric defects, `cable` swapped wires, `transistor` misplaced leads, and `screw` micro-scratches under 360° rotation):

![MVTec-AD Per-Category AUROC and Mean AUROC by Detector](https://raw.githubusercontent.com/guohere/visual_representation_learning/master/assets/figures/mvtec_benchmark.png)

*Figure 5: MVTec-AD image-level AUROC across 5 industrial defect categories (left) and mean AUROC across three normal-only one-class detectors (right).*

#### Mean Across 5 Categories by Detector
| Backbone | Mahalanobis (Ledoit-Wolf) AUROC / FPR@95 | k-NN Density (`k=5`) AUROC / FPR@95 | One-Class SVM (RBF) AUROC / FPR@95 |
| :--- | :---: | :---: | :---: |
| **ConvNeXt-Tiny** | `0.9237` / `27.9%` | `0.8998` / `37.0%` | `0.8284` / `53.9%` |
| **DINOv2-Small+Reg** | **`0.9302`** / **`25.2%`** | **`0.9025`** / `45.6%` | `0.8427` / `57.6%` |
| **SigLIP 2-Base** | `0.9237` / `30.5%` | `0.8861` / `43.0%` | **`0.8447`** / **`45.6%`** |

#### Per-Category Image-Level AUROC (Mahalanobis / k-NN Density)
| MVTec-AD Category | Defect Physics | ConvNeXt | DINOv2 | SigLIP 2 |
| :--- | :--- | :---: | :---: | :---: |
| **`bottle`** | Broken glass / contamination | `0.999` / `0.992` | **`1.000`** / **`0.998`** | `0.995` / `0.995` |
| **`carpet`** | Fabric texture defect | `0.992` / `0.980` | `0.982` / `0.969` | **`1.000`** / **`0.997`** |
| **`cable`** | Swapped wires / global layout | `0.911` / `0.890` | **`0.939`** / **`0.892`** | `0.860` / `0.802` |
| **`transistor`** | Misplaced / damaged lead (structure) | **`0.943`** / **`0.928`** | `0.939` / `0.897` | `0.873` / `0.778` |
| **`screw`** | Micro-scratches under 360° rotation | `0.772` / `0.710` | `0.791` / `0.757` | **`0.891`** / **`0.858`** |

---

## 4. Five Practical Engineering Lessons (And Why OpenVLA Fuses DINOv2 + SigLIP)

1. **Never trust raw cosine drift alone for OOD safety monitoring:** Because contrastive encoders like SigLIP 2 live in a narrow cone, always normalize drift against the covariance of the normal manifold (e.g., Mahalanobis distance or empirical normal percentiles).
2. **Shrinkage-regularized Mahalanobis is a free lunch over k-NN & OC-SVM:** On MVTec-AD, **Ledoit-Wolf Mahalanobis** beat isotropic k-NN by `+2.4` to `+3.8` AUROC and RBF One-Class SVM by `+8.0` to `+9.5` AUROC across *every* backbone, slashing FPR@95%TPR by up to `20` percentage points.
3. **Clean benchmarks hide corruption rank-flips:** SigLIP 2 wins clean DTD by `+5.0%`, yet DINOv2 wins blurred/noisy DTD by `+5.7%` to `+7.2%`, which is critical for factories, outdoor robots, and dusty edge cameras.
4. **Only fine-tune when frozen features genuinely underfit:** High-LR `last_block` fine-tuning helped supervised ConvNeXt (`+4.0%` on Aircraft) and DTD textures (`+1.2%` to `+2.6%`), but *hurt* DINOv2 on low-shot Aircraft (`-4.1%`).
5. **Empirical proof of why OpenVLA concatenates DINOv2 + SigLIP:** MVTec-AD makes their complementarity unmistakable:
   - **SigLIP 2** shines when **semantics and 360° viewpoint invariance** matter (`screw: 0.891`, `carpet: 1.000`, `DTD: 85.4%`), but struggles on **spatial rearrangement** (`cable: 0.860`, `transistor: 0.873`).
   - **DINOv2** anchors **dense spatial geometry and visual corruption stability** (`cable: 0.939`, `transistor: 0.939`, `97.8%` Aircraft blur retention), while missing language alignment and 360° invariance (`screw: 0.791`).
   - Fusing both patch streams gives a robotic VLA policy semantic grounding **without** losing geometric precision.

---

## References & Original Sources

- **Project Repository & Interactive Explorer:** [github.com/guohere/visual_representation_learning](https://github.com/guohere/visual_representation_learning)
- **ConvNeXt:** Liu et al., *A ConvNet for the 2020s* (CVPR 2022, [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)) · [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)
- **DINOv2:** Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* (TMLR 2024, [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)) · [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
- **ViT Register Tokens (`+Reg`):** Darcet et al., *Vision Transformers Need Registers* (ICLR 2024, [arXiv:2309.16588](https://arxiv.org/abs/2309.16588))
- **SigLIP & SigLIP 2:** Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (ICCV 2023, [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)); Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786))
- **Dual-Encoder Robotics VLA Motivation:** Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model* (CoRL 2024, [arXiv:2406.09246](https://arxiv.org/abs/2406.09246))
- **Shrinkage Covariance & Benchmarks:** Ledoit & Wolf (2004), *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices* ([JMVA](https://doi.org/10.1016/S0047-259X(03)00096-4)); **FGVC-Aircraft** (Maji et al., [arXiv:1306.5151](https://arxiv.org/abs/1306.5151)); **DTD** (Cimpoi et al., CVPR 2014); **MVTec-AD** (Bergmann et al., CVPR 2019); **timm** ([huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models))
