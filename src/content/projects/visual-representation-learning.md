---
title: 'Visual Representation Lab'
titleDe: 'Visual Representation Lab'
summary: 'Controlled PyTorch + timm benchmark comparing ConvNeXt-Tiny, DINOv2+Reg, and SigLIP 2 across linear probing, k-NN, fine-tuning, one-class MVTec-AD anomaly detection, and corruption drift.'
summaryDe: 'Kontrollierter PyTorch- + timm-Benchmark für ConvNeXt-Tiny, DINOv2+Reg und SigLIP 2 in Linear Probing, k-NN, Fine-Tuning, One-Class-MVTec-AD-Anomalieerkennung und Korruptions-Drift.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'ML Engineer & Author'
roleDe: 'ML Engineer & Autor'
status: 'Completed'
metrics: 'DINOv2 leads MVTec-AD (0.9302 AUROC) & Aircraft (66.8%) · SigLIP 2 leads DTD (85.4%) & screw defects (0.891)'
metricsDe: 'DINOv2 führt bei MVTec-AD (0,9302 AUROC) & Aircraft (66,8 %) · SigLIP 2 führt bei DTD (85,4 %) & Schrauben-Defekten (0,891)'
tags: ['DINOv2', 'SigLIP 2', 'ConvNeXt', 'MVTec-AD', 'PyTorch']
repoName: 'guohere/visual_representation_learning'
repoUrl: 'https://github.com/guohere/visual_representation_learning'
coverImage: 'https://raw.githubusercontent.com/guohere/visual_representation_learning/master/assets/figures/mvtec_benchmark.png'
coverAlt: 'MVTec-AD one-class industrial anomaly detection benchmark comparing ConvNeXt-Tiny, DINOv2-Small+Reg, and SigLIP 2-Base'
coverBg: 'light'
featured: true
order: 7
---

## Overview

**Visual Representation Lab** is a controlled benchmark comparing three foundational vision representation families (**ConvNeXt-Tiny** supervised CNN, **DINOv2-Small+Reg** self-supervised ViT, and **SigLIP 2-Base** image-text contrastive ViT) under identical data splits, probing protocols, and corruption stress tests.

> Read the full architectural comparison and analysis in the **[Visual Representation Learning Blog Post](/blog/visual-representation-learning-convnext-dinov2-siglip2/)**.

## Key Empirical Findings (Colab GPU)

| Backbone | Paradigm | FGVC-Aircraft Linear | DTD Fine-Tune | MVTec-AD Mean AUROC (Mahal) | Blur Retention (Aircraft) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** (`28M`) | Supervised CNN | 53.3% | 80.7% | 0.9237 | 77.9% |
| **DINOv2-Small+Reg** (`22M`) | Self-Supervised ViT | **66.8%** | 81.8% | **0.9302** | **97.8%** |
| **SigLIP 2-Base** (`86M`) | Contrastive ViT | 64.1% | **85.4%** | 0.9237 | 84.0% |

![Imagenette embedding drift and anisotropy paradox across ConvNeXt, DINOv2, and SigLIP 2](https://raw.githubusercontent.com/guohere/visual_representation_learning/master/assets/figures/imagenette_anisotropy_paradox.png)
