---
title: 'Edge Assembly VLM'
titleDe: 'Edge Assembly VLM'
summary: 'Shop-floor assembly video understanding with Qwen3-VL-4B, YOLO11 + ByteTrack ROI tracking, multi-frame LoRA fine-tuning, and BF16 / INT8 / NF4 quantization benchmarking on IKEA-Bench.'
summaryDe: 'Industrielle Montage-Videoanalyse mit Qwen3-VL-4B, YOLO11 + ByteTrack ROI-Tracking, Multi-Frame-LoRA-Fine-Tuning und BF16-/INT8-/NF4-Quantisierungs-Benchmarks auf IKEA-Bench.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'AI Engineer & Author'
roleDe: 'AI Engineer & Autor'
status: 'Completed'
metrics: '+14.5 pts Acc (3.0x random), 4.7x Macro-F1 lift (8.7% to 40.5%), INT8 retains 95.9% BF16 Acc · 100% JSON valid'
metricsDe: '+14,5 Pkt. Genauigkeit (3,0x Zufall), 4,7x Macro-F1-Steigerung (8,7 % auf 40,5 %), INT8 hält 95,9 % der BF16-Genauigkeit'
tags: ['Qwen3-VL-4B', 'YOLO11', 'ByteTrack', 'INT8 / QLoRA', 'PyTorch']
repoName: 'guohere/edge-assembly-vlm'
repoUrl: 'https://github.com/guohere/edge-assembly-vlm'
demoUrl: 'https://guohere.github.io/edge-assembly-vlm/'
coverImage: 'https://raw.githubusercontent.com/guohere/edge-assembly-vlm/master/assets/factory_demo.gif'
coverAlt: 'Annotated shop-floor assembly video demo with YOLO11 + ByteTrack ROI tracking and confidence gating'
coverBg: 'dark'
featured: true
order: 5
---

## Overview

**Edge Assembly VLM** is a complete shop-floor video understanding and quantization pipeline built around **`Qwen/Qwen3-VL-4B-Instruct`** on the `Ryenhails/ikea-bench` procedural assembly benchmark. It combines real-time workstation and hand ROI tracking with class-balanced multi-frame LoRA adaptation, edge quantization benchmarking (`BF16` vs. `INT8` vs. `NF4` vs. `QLoRA`), and token log-probability reliability gating.

Explore the interactive demos and quantization analysis on the **[project website](https://guohere.github.io/edge-assembly-vlm/)**.

## Pipeline Architecture

1. **Leakage-Free Temporal Clip Builder:** Extracts `T = 8` uniform frames per clip with explicit timestamp alignment (`t = 0.0s .. 3.5s`), video-ID-isolated train/val/test splits, and class-balanced oversampling.
2. **Workstation & Hand ROI Tracker:** Pairs **YOLO11n + ByteTrack** with YCrCb hand-skin and motion fusion plus zero-phase EMA smoothing for stable workstation cropping.
3. **Multi-Frame LoRA + Visual Merger Fine-Tuning:** Trains `Qwen3-VL-4B-Instruct` in BF16 (415M ViT frozen, `visual.merger` + LLM LoRA `r = 16`) with assistant-only loss masking.
4. **Edge Quantization & Reliability Gating:** Benchmarks steady-state peak VRAM and latency across `BF16`, `LLM.int8()`, and `NF4 INT4`, paired with a token log-probability abstention gate (`AURC = 0.508`).

## Benchmark Results (NVIDIA A100-40GB, 55 Held-Out Clips / 14 Unseen Videos)

| Model Variant | Overall Acc (%) | Macro-F1 (%) | Look-Alike Acc (%) | JSON Valid (%) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Baseline (7 classes) | 14.3 | 14.3 | 14.3 | - | - |
| `zero_shot_bf16` | 29.1 | 21.1 | 27.7 | 100.0 | 8.93 |
| `finetuned_bf16` | **43.6** | **40.5** | **46.8** | **100.0** | 8.94 |
| `finetuned_int8` *(LLM.int8)* | **41.8** | **38.3** | **44.7** | **100.0** | ~5.0 |
| `finetuned_int4` *(Naive All-NF4)* | 27.3 | 26.2 | 29.8 | 100.0 | **3.38** |

![4-Panel Assembly Step Confusion Matrix](https://raw.githubusercontent.com/guohere/edge-assembly-vlm/master/assets/confusion_matrix.png)
