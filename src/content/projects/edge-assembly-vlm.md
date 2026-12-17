---
title: 'Edge Assembly VLM: Shop-Floor Video Understanding & Quantization (Qwen3-VL-4B)'
titleDe: 'Edge Assembly VLM: Industrielle Videoverarbeitung & Quantisierung (Qwen3-VL-4B)'
summary: 'End-to-end factory video understanding and quantized edge VLM pipeline built on Qwen3-VL-4B-Instruct with YOLO11 + ByteTrack ROI tracking, class-balanced multi-frame LoRA fine-tuning, INT8/NF4 quantization diagnosis, and official IKEA-Bench evaluation.'
summaryDe: 'End-to-End-Pipeline für industrielle Montage-Videoanalyse auf Basis von Qwen3-VL-4B-Instruct mit YOLO11 + ByteTrack ROI-Tracking, klassenbalanciertem Multi-Frame-LoRA-Fine-Tuning, INT8/NF4-Quantisierungsanalyse und offizieller IKEA-Bench-Evaluation.'
period: 'Nov – Dec 2026'
periodDe: 'Nov. – Dez. 2026'
role: 'AI Engineer & Author'
roleDe: 'AI Engineer & Autor'
status: 'Completed'
metrics: '+14.5 pts Acc (3.0× random), 4.7× Macro-F1 lift (8.7% → 40.5%), INT8 retains 95.9% BF16 Acc · 100% JSON valid'
metricsDe: '+14,5 Pkt. Genauigkeit (3,0× Zufall), 4,7× Macro-F1-Steigerung (8,7 % → 40,5 %), INT8 erhält 95,9 % der BF16-Genauigkeit · 100 % valides JSON'
tags: ['Qwen3-VL-4B', 'YOLO11', 'ByteTrack', 'LoRA / QLoRA', 'INT8 / NF4 Quantization', 'PyTorch', 'Computer Vision']
repoUrl: 'https://github.com/guohere/edge-assembly-vlm'
featured: true
order: 4
---

## Overview

**Edge Assembly VLM** is a complete shop-floor video understanding and quantization pipeline built around **`Qwen/Qwen3-VL-4B-Instruct`** on the `Ryenhails/ikea-bench` procedural assembly benchmark. It combines real-time workstation/hand ROI tracking with class-balanced multi-frame LoRA adaptation, systematic edge quantization benchmarking (`BF16` vs. `INT8` vs. `NF4` vs. `QLoRA`), token log-probability reliability gating, and official 1,623-question leaderboard evaluation.

![Annotated Shop-Floor Assembly Demo with ByteTrack ROI and Confidence Gate](https://raw.githubusercontent.com/guohere/edge-assembly-vlm/main/assets/factory_demo.gif)

## Pipeline Architecture

1. **Leakage-Free Temporal Clip Builder:** Extracts `T = 8` uniform frames per clip with explicit text–timestamp alignment (`t = 0.0s .. 3.5s`), video-ID-isolated train/val/test splits, class-balanced train oversampling, and look-alike procedural step pair discovery.
2. **Workstation & Hand ROI Tracker:** Pairs **YOLO11n + ByteTrack** with YCrCb hand-skin / frame-difference motion fusion and zero-phase EMA smoothing for stable workstation cropping.
3. **Multi-Frame LoRA + Visual Merger Fine-Tuning:** Trains `Qwen3-VL-4B-Instruct` in BF16 (415M ViT frozen, `visual.merger` + LLM LoRA `r = 16`) with assistant-only loss masking and crash-resilient checkpointing.
4. **Edge Quantization & Reliability Gating:** Benchmarks steady-state peak VRAM and warm-up-excluded latency across `BF16`, `LLM.int8()`, and `NF4 INT4`, paired with a token log-probability abstention gate (`AURC = 0.508`) and 13 CPU unit/schema integration tests.

## Benchmark Results (NVIDIA A100-40GB, 55 Held-Out Clips / 14 Unseen Videos)

| Model Variant | Overall Acc (%) | Macro-F1 (%) | Look-Alike Acc (%) | JSON Valid (%) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Baseline (7 classes) | 14.3 | 14.3 | 14.3 | - | - |
| `zero_shot_bf16` | 29.1 | 21.1 | 27.7 | 100.0 | 8.93 |
| `finetuned_bf16` | **43.6** | **40.5** | **46.8** | **100.0** | 8.94 |
| `finetuned_int8` *(LLM.int8)* | **41.8** | **38.3** | **44.7** | **100.0** | ~5.0 |
| `finetuned_int4` *(Naive All-NF4)* | 27.3 | 26.2 | 29.8 | 100.0 | **3.38** |

![4-Panel Assembly Step Confusion Matrix](https://raw.githubusercontent.com/guohere/edge-assembly-vlm/main/assets/confusion_matrix.png)

## Key Engineering Findings

1. **Solving Majority-Class Collapse (`4.7×` Macro-F1 Gain):** Unweighted SFT with verbose summaries collapsed to `8.7%` Macro-F1. Capping summaries to `≤ 12` words, adding class-balanced oversampling, and adapting `visual.merger` lifted Macro-F1 to **`40.5%`** and Look-Alike Pair Accuracy by **+19.1 pts** (`27.7% → 46.8%`).
2. **Root-Cause Diagnosis of 4-Bit VLM Collapse:** Building `inspect_quantized_layers()` uncovered that in `transformers v5`, `llm_int8_skip_modules=["visual"]` missed Qwen3-VL’s nested `model.visual` path, accidentally quantizing all **104 ViT + projector layers** to 4-bit NF4 (`-16.3 pts` accuracy). Fixing the skip list verified exact mixed-precision partitioning (`104` ViT layers in BF16, `252` LLM layers in INT4), and native **4-bit QLoRA** converged cleanly (`eval_loss: 0.3128 → 0.1715`).
3. **INT8 Sweet Spot:** `LLM.int8()` retained **95.9% of BF16 accuracy** (`41.8%` vs. `43.6%`) and **94.6% of Macro-F1** (`38.3%` vs. `40.5%`) with **100.0% JSON schema validity**.
