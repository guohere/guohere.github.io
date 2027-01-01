---
title: 'Streaming Video-VLM'
titleDe: 'Streaming Video-VLM'
summary: 'Two-speed streaming temporal action segmentation on Assembly101, pairing a 198 FPS SigLIP 2 + DINOv2 + Causal MS-TCN System-1 backbone with entropy-gated Qwen3-VL-4B LoRA refinement.'
summaryDe: 'Zweistufige Streaming-Aktionssegmentierung auf Assembly101: ein 198-FPS-System-1 (SigLIP 2 + DINOv2 + Causal MS-TCN) kombiniert mit entropiegesteuerter Qwen3-VL-4B-LoRA-Verfeinerung.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'AI Engineer & Author'
roleDe: 'AI Engineer & Autor'
status: 'Completed'
metrics: '198 FPS strict 0-lookahead System-1 · 10.85 FPS hybrid at 25% VLM calls · 0.002 ECE at 50% call budget'
metricsDe: '198 FPS mit 0-Lookahead in System-1 · 10,85 FPS Hybrid bei 25 % VLM-Aufrufen · 0,002 ECE bei 50 % Budget'
tags: ['Qwen3-VL-4B', 'SigLIP 2', 'DINOv2', 'Causal MS-TCN', 'LoRA']
repoName: 'guohere/streaming-video-vlm'
repoUrl: 'https://github.com/guohere/streaming-video-vlm'
demoUrl: 'https://guohere.github.io/streaming-video-vlm/'
coverImage: 'https://raw.githubusercontent.com/guohere/streaming-video-vlm/main/docs/assets/assembly101_live_demo.gif'
coverAlt: 'Live Assembly101 overhead video stream with scrolling ground truth and causal temporal action segmentation timelines'
coverBg: 'dark'
featured: true
order: 2
---

## Overview

**Streaming Video-VLM** investigates real-time industrial video understanding on **Assembly101** overhead assembly-station streams: converting continuous video into smooth, low-latency action timelines while quantifying the latency vs. accuracy Pareto frontier.

- **System-1 (Always-On, ~198 FPS on NVIDIA L4, strict 0-lookahead):** Frozen OpenVLA-style dual vision encoder (**SigLIP 2** semantics + **DINOv2** spatial geometry) feeding a **Causal MS-TCN** temporal head.
- **System-2 (Entropy-Gated Escalation):** Invokes a fine-tuned **`Qwen3-VL-4B-Instruct` LoRA** model (with history context, 10x token weighting, and projector LoRA) only on uncertain segments, exposing a smooth accuracy/throughput Pareto curve.

Explore the animated live video demo and interactive timeline breakdowns on the **[project website](https://guohere.github.io/streaming-video-vlm/)**.

## Key Benchmark Results (Assembly101 Test Split)

| Method | VLM Call Rate | MoF Acc (%) | Edit Score | F1@25 | Boundary MAE (s) | ECE | Eff. FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vision_linear_probe` (SigLIP 2 + DINOv2) | 0% | 42.56 | 12.75 | 5.76 | 9.08 | 0.052 | 196.7 |
| `causal_ms_tcn` (0-lookahead online) | 0% | 39.42 | 21.96 | 10.83 | 38.47 | 0.089 | **197.9** |
| `offline_ms_tcn` (bidirectional reference) | 0% | **43.82** | **41.51** | **23.96** | **11.48** | - | - |
| `hybrid_lora_b025` (entropy-gated) | 25% | 26.38 | 15.11 | 11.19 | 27.88 | 0.026 | **10.85** |
| `hybrid_lora_b050` (entropy-gated) | 50% | 28.09 | 20.53 | 13.58 | 20.88 | **0.002** | 5.59 |

![Pareto frontier of F1@25 vs effective streaming FPS on Assembly101](https://raw.githubusercontent.com/guohere/streaming-video-vlm/main/docs/assets/pareto_f1_vs_fps.png)
