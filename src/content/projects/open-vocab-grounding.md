---
title: 'Open-Vocab Grounding to 3D'
titleDe: 'Open-Vocab Grounding zu 3D'
summary: 'Modular language-to-3D waypoint pipeline chaining Grounding DINO, spatial reranking, SAM 2.1, and fine-tuned Depth Pro 2 across RefCOCO counterfactual and MuJoCo RGB-D benchmarks.'
summaryDe: 'Modulare Language-to-3D-Wegpunkt-Pipeline aus Grounding DINO, Spatial Reranking, SAM 2.1 und feinabgestimmtem Depth Pro 2 für RefCOCO- und MuJoCo-RGB-D-Benchmarks.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'AI & Robotics Engineer'
roleDe: 'AI & Robotics Engineer'
status: 'Completed'
metrics: '18.9x lower 3D depth error (2.322 m to 0.123 m) with 3.5% decoder fine-tuning · +6.2 pp RefCOCO explicit-spatial CSA'
metricsDe: '18,9x geringerer 3D-Tiefenfehler (2,322 m auf 0,123 m) bei 3,5 % Decoder-Fine-Tuning · +6,2 Pkt. RefCOCO Spatial CSA'
tags: ['Grounding DINO', 'SAM 2.1', 'Depth Pro 2', '3D Waypoints', 'MuJoCo']
repoName: 'guohere/open_vocab_grounding'
repoUrl: 'https://github.com/guohere/open_vocab_grounding'
demoUrl: 'https://guohere.github.io/open_vocab_grounding/'
coverImage: 'https://raw.githubusercontent.com/guohere/open_vocab_grounding/master/assets/quarry_3d_waypoint_panel.png'
coverAlt: 'Language-to-3D quarry waypoint grounding pipeline combining Grounding DINO, SAM 2.1 masks, and 3D depth projection'
coverBg: 'dark'
featured: true
order: 6
---

## Overview

**Open-Vocab Grounding to 3D** builds a modular perception stack (**Grounding DINO -> Spatial Reranker -> SAM 2.1 -> Depth Pro 2 / Depth Anything V2 / RGB-D -> 3D Waypoints**) evaluated on both **RefCOCO counterfactual spatial referring expressions** and **MuJoCo 3D RGB-D scenes** under weather and camera shifts.

Try the interactive draggable depth and grounding sliders on the **[project page](https://guohere.github.io/open_vocab_grounding/)**.

## Verified NVIDIA L4 Highlights

| Metric | Result | Benchmark Scope |
| :--- | :---: | :--- |
| **Decoder Fine-Tuning (`Depth Pro 2-B`)** | **18.9x lower error** (`2.322 m -> 0.123 m`) | Locked 40-frame clean MuJoCo 3D test (`4.16M` decoder params = `3.5%`) |
| **5 Corruptions & Unseen-Camera OOD** | **9.0x & 3.4x lower** (`0.232 m` / `0.489 m`) | 200-pair corruption suite + 30-frame OOD camera split |
| **RefCOCO Explicit-Spatial CSA** | **+6.2 pp** (`67.9% -> 74.0%`) | 308 explicit-spatial pairs (`23 helped / 4 hurt`, `0%` false triggers) |
| **Zero-Shot Depth (`DP2-B` vs `DAv2`)** | **3.1x lower error & 2.9x faster** | `2.322 m` / `25.6 ms` (`DP2-B`) vs. `7.293 m` / `73.5 ms` (`DAv2`) |

![RefCOCO counterfactual collapse and spatial reranking visual comparison](https://raw.githubusercontent.com/guohere/open_vocab_grounding/master/assets/refcoco_counterfactual_collapse.png)
