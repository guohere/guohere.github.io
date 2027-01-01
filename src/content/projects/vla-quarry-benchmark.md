---
title: 'VLA Quarry Benchmark'
titleDe: 'VLA Quarry Benchmark'
summary: 'Language-conditioned MuJoCo quarry loader combining a fine-tuned SmolVLA policy (450M), 3D Camera + LiDAR + Radar BEV perception, and PPO residual RL correction.'
summaryDe: 'Sprachgesteuerter MuJoCo-Radlader mit feinabgestimmter SmolVLA-Policy (450M), 3D-Kamera-, LiDAR- und Radar-BEV-Wahrnehmung sowie PPO-Residual-RL-Korrektur.'
period: 'Jan 2027'
periodDe: 'Jan. 2027'
role: 'AI & Robotics Engineer'
roleDe: 'AI & Robotics Engineer'
status: 'Completed'
metrics: '75% full scene clears in clear weather (3.50/4 rocks), 80% in low light, 1.25 ms TensorRT FP16 BEV'
metricsDe: '75 % vollständige Räumungen bei klarem Wetter (3,50/4 Steine), 80 % bei wenig Licht, 1,25 ms TensorRT-FP16-BEV'
tags: ['SmolVLA', '3D BEV Fusion', 'PPO RL', 'MuJoCo', 'TensorRT']
repoName: 'guohere/vla-quarry-benchmark'
repoUrl: 'https://github.com/guohere/vla-quarry-benchmark'
demoUrl: 'https://guohere.github.io/vla-quarry-benchmark/'
coverImage: 'https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/progression.gif'
coverAlt: 'Four-stage progression of the MuJoCo quarry loader from pretrained SmolVLA (0/4 rocks) to final RL-corrected system (4/4 rocks)'
coverBg: 'dark'
featured: true
order: 1
---

## Overview

**VLA Quarry Benchmark** tests whether a simulated 5-joint MuJoCo quarry loader can clear scattered rock piles from written instructions such as *"move the red ore into the right hopper"*. Every scoop changes the scene, rocks are only ~7 cm wide, and dust or darkness hide both geometry and color.

The final stack combines three modules:
1. **SmolVLA Policy (450M):** Fine-tuned on 400 demonstrations with dust, low-light, and camera-jitter augmentation, replanning every 1.5 s.
2. **3D BEV Perception (2.1M):** Fuses cameras, 16-beam LiDAR, and 4D radar into a top-down 3D occupancy grid to localize target rocks and guide dig aiming (1.25 ms in TensorRT 10 FP16).
3. **PPO Residual RL Correction (2x128 MLP):** Adjusts planned joint commands within bounded limits using joint state, dig target, and planned actions.

> Read the engineering deep dive in the **[VLA Quarry Benchmark Blog Post](/blog/vla-quarry-benchmark/)**, or explore the videos on the **[interactive project page](https://guohere.github.io/vla-quarry-benchmark/)**.

## Iterative Progression (20 Unseen Clear Scenes)

| Step | What Changed | Scenes Fully Cleared | Avg. Rocks (of 4) |
| :--- | :--- | :---: | :---: |
| 1. Pretrained SmolVLA | Zero-shot baseline | 0% | 0.00 |
| 2. Fine-tuning | 160 demos + harsh visual augmentation | 0% | 0.90 |
| 3. Scattered-rock training | +240 demos including post-scoop leftovers | 10% | 1.65 |
| 4. 3D aiming | BEV dig targeting + 1.5 s replanning | 10% | 2.15 |
| 5. Better perception | Dual cameras + finer target | 60% | 3.20 |
| **6. RL correction (final)** | **PPO residual policy on frozen stack** | **75%** | **3.50** |
| *Hand-coded oracle reference* | *Exact rock coordinates* | *85%* | *3.85* |

![System architecture: SmolVLA policy, 3D perception model, RL correction, and MuJoCo loader](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/architecture.svg)
