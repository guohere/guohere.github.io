---
title: 'VLA Quarry Benchmark: Language-Conditioned Robotics with SmolVLA & MuJoCo'
titleDe: 'VLA Quarry Benchmark: Sprachgesteuerte Robotik mit SmolVLA & MuJoCo'
summary: 'End-to-end Vision-Language-Action robotics benchmark in MuJoCo + Hugging Face LeRobot (SmolVLA 450M) featuring a 100% analytical-IK data pipeline, domain-randomized fine-tuning (+45 pp under dust haze & low light), counterfactual grounding, and action-chunking latency ablations.'
summaryDe: 'End-to-End-VLA-Robotik-Benchmark in MuJoCo + Hugging Face LeRobot (SmolVLA 450M) mit 100%-analytischer IK-Datenpipeline, Domain-Randomization-Fine-Tuning (+45 Pkt. bei Staub & schwachem Licht), kontrafaktischem Grounding und Action-Chunking-Latenzanalysen.'
period: 'Dec 2026 – Present'
periodDe: 'Dez. 2026 – Heute'
role: 'AI & Robotics Engineer'
roleDe: 'AI & Robotics Engineer'
status: 'In Progress'
metrics: '50% Standard (+27.5 pp), +45 pp under Dust Haze & Low Light · 79.3 Hz (5.86 ms p95) on NVIDIA L4'
metricsDe: '50 % Standard (+27,5 Pkt.), +45 Pkt. bei Staub & schwachem Licht · 79,3 Hz (5,86 ms p95) auf NVIDIA L4'
tags: ['SmolVLA', 'LeRobot', 'MuJoCo', 'VLA', 'Flow Matching', 'PyTorch', 'Sim-to-Real']
repoUrl: 'https://github.com/guohere/vla-quarry-benchmark'
demoUrl: 'https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla'
featured: true
order: 2
---

## Overview

**VLA Quarry Benchmark** is an end-to-end **Vision-Language-Action (VLA)** robotics benchmark built with **MuJoCo** and **Hugging Face LeRobot (`lerobot/smolvla_base`, 450M)**. A simulated 5-DoF articulated quarry loader perceives dual RGB cameras (`overhead_cam` and `cabin_cam`) plus 10-D proprioception and executes continuous hydraulic-style joint control conditioned on natural-language instructions under harsh industrial degradations (`dust_haze`, `low_light`, `cam_jitter`).

> Read the full technical deep dive (physics debugging, pseudocode, counterfactual failure analysis, and v2 LoRA/Edge roadmap) in the **[VLA Quarry Benchmark Blog Post](/blog/vla-quarry-benchmark/)**.

![Side-by-Side Before vs After Visual Augmentation under Dust Haze](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/before_after_dust_haze.gif)

## Pipeline Architecture

1. **5-DoF Quarry Simulation (`assets/quarry_loader.xml`, `src/env/`):** Articulated tracked loader with dual `+Y = LEFT` aligned cameras (`overhead_cam`, `cabin_cam`), randomized `grey_rock` / `red_ore` piles, and shape/color-coded dump hoppers.
2. **Analytical-IK Oracle & `LeRobotDataset` Exporter (`src/data/`):** 7-phase minimum-jerk trajectory planner achieving **100.0% (40/40)** unseen-scene success (`2.00` rocks/scoop, `0` contamination), exporting `160` balanced episodes (`31,040` frames, `35%` paraphrased prompts).
3. **Domain-Randomized SmolVLA Fine-Tuning (`src/train/`):** Fine-tunes `lerobot/smolvla_base` in `bf16` on NVIDIA L4 (`1.50 s/step`, ~2 hr 05 min for 5k steps) with a controlled `--augment-vision` ablation injecting synthetic dust haze, low-light glare/ISO noise, and cab vibration.
4. **4-Part Benchmark Suite (`src/eval/`):** Evaluates Standard Generalization (40 unseen scenes), Counterfactual Prompt Grounding (20 scenes × 2 contrasting prompts), Real-Time Control Loop Timing (mean/p95 ms & Hz), and Harsh-Environment Robustness (`severity = 1.0`).

## Benchmark Results (NVIDIA L4, 5,000 Steps, `n_action_steps = 50`)

| Perturbation / Metric | Scripted Expert | SmolVLA Baseline | SmolVLA + Vision Aug | Lift |
| :--- | :---: | :---: | :---: | :---: |
| **Standard Generalization (40 unseen)** | 100.0% | 22.5% | **50.0%** | **+27.5 pp** |
| **Counterfactual Switch Acc (20×2)** | 100.0% | 10.0% | **15.0%** | **+5.0 pp** |
| **Robustness — `clean`** | — | 25.0% | **55.0%** | **+30.0 pp** |
| **Robustness — `dust_haze`** | — | 5.0% | **50.0%** | **+45.0 pp** |
| **Robustness — `low_light`** | — | 0.0% | **45.0%** | **+45.0 pp** |
| **Robustness — `cam_jitter`** | — | 0.0% | **35.0%** | **+35.0 pp** |
| **Control Loop Timing (`mean / p95 / Hz`)** | — | `12.54 / 6.16 ms` (`79.8 Hz`) | **`12.61 / 5.86 ms` (`79.3 Hz`)** | `5.8×` vs. `n=10` |

![Harsh-Environment Visual Robustness Ablation](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/robustness_ablation.png)

## Active v2 Extensions

- **Multi-Policy Registry & Selective VLM LoRA (implemented & tested locally):** Config-driven trainer supporting `SmolVLA`, `ACTPolicy`, and `DiffusionPolicy`, plus `--use-lora` (selective VLM LoRA `r=16` with full-rank flow-matching action head and `merge_and_unload()` export).
- **Upcoming Benchmarks:** Evaluating the completed 10k `smolvla_augmented` checkpoint, comparing LoRA vs. full action-head fine-tuning and non-language baselines, and adding **selective mixed-precision INT8/INT4 VLM quantization** + ROS2 Jetson Orin deployment.
