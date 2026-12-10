---
title: 'VLA Quarry Benchmark (v1 & v2): SmolVLA Control + 3D BEV Sensor Fusion & TensorRT'
titleDe: 'VLA Quarry Benchmark (v1 & v2): SmolVLA-Steuerung + 3D-BEV-Sensordatenfusion & TensorRT'
summary: 'End-to-end MuJoCo + LeRobot VLA control and 3D perception benchmark: 10k SmolVLA scaling (70% standard, 11× counterfactual lift to 55%, +55–65 pp harsh-vision gain), ego-mounted Camera + 16-beam LiDAR + 4D Radar 3D BEV fusion (65.0% mIoU), learned label-free reliability gating, and TensorRT 10 FP16 at 1.25 ms (798 FPS).'
summaryDe: 'End-to-End-VLA- und 3D-Wahrnehmungs-Benchmark mit MuJoCo & LeRobot: 10k-SmolVLA-Skalierung (70 % Standard, 11× kontrafaktischer Sprung auf 55 %), Ego-Kamera + 16-Beam-LiDAR + 4D-Radar-3D-BEV-Fusion (65,0 % mIoU), gelernte Zuverlässigkeits-Gates und TensorRT-10-FP16 mit 1,25 ms (798 FPS).'
period: 'Dec 2026 – Present'
periodDe: 'Dez. 2026 – Heute'
role: 'AI & Robotics Engineer'
roleDe: 'AI & Robotics Engineer'
status: 'In Progress'
metrics: '70% VLA Std · 55% Counterfactual (11×) · 65.0% 3D BEV mIoU · 1.25 ms TensorRT FP16 (798 FPS, 5.17×)'
metricsDe: '70 % VLA-Standard · 55 % Kontrafaktisch (11×) · 65,0 % 3D-BEV-mIoU · 1,25 ms TensorRT FP16 (798 FPS, 5,17×)'
tags: ['SmolVLA', '3D BEV Fusion', 'LiDAR & 4D Radar', 'TensorRT', 'LeRobot', 'MuJoCo', 'PyTorch']
repoUrl: 'https://github.com/guohere/vla-quarry-benchmark'
demoUrl: 'https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla'
featured: true
order: 2
---

## Overview

**VLA Quarry Benchmark** spans both **language-conditioned robotic manipulation (v1.0)** and **weather-robust 3D multi-sensor BEV perception & edge deployment (v2.0)** in MuJoCo. A simulated 5-DoF articulated quarry loader executes continuous hydraulic-style earthmoving under harsh industrial stressors (`dust_haze`, `low_light`, `cam_jitter`, `dense_dust`, `dust_low_light`), combining **Hugging Face LeRobot (`SmolVLA`, 450M)** with a compact **`2.11M`-parameter ego-mounted Camera + 16-beam LiDAR + 77 GHz 4D Radar BEV fusion network** compiled to **TensorRT 10 FP16 (`1.25 ms`, `798.2 FPS`)**.

> Read the full technical deep dive (10k scaling, v2.0 3D BEV fusion, reliability-gating pseudocode, AMP NaN & BatchNorm forensics) in the **[VLA Quarry Benchmark Blog Post](/blog/vla-quarry-benchmark/)**.

![Side-by-Side Before vs After Visual Augmentation under Dust Haze](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/before_after_dust_haze.gif)

## v1.0 Results: 10k SmolVLA Scaling & Harsh-Vision Robustness (NVIDIA L4)

| Model (`n_action_steps = 50`, `bf16`) | Standard (40 unseen) | Counterfactual (20×2) | `dust_haze` | `low_light` | `cam_jitter` | Loop Hz (`p95`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scripted Expert (Oracle)** | 100.0% | 100.0% | — | — | — | — |
| **SmolVLA Baseline (5k)** | 20.0% | 5.0% | 0.0% | 0.0% | 0.0% | `81.3 Hz` (`5.61 ms`) |
| **SmolVLA + Vision Aug (5k)** | 50.0% | 15.0% | 50.0% | 45.0% | 35.0% | `79.3 Hz` (`5.86 ms`) |
| **SmolVLA + Vision Aug (10k)** | **70.0%** | **55.0%** *(11×)* | **60.0%** | **65.0%** | **55.0%** | **`77.8 Hz` (`5.62 ms`)** |

![Harsh-Environment Visual Robustness Ablation and Language Grounding (10k)](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/robustness_ablation.png)

## v2.0 Results: 3D BEV Multi-Sensor Fusion & TensorRT 10 Edge Export

![Quarry Multi-Sensor Suite across Clean, Dense Dust, and Low Light](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/sensor_sanity.png)

- **3D Semantic Occupancy & Localization (30 Epochs, 50% Side-Swapped Test Split):** `naive_fusion` (BEVFusion-style concat + `15%` feature-level modality dropout) reached **`65.0%` mean foreground 3D mIoU** (`28.7%` clean rock mIoU, **`77.1%` 3D Recall@15cm** in `dense_dust`), outperforming `radar_only` (`59.2%`), `camera_only` (`62.2%`), and `lidar_only` (`63.1%`).
- **Label-Free Sensor Reliability Diagnostics (`gated_fusion`, `63.4%` mean mIoU):** Independent sigmoid gates + pre-BN camera statistics learned monotonic weather adaptation without weather labels (`Camera: 0.391 → 0.329`, `LiDAR: 0.471 → 0.496`, `4D Radar: 0.138 → 0.175`, `+27%`).
- **TensorRT 10 FP16 Edge Speedup (`batch = 1`, `8.09 MB` ONNX):** Cut inference latency from **`6.47 ms` (PyTorch FP32, 154.5 FPS)** → **`3.14 ms` (ONNX Runtime CUDA, 2.06×)** → **`1.25 ms` (TensorRT 10 FP16, 798.2 FPS, `5.17×` speedup)** with **`100.0%` 3D voxel agreement**.
