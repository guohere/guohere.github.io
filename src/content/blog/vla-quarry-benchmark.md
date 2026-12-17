---
title: 'VLA Quarry Benchmark (v1 & v2): SmolVLA Scaling, 3D BEV Multi-Sensor Fusion & TensorRT Edge Deployment'
titleDe: 'VLA Quarry Benchmark (v1 & v2): SmolVLA-Skalierung, 3D-BEV-Sensordatenfusion & TensorRT-Edge-Deployment'
description: 'End-to-end MuJoCo + LeRobot Vision-Language-Action and 3D perception benchmark: 10k SmolVLA scaling (70% standard, 11× counterfactual lift to 55%, +55–65 pp under harsh vision), ego-mounted Camera + 16-beam LiDAR + 4D Radar BEV fusion (65.0% 3D mIoU), learned label-free reliability gating, and TensorRT 10 FP16 deployment at 1.25 ms (798 FPS).'
descriptionDe: 'End-to-End-VLA- und 3D-Wahrnehmungs-Benchmark mit MuJoCo & LeRobot: 10k-SmolVLA-Skalierung (70 % Standard, 11× kontrafaktischer Sprung auf 55 %), Ego-Kamera + 16-Beam-LiDAR + 4D-Radar-BEV-Fusion (65,0 % 3D-mIoU), gelernte Zuverlässigkeits-Gates und TensorRT-10-FP16-Deployment mit 1,25 ms (798 FPS).'
pubDate: 2026-12-04
updatedDate: 2026-12-10
category: 'Robotics'
tags: ['VLA', 'SmolVLA', '3D BEV Fusion', 'LiDAR & 4D Radar', 'TensorRT', 'MuJoCo', 'LeRobot']
featured: true
---

Most Vision-Language-Action (VLA) demos evaluate policies on bright, vibration-free tabletop scenes where visual shortcuts easily masquerade as genuine language grounding. Industrial field robots (excavators, quarry loaders, and factory manipulators) never get those conditions. They operate through opaque dust plumes, pitch-dark night shifts, cab vibration, and shifting natural-language instructions.

To study both **language-conditioned robotic control (v1.0)** and **weather-robust 3D multi-sensor perception for edge deployment (v2.0)** in one reproducible codebase, I built **[`vla-quarry-benchmark`](https://github.com/guohere/vla-quarry-benchmark)** using **MuJoCo**, **Hugging Face LeRobot (`SmolVLA`, 450M)**, **PyTorch**, **ONNX Runtime**, and **TensorRT 10**. All checkpoints, full-HD rollout videos, and the 160-episode dataset are hosted on Hugging Face Hub at [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).

![Side-by-Side Before vs After Visual Augmentation under Dust Haze](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/before_after_dust_haze.gif)

*Figure 1: Identical initial quarry layout and synthetic `dust_haze` degradation (`severity = 1.0`). **Left:** Clean-trained Baseline SmolVLA fails to capture and deliver rocks. **Right:** Domain-randomized SmolVLA + Vision Augmentation cleanly scoops and dumps 2 target rocks (`ERR: 0`).*

---

## 1. v1.0 Architecture: Language-Conditioned Control & Pluggable Policy Registry

A useful robotics benchmark needs to separate **memorized trajectories** from **grounded, robust policies**. Every v1.0 checkpoint is evaluated across four structured axes:

1. **Standard Generalization:** 40 unseen randomized material pile layouts across 4 canonical `(material, hopper)` tasks.
2. **Counterfactual Prompt Grounding:** 20 identical initial scenes evaluated twice under contrasting natural-language prompts, counting a scene correct **only if both** prompts succeed with zero wrong-material or wrong-hopper contamination.
3. **Real-Time Control Loop Timing:** Wall-clock `mean` and `p95` inference latency (ms) and effective closed-loop control throughput (Hz).
4. **Harsh-Environment Visual Robustness Sweep:** Controlled degradation across `clean`, `dust_haze`, `low_light`, and `cam_jitter` (`severity = 1.0`).

```text
MuJoCo Quarry Worksite (10 Hz, 5-DoF Articulated Loader)
  ├── overhead_cam (256×256 RGB, +Y = LEFT) ──┐
  ├── cabin_cam    (256×256 RGB, +Y = LEFT) ──┼─▶ Visual Perturbation Hook
  └── proprioception (qpos[5] + qvel[5]) ─────┤   (clean / dust_haze / low_light / cam_jitter)
                                              │
Natural Language Prompt                       ▼
(4 canonical tasks + 35% paraphrases) ──▶ Policy Registry (configs/*.yaml)
                                            ├── SmolVLA (450M, Full or Selective VLM LoRA r=16)
                                            ├── ACTPolicy (Action Chunking Transformer)
                                            └── DiffusionPolicy (Visuomotor Diffusion)
                                                               │
                                                               ▼
                                                50-step Action Chunk Queue ([-1, 1] 5-DoF)
```

### Pluggable Policy Registry & Selective VLM LoRA (`src/policies/registry.py`)

Rather than hard-coding one model into the training script, a unified `PolicyAdapter` abstracts camera remapping (`overhead → camera1`, `cabin → camera2`, `empty_cameras=1`), temporal windows (`delta_timestamps`), and `PolicyProcessorPipeline` serialization so **`SmolVLA`**, **`ACT`**, and **`DiffusionPolicy`** swap cleanly via YAML configs (`configs/*.yaml`).

For parameter-efficient fine-tuning (`--use-lora`), LoRA adapters (`r = 16, α = 32`) attach **exclusively to the VLM backbone** (`model.vlm_with_expert.vlm`) while keeping the continuous Flow-Matching Action Expert (`lm_expert`) and state/action projections full-rank, then export via `merge_and_unload()` so closed-loop inference retains full native Hz.

### How Action Chunking Runs in Closed Loop

```python
# Closed-loop control with 50-step action chunking (10 Hz sim, 1.0 s settled early stop)
obs = env.reset(seed=scene_seed, task_prompt=prompt)
policy.reset()                                   # clear cached action chunk queue

for step in range(max_steps):
    obs_eval = apply_perturbation(obs, mode=eval_mode, severity=1.0)
    # 49/50 ticks: pop cached action from chunk queue (~5.6 ms)
    #  1/50 ticks: run full 450M SmolVLM + flow-matching pass (~350-680 ms)
    action = policy.select_action(preprocess(obs_eval))
    obs, info = env.step(postprocess(action))

    if settled_for(steps=10, info=info):         # avoids ~60 idle post-dump frames
        break
```

---

## 2. Physics Simulation, Analytical-IK Oracle & Domain Randomization

The environment models a **5-DoF articulated quarry loader** (`base_x`, `turret_yaw`, `boom_pitch`, `stick_pitch`, `bucket_curl`) with a composite concave scoop bucket and a beveled low-friction (`μ = 0.10`) cutting lip. Each episode spawns two randomized material mounds (`grey_rock` and `red_ore`, `±0.12 m` jitter) and two color/shape-coded dump hoppers.

A **closed-form planar 2-link analytical-IK expert** (`L_boom = 0.72 m`, `L_stick = 0.62 m`, 12 cosine-eased segments) exports `160` balanced episodes (`31,040` dual-camera frames, `35%` paraphrased prompts) directly to Hugging Face `LeRobotDataset` format. Fixing rock spawn overlap (`±0.035 m → ±0.055 m`), aligning bucket cheek plates flush with the floor (`7 mm` heel-contact snag), switching primary rock collisions to rounded `ellipsoid` boulders (`condim=6`), and adding a 12-step ground-level `curl_close` phase pushed the oracle from `0% → 90% → 100.0%` (`40/40`, mean `2.00` rocks/scoop, `0` cross-contamination).

### Training Setup & Visual Domain Randomization (`perturbations.py`)

SmolVLA checkpoints were fine-tuned from `lerobot/smolvla_base` (450M) on a single **NVIDIA L4 (24 GB)** GPU (`batch_size = 32`, `bf16`, AdamW `lr = 1e-4`, 500-step warmup + cosine decay, `1.50 s/step` → ~2 hr 05 min for `5k` steps, ~4 hr 10 min for `10k` steps, auto-synced to Hugging Face Hub every `2,500` steps).

With `--augment-vision` enabled, training keeps **20% of frames clean** and applies randomized severities of the same physical operators used at test time (`severity = 1.0`): brightness/contrast jitter (`p=0.70`), sandy cloud `dust_haze` (`p=0.45`), gamma-darkened glare + ISO noise `low_light` (`p=0.35`), affine cab-vibration `cam_jitter` (`p=0.45`), and `3×3` Gaussian blur (`p=0.25`).

---

## 3. v1.0 Quantitative Results: 5k → 10k Scaling & Counterfactual Grounding

Scaling domain-randomized training from `5,000` to `10,000` steps transformed both visual robustness and language grounding:

![Harsh-Environment Visual Robustness Ablation and Language Grounding (10k)](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/robustness_ablation.png)

*Figure 2: Closed-loop success rates across harsh visual perturbations (left) and Standard vs. Counterfactual Prompt Switch accuracy (right) comparing 5k Baseline against 10k Domain-Randomized SmolVLA on NVIDIA L4.*

### 3.1 Overall Scaling Curve & Real-Time Throughput (`n_action_steps = 50`)

| Model (`n_action_steps = 50`, `bf16`) | Standard Success (40 unseen) | Counterfactual Switch Acc (20×2) | Mean Steps to Success | Mean Latency | p95 Latency | Loop Hz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scripted Expert (Oracle)** | 100.0% *(40/40)* | 100.0% | ~185 | - | - | - |
| **SmolVLA Baseline (5k steps)** | 20.0% | 5.0% | 176.4 | 12.30 ms | 5.61 ms | **81.3 Hz** |
| **SmolVLA + Vision Aug (5k steps)** | 50.0% | 15.0% | - | 12.61 ms | 5.86 ms | **79.3 Hz** |
| **SmolVLA + Vision Aug (10k steps)** | **70.0%** | **55.0%** *(11/20)* | **172.7** | 12.86 ms | 5.62 ms | **77.8 Hz** |

Look closely at **Counterfactual Switch Accuracy**: at `5k` steps (~5 epochs), paired switching was only `15.0%` because even independent `50%` rollouts cap paired accuracy at $0.50^2 = 25\%$. Doubling training to **`10k` steps** unlocked genuine language conditioning, jumping **11× over baseline (`5.0% → 55.0%`, 11/20 strict pairs)** while lifting clean per-task generalization across all four `(material, hopper)` pairs (`grey/left: 70%`, `grey/right: 60%`, `red/left: 70%`, `red/right: 80%`).

### 3.2 Harsh-Environment Visual Robustness Sweep (`severity = 1.0`)

| Visual Condition | **SmolVLA Baseline (5k)** | **SmolVLA + Vision Aug (5k)** | **SmolVLA + Vision Aug (10k)** | **Gain (10k Aug − Base)** |
| :--- | :---: | :---: | :---: | :---: |
| **`clean`** | 10.0% | 55.0% | **70.0%** | **+60.0 pp** |
| **`dust_haze`** | 0.0% | 50.0% | **60.0%** | **+60.0 pp** |
| **`low_light`** | 0.0% | 45.0% | **65.0%** | **+65.0 pp** |
| **`cam_jitter`** | 0.0% | 35.0% | **55.0%** | **+55.0 pp** |

### 3.3 Action-Chunking Horizon Trade-Off (`n_action_steps = 50` vs. `10`)

Because 49/50 ticks pop from the cached chunk queue (`~5.6 ms`) while only 1/50 (2%) runs the full 450M VLM + flow-matching pass (`~350–680 ms`), `p95` (`5.62 ms`) is strictly lower than `mean` (`12.86 ms`). Shrinking `--n-action-steps` from `50 → 10` on the 5k Baseline dropped throughput **5.8×** (`79.8 Hz → 13.6 Hz`, `p95: 6.16 ms → 683.62 ms`) and *hurt* accuracy (`22.5% → 20.0%` standard, `10.0% → 0.0%` counterfactual) because frequent mid-scoop replanning exposed the clean-trained policy to intermediate-state covariate shift.

---

## 4. v2.0 Upgrade: Ego-Mounted 3D BEV Multi-Sensor Fusion (`Camera + LiDAR + 4D Radar`)

Even with domain randomization, passive RGB hits a hard physical wall in blinding quarry dust storms and unlit night shifts. **v2.0** (`src/env/sensors.py`, `src/perception/`) equips the loader with a physically realistic **3-modality ego sensor suite** and a compact **3D Bird’s-Eye-View (BEV) occupancy & detection network** (`QuarryBEVFusionNet`, `2.11M` params):

![Quarry Multi-Sensor Suite across Clean, Dense Dust, and Low Light](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/sensor_sanity.png)

*Figure 3: Synchronized v2.0 quarry sensor suite under `clean` (top), `dense_dust` (middle), and `low_light` (bottom). Under `dense_dust`, RGB washes out and 16-beam LiDAR drops from `1,989 → 386` valid points with **`843` red airborne dust-clutter returns**, while 77 GHz 4D mmWave Radar penetrates the dust with ~125 valid returns (alongside realistic multipath ghosts).*

### Both-Sided Physical Weaknesses & Anti-Shortcut Design

To ensure multi-sensor fusion gains are *earned* rather than rigged, `QuarrySensorSuite` enforces complementary physical flaws alongside **50% random pile side-swapping** (`swap_piles=True`) so color-blind sensors cannot memorize fixed coordinates:

| Sensor | Physical Strengths | Built-In Realistic Weaknesses |
| :--- | :--- | :--- |
| **Ego `cabin_cam` RGB** | Distinguishes `grey_rock` vs. `red_ore` color | Monocular depth ambiguity, narrow `60°` forward FoV, fails in night exposure clipping (`low_light`) and opaque Mie-scattering `dense_dust` |
| **16-Beam 3D LiDAR** (`mj_multiRay`, 2,880 rays) | Exact 3D metric geometry (`σ_r = 1.2 cm`), 360° FoV, immune to `low_light` | **Color-blind** (`grey_rock == red_ore` reflectance); suffers **Beer-Lambert attenuation** $p_{\text{drop}} = 1 - e^{-\alpha(d - 0.30)}$ and near-field airborne dust backscatter (*LiDARDustX*-inspired) |
| **77 GHz 4D mmWave Radar** (4×72 rays) | Penetrates dense dust & pitch dark (`<3%` loss), measures radial Doppler velocity $v_r$ | ~10× sparser, coarse angles (`2.5° az`, `5.5° el`), noisy range (`4.5 cm`), metallic multipath ghosts in *all* weather, **color-blind** |

### Edge-Friendly Static-Shape BEV Architecture (`QuarryBEVFusionNet`)

Designed with **zero custom CUDA voxel-pooling ops** so the entire network exports cleanly to static-shape ONNX & TensorRT:

```text
Ego cabin_cam RGB ──▶ 2D Stem + Simple-BEV grid_sample Lift (8 height planes) ──▶ F_cam   (C, 64, 64)
16-Beam 3D LiDAR  ──▶ PointPillars Vectorized Pillarizer (14 ch, 7-bin z-hist) ─▶ F_lidar (C, 64, 64)
77 GHz 4D Radar   ──▶ PointPillars Vectorized Pillarizer (10 ch, v_r + 3×3 den) ▶ F_radar (C, 64, 64)
                                                                                     │
                     ┌───────────────────────────────────────────────────────────────┘
                     ▼
        ReliabilityGatedFusion (L4DR Dust Denoising + Independent Sigmoid Gates)
                     │
                     ▼
        BEV FPN Backbone (64×64, 5 cm isotropic)
          ├──▶ FlashOcc 3D Semantic Occupancy Head: (B, 7×16, 64, 64) → (B, 7, 16, 64, 64)
          └──▶ CenterPoint 3D Detection Head: FP32 log-space focal heatmap + 6-D 3D boxes
```

### Pseudocode: Radar-Guided LiDAR Denoising & Independent Sigmoid Reliability Gating

```python
# Inside ReliabilityGatedFusion (src/perception/bev_fusion.py)
# 1. Radar-guided LiDAR dust denoising (0.15 floor lets dust-penetrating radar suppress clutter)
denoise_mask = lidar_denoise_conv(concat(f_lidar, f_radar))          # sigmoid in (0, 1)
f_lidar_clean = f_lidar * (0.15 + 0.85 * denoise_mask)

# 2. Independent sigmoid gates using spatial BEV + pre-BN camera exposure/contrast stats
#    (Independent sigmoids avoid softmax's bug where dropping LiDAR in dust forces Camera UP!)
cat_all = concat(f_cam, f_lidar_clean, f_radar)
global_in = concat(global_avg_pool(cat_all), pre_bn_cam_stats)       # cam_stats = (mean, std)
gates = sigmoid(spatial_gate(cat_all) + global_ctx(global_in))       # (B, 3, 64, 64)

# 3. Modulate features + refine (trained with self-supervised feature-level modality dropout loss)
fused = refine_conv(concat(f_cam * gates[:, 0:1],
                           f_lidar_clean * gates[:, 1:2],
                           f_radar * gates[:, 2:3]))
rel_weights = gates / (gates.sum(dim=1, keepdim=True) + 1e-6)        # interpretable diagnostics
```

### v2.0 Benchmark Results (30 Epochs, 50% Side-Swapped Test Split, All 5 Modes)

All 5 modes share the identical BEV FPN + FlashOcc (`12×` rock up-weighting + Dice) + CenterPoint heads, trained with `batch_size = 16`, `epochs = 30`, `lr = 1e-3`, and `15%` feature-level modality dropout:

#### Foreground 3D Semantic Occupancy mIoU (%) Across Weather

| Model | Params | `clean` | `low_light` | `dense_dust` | `dust_low_light` | **Mean (All)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`radar_only`** | 1.54M | 59.3% | 59.3% | 59.1% | 59.1% | **59.2%** |
| **`camera_only`** *(ego `cabin_cam`)* | 1.53M | 64.9% | 63.9% | 61.2% | 58.8% | **62.2%** |
| **`lidar_only`** | 1.54M | 64.9% | 64.9% | 61.2% | 61.2% | **63.1%** |
| **`gated_fusion`** *(L4DR + Sigmoid Gate)* | 2.11M | 66.0% | 64.7% | 61.6% | **61.4%** | **63.4%** |
| **`naive_fusion`** *(BEVFusion Concat)* | 1.91M | **68.9%** | **67.2%** | **62.5%** | **61.4%** | **65.0%** |

#### Rock-Class 3D mIoU (`grey_rock` + `red_ore`) & 3D Localization

| Model | Rock mIoU (`clean`) | Rock mIoU (`dense_dust`) | 3D Loc Err (`clean`) | 3D Loc Err (`dense_dust`) | 3D Recall@15cm (`dense_dust`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`radar_only`** | 8.3% | 7.9% | 24.0 cm | 24.4 cm | 68.0% |
| **`lidar_only`** | 18.1% | 10.2% | 22.9 cm | 22.3 cm | 74.2% |
| **`camera_only`** | 19.3% | 11.0% | **13.4 cm** | 21.4 cm | 73.4% |
| **`gated_fusion`** | 21.4% | 11.2% | 19.8 cm | 21.7 cm | 74.8% |
| **`naive_fusion`** | **28.7%** | **13.6%** | 18.3 cm | **20.7 cm** | **77.1%** |

#### Learned Cross-Modal Reliability Gate Shift (`gated_fusion`, Zero Weather Labels)

Without ever receiving weather labels during training, `gated_fusion` learned clean, monotonic sensor-health re-weighting purely from its self-supervised dropout gate loss and pre-BN camera stats:

| Weather Condition | Camera Weight | LiDAR Weight | 4D Radar Weight |
| :--- | :---: | :---: | :---: |
| **`clean`** | 0.391 | 0.471 | 0.138 |
| **`low_light`** | 0.357 *(↓)* | **0.494** *(↑)* | 0.149 *(↑)* |
| **`dense_dust`** | 0.341 *(↓↓)* | 0.491 | 0.168 *(↑↑)* |
| **`dust_low_light`** | **0.329** *(↓↓↓)* | **0.496** *(↑)* | **0.175** *(↑↑↑, +27%)* |

---

## 5. Edge Deployment: TensorRT 10 FP16 at `1.25 ms` (`798.2 FPS`)

Because `QuarryBEVFusionNet` uses strictly static-shape ops (`grid_sample` + vectorized pillars + standard 2D convolutions), it exports cleanly to an **`8.09 MB` ONNX** graph and native **TensorRT 10 FP16** engine (`src/perception/export_edge.py`):

| Backend (`batch = 1`, CUDA GPU) | Mean Latency | p95 Latency | Throughput | Speedup vs. FP32 | Max Occ Logit Diff | 3D Voxel Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (Eager)** | 6.47 ms | 6.56 ms | 154.5 FPS | 1.00× | 0.0000 | 100.0% |
| **PyTorch FP16 (AMP)** | 9.11 ms | 9.24 ms | 109.8 FPS | 0.71× *(launch-bound)* | - | 100.0% |
| **ONNX Runtime (CUDA EP)** | 3.14 ms | 3.23 ms | 318.2 FPS | 2.06× | 0.0048 | 100.0% |
| **TensorRT 10 FP16 (Native)** | **1.25 ms** | **1.26 ms** | **798.2 FPS** | **5.17×** | 0.0055 | **100.0%** |

---

## 6. Engineering Forensics: Real Bugs & Honest Takeaways

The most valuable lessons from building v1.0 and v2.0 came from diagnosing subtle numerical, normalization, and systems bugs:

1. **AMP FP16/BF16 CenterNet Focal-Loss `(-inf) * 0 = NaN`:** Calling `torch.clamp(sigmoid(hm_logits), max=1.0 - 1e-4)` inside `torch.amp.autocast` silently rounded `0.9999` to exact **`1.0`** in both FP16 (largest `< 1` is `0.9995`) and BF16 (`0.9961`). Once positive peaks grew confident around epoch 15, `log(1 - 1) * 0` produced `NaN`. Moving `MultitaskBEVLoss` outside `autocast` in FP32 and rewriting focal loss in log-space via `F.logsigmoid(logits)` and `F.logsigmoid(-logits)` fixed it permanently (unit-tested at `±20.0` logits).
2. **`BatchNorm2d` Zero-Poisoning Made `low_light` Beat `clean`:** Passing zeroed `overhead_rgb` through the shared `CameraBEVEncoder.stem` poisoned `BatchNorm2d` running stats toward dark tensors, making `low_light` outperform `clean` by `+6.6 pp`! Skipping `overhead_rgb` in ego-camera mode and moving modality dropout to **feature level** (post-BN) immediately restored the physical weather hierarchy.
3. **Honest Capacity-vs-Data Result (`naive_fusion` 65.0% vs. `gated_fusion` 63.4%):** Even though `gated_fusion` reached a lower training loss (`0.2748` vs. `0.2953`), `naive_fusion` generalized `+1.6 pp` better on test (`+7.3 pp` on clean rock mIoU). On a 60-episode dataset, the extra `+202k` gating/denoising parameters slightly overfit, whereas simple BEV concat + `15%` feature-level dropout acted as stronger regularization, while `gated_fusion` uniquely provided monotonic, label-free sensor-health monitoring (`Camera: 0.391 → 0.329`, `Radar: 0.138 → 0.175`) critical for safety diagnostics.
4. **Why Eager PyTorch FP16 (`9.11 ms`) Was Slower Than FP32 (`6.47 ms`) at `batch = 1`:** A compact `2.11M`-param BEV CNN at `batch = 1` is dominated by CPU kernel-launch and Python AMP dispatch overhead rather than Tensor Core FLOPs. Static-shape **TensorRT 10 FP16** fused Conv+BN+SiLU layers and removed Python dispatch, delivering **`1.25 ms` (`798.2 FPS`, `5.17×`)** with **`100.0%`** 3D voxel agreement.
5. **TensorRT 10 API Migration:** TensorRT 10 removed both `NetworkDefinitionCreationFlag.EXPLICIT_BATCH` and `builder.platform_has_fast_fp16`; guarding both with `hasattr`/`getattr` and using `execute_async_v3` with raw PyTorch CUDA pointers enabled clean zero-`pycuda` benchmarking across TRT 8/9/10.

---

## 7. Limitations & Next Steps

- **Multi-Cycle Full-Pile Clearing (4/4 Rocks):** Current single-cycle demos deliver ~2/4 boulders per scoop; clearing all 4/4 requires multi-cycle closed-loop re-targeting via **DAgger** or a **System-2 VLM supervisor** invoking the `78 Hz` SmolVLA scoop skill until the pad is visually clear.
- **Closed-Loop BEV-SmolVLA Evaluation (`src/perception/bev_vla_bridge.py`):** Benchmarking our 30-epoch ego-camera 3D BEV perception bridge end-to-end inside closed-loop SmolVLA rollouts under `dense_dust` and `dust_low_light`.
- **Multi-Policy & Edge Control:** Completing the `configs/smolvla_lora_augmented.yaml`, `ACT`, and `DiffusionPolicy` ablations alongside selective INT8/INT4 VLM quantization and asynchronous ROS2 chunking on **NVIDIA Jetson Orin**.

---

## References & Links

- **Project Repository & Technical Report:** [github.com/guohere/vla-quarry-benchmark](https://github.com/guohere/vla-quarry-benchmark) · [`docs/TECHNICAL_BLOG.md`](https://github.com/guohere/vla-quarry-benchmark/blob/master/docs/TECHNICAL_BLOG.md)
- **Checkpoints, 160-Episode Dataset & HD Rollouts:** [huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla)
- **VLA & Imitation Policies:** Shukor et al., *SmolVLA* ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)) · [LeRobot](https://github.com/huggingface/lerobot); Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Chi et al., *Diffusion Policy* ([arXiv:2303.04137](https://arxiv.org/abs/2303.04137))
- **3D BEV Perception & Sensor Fusion:** Lang et al., *PointPillars* ([arXiv:1812.05784](https://arxiv.org/abs/1812.05784)); Yin et al., *CenterPoint* ([arXiv:2006.11275](https://arxiv.org/abs/2006.11275)); Harley et al., *Simple-BEV* ([arXiv:2206.07959](https://arxiv.org/abs/2206.07959)); Liu et al., *BEVFusion* ([arXiv:2205.13542](https://arxiv.org/abs/2205.13542)); Yu et al., *FlashOcc* ([arXiv:2311.12058](https://arxiv.org/abs/2311.12058)); Huang et al., *L4DR* ([arXiv:2408.03677](https://arxiv.org/abs/2408.03677))
- **Simulation & Edge Inference:** [MuJoCo](https://mujoco.org/) · [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt)
