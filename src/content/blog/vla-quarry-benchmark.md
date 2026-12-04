---
title: 'VLA Quarry Benchmark: Fine-Tuning & Stress-Testing SmolVLA for Harsh-Environment Robotics'
titleDe: 'VLA Quarry Benchmark: Fine-Tuning & Stresstests von SmolVLA für Robotik in rauen Umgebungen'
description: 'Building an end-to-end MuJoCo + LeRobot Vision-Language-Action benchmark from scratch: analytical-IK data collection, domain-randomized SmolVLA fine-tuning (+45 pp under dust haze & low light), counterfactual prompt grounding, action-chunking latency trade-offs, and a multi-policy v2 roadmap.'
descriptionDe: 'Entwicklung eines End-to-End-VLA-Benchmarks mit MuJoCo & LeRobot von Grund auf: analytischer IK-Experte, robustes SmolVLA-Fine-Tuning (+45 Pkt. bei Staub & schwachem Licht), kontrafaktisches Prompt-Grounding, Action-Chunking-Latenzanalyse und Multi-Modell-Roadmap.'
pubDate: 2026-12-04
category: 'Robotics'
tags: ['VLA', 'SmolVLA', 'LeRobot', 'MuJoCo', 'Robotics', 'Sim-to-Real', 'Flow Matching']
featured: true
---

Most Vision-Language-Action (VLA) demos evaluate policies on bright, vibration-free tabletop scenes where visual shortcuts easily masquerade as genuine language grounding. Industrial field robots—excavators, quarry loaders, and factory manipulators—never get those conditions. They operate through dust clouds, harsh glare, dim lighting, cab vibration, and changing natural-language instructions.

To build and evaluate VLA policies under realistic industrial stressors, I engineered **[`vla-quarry-benchmark`](https://github.com/guohere/vla-quarry-benchmark)**: an end-to-end **MuJoCo + Hugging Face LeRobot (`SmolVLA`, 450M)** benchmark for language-conditioned earthmoving and material sorting. All checkpoints, full-HD rollout videos, and the 160-episode LeRobot dataset are published on Hugging Face Hub at [`deepfakehiddenlayer/vla-quarry-smolvla`](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla).

![Side-by-Side Before vs After Visual Augmentation under Dust Haze](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/before_after_dust_haze.gif)

*Figure 1: Identical initial quarry layout and synthetic `dust_haze` degradation (`severity = 1.0`). **Left:** Clean-trained Baseline SmolVLA fails to capture and deliver rocks. **Right:** Domain-randomized SmolVLA + Vision Augmentation cleanly scoops and dumps 2 target rocks (`ERR: 0`).*

---

## 1. Benchmark Design & System Architecture

A useful robotics benchmark needs to separate **memorized trajectories** from **grounded, robust policies**. Instead of reporting a single clean-scene success number, `vla-quarry-benchmark` evaluates every checkpoint across four structured axes:

1. **Standard Generalization:** 40 unseen randomized material pile layouts across 4 canonical `(material, hopper)` tasks.
2. **Counterfactual Prompt Grounding:** 20 identical initial scenes evaluated twice under contrasting natural-language prompts—testing whether the policy actually obeys language rather than visual bias.
3. **Real-Time Control Loop Timing:** Wall-clock `mean` and `p95` inference latency (ms) and effective closed-loop control throughput (Hz).
4. **Harsh-Environment Visual Robustness Sweep:** Controlled degradation across `clean`, `dust_haze`, `low_light`, and `cam_jitter` (`severity = 1.0`).

```text
MuJoCo Quarry Worksite (10 Hz, 5-DoF Articulated Loader)
  ├── overhead_cam (256×256 RGB, +Y = LEFT) ──┐
  ├── cabin_cam    (256×256 RGB, +Y = LEFT) ──┼─▶ Visual Perturbation Hook
  └── proprioception (qpos[5] + qvel[5]) ─────┤   (clean / dust_haze / low_light / cam_jitter)
                                              │
Natural Language Prompt                       ▼
(4 canonical tasks + 35% paraphrases) ──▶ SmolVLA (lerobot/smolvla_base, 450M)
                                            ├── SmolVLM Multi-View VLM Encoder (frozen)
                                            │   (overhead→camera1, cabin→camera2, empty_cameras=1)
                                            └── Flow-Matching Action Expert (trained, bf16)
                                                └── 50-step Action Chunk Queue ([-1, 1] 5-DoF)
                                                               │
                                                               ▼
                                                Continuous Hydraulic-Style Joint Targets
```

### How Action Chunking Executes in Closed Loop

At inference time, SmolVLA predicts a **50-step (`5.0 s`) continuous action chunk** in one VLM + flow-matching forward pass, then pops actions from an internal queue at high frequency before replanning:

```python
# Closed-loop control with 50-step action chunking (10 Hz sim)
obs = env.reset(seed=scene_seed, task_prompt=prompt)
policy.reset()                                   # clear action chunk queue

for step in range(max_steps):
    obs_perturbed = apply_perturbation(obs, mode=eval_mode, severity=1.0)
    # 49/50 ticks: pop cached action from chunk queue (~5.8 ms)
    #  1/50 ticks: run full SmolVLM + flow-matching pass (~350 ms)
    action = policy.select_action(preprocess(obs_perturbed))
    obs, info = env.step(postprocess(action))

    if settled_for(steps=10, info=info):         # 1.0 s settled early termination
        break
```

*Architecture reference: Shukor et al., [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics (arXiv:2506.01844)](https://arxiv.org/abs/2506.01844).*

---

## 2. Physics Simulation, Analytical-IK Expert & Real Engineering Fixes

The environment models a **5-DoF articulated quarry loader** (`base_x`, `turret_yaw`, `boom_pitch`, `stick_pitch`, `bucket_curl`) with a composite concave scoop bucket and a beveled cutting lip. Each episode spawns two randomized material mounds (`grey_rock` and `red_ore`, `±0.12 m` spatial jitter) and two color/shape-coded hoppers (`left_hopper` amber square beacon, `right_hopper` cobalt round beacon).

To generate high-precision demonstrations without manual teleoperation, I built a **closed-form analytical-IK expert** using a 7-phase minimum-jerk trajectory planner exporting directly to Hugging Face `LeRobotDataset` format (`160` balanced episodes, `40` per task, `31,040` dual-camera frames, `35%` paraphrased instructions).

Getting the physics oracle from `0%` to **`100.0%` (40/40 unseen layouts, mean `2.00` rocks/scoop, `0` cross-contamination)** required solving several non-trivial simulation and pipeline bugs:

| Engineering Issue | Root Cause | Fix & Verified Impact |
| :--- | :--- | :--- |
| **Rock spawn explosion on `reset()`** | Initial `CLUSTER_OFFSETS` (`±0.035 m`) overlapped `~0.072 m` rock geoms, launching rocks upward during the 40 settling steps and scattering mounds by `~0.30 m`. | Expanded cluster spacing to `±0.055 m` → calm, compact mounds on every reset. |
| **Bucket heel-contact snag (`90%` cap)** | Trailing bucket heel hit the ground `7 mm` before the beveled leading lip during low scoop insertion. | Adjusted bucket geometry/pitch clearance so the cutting lip engages cleanly first. |
| **Flat cubes skating ahead of blade (`92.5% → 100%`)** | Box-shaped collision geoms oriented flat-face-on occasionally slid forward ahead of the scoop blade instead of rolling into the bucket. | Switched primary rock collision shapes to rounded `ellipsoid` boulders (`condim=6`, rolling friction `1.10 / 0.045 / 0.025`) with non-colliding faceted box visual overlays + added a 12-step ground-level `curl_close` phase → **100.0% (40/40)** expert success. |
| **Dual-camera spatial alignment** | Mirrored overhead vs. cabin camera axes break zero-shot left/right grounding in pretrained VLMs. | Enforced identical `+Y = LEFT` / `-Y = RIGHT` alignment across both cameras and mapped them into SmolVLA’s 3-camera input with `empty_cameras=1`. |
| **LeRobot & Colab runtime friction** | Newer `lerobot` split `av` video codecs into `lerobot[smolvla,dataset]`; `PolicyProcessorPipeline` returned dict outputs requiring explicit postprocessor alignment; Colab `HF_TOKEN` secrets aren’t inherited by `!python` subprocesses; fixed `max_steps=250` burned ~60 idle post-dump frames. | Pinned `lerobot[smolvla,dataset]`, fixed processor plumbing, exported `os.environ["HF_TOKEN"]` explicitly, and added 10-step (`1.0 s`) settled early termination. |

---

## 3. Training Setup & Visual Domain Randomization

Both 5k-step checkpoints were fine-tuned from `lerobot/smolvla_base` (450M) on a single **NVIDIA L4 (24 GB / 23,034 MiB)** GPU in headless MuJoCo (`MUJOCO_GL=egl`), syncing checkpoints to Hugging Face Hub every `2,500` steps:

- **Trainable scope:** Uses `lerobot/smolvla_base`’s default freezing configuration—keeping the pretrained SmolVLM vision encoder frozen while optimizing the Flow-Matching Action Expert and projection layers (`bf16` mixed precision).
- **Optimization:** `batch_size = 32`, AdamW (`lr = 1e-4`, `weight_decay = 1e-2`), 500-step linear warmup + cosine decay to `1e-6`, `grad_clip_norm = 10.0`.
- **Measured throughput & convergence:** Directly logged at **`1.50 s/step`** (**~2 hr 05 min** for `5,000` steps; ~4 hr 10 min for `10,000` steps), fitting comfortably inside the L4’s 24 GB VRAM. During warmup (`steps 50 → 300`, LR `1.02e-5 → 6.02e-5`), flow-matching loss dropped steadily: `0.3830 → 0.1668 → 0.1110 → 0.0852 → 0.0744 → 0.0617`.

### Controlled Visual Perturbation & Augmentation (`perturbations.py`)

To run a clean ablation (`--no-augment-vision` vs. `--augment-vision`), evaluation applies fixed harsh stressors (`severity = 1.0`), while training samples from the **same underlying physical operators** with randomized severities and independent probabilities—keeping **20% of frames clean**:

```python
# Training-time visual domain randomization (20% frames kept untouched)
def apply_training_augmentation(frame):
    if rand() < 0.20:
        return frame
    if rand() < 0.70: frame = jitter_brightness_contrast(frame, alpha=(0.70, 1.30), beta=(-24, 24))
    if rand() < 0.45: frame = dust_haze(frame, severity=uniform(0.45, 1.15))   # blur + sandy cloud veil + specks
    if rand() < 0.35: frame = low_light(frame, severity=uniform(0.40, 1.05))   # gamma darkening + glare + ISO noise
    if rand() < 0.45: frame = cam_jitter(frame, severity=uniform(0.40, 1.05))  # ±12px shift, ±2.8° rot, 1.03-1.09× zoom
    if rand() < 0.25: frame = gaussian_blur_3x3(frame, sigma=uniform(0.4, 1.2))
    return frame
```

At evaluation time (`severity = 1.0`):
- **`dust_haze`:** `5×5` Gaussian blur ($\sigma = 0.9$) + warm sandy/tan veil (`RGB [196, 174, 142]`) built from bicubic-upsampled coarse cloud noise (`H/16 × W/16`) + fine grain modulated by a bottom-heavier vertical gradient (`0.65 → 1.15`, alpha clipped `[0.08, 0.65]`) + Gaussian particulate specks ($\sigma = 4.5$).
- **`low_light`:** Gamma darkening ($\gamma = 1.95$) + exposure drop ($\times 0.65$) + localized warm Gaussian glare spot in the upper third (`0.14` peak) + ISO sensor noise ($\sigma = 0.032$).
- **`cam_jitter`:** Random affine warp modeling cab vibration (`±12 px` shift, `±2.8°` rotation, `1.03–1.09×` zoom with `BORDER_REFLECT_101`).

---

## 4. Quantitative Benchmark Results (NVIDIA L4, 5k Steps)

![Harsh-Environment Visual Robustness Ablation and Throughput](https://raw.githubusercontent.com/guohere/vla-quarry-benchmark/master/assets/robustness_ablation.png)

*Figure 2: Closed-loop success rates across harsh visual perturbations and real-time control loop throughput on NVIDIA L4 (`5,000` training steps, `n_action_steps = 50`).*

### 4.1 Overall Generalization, Counterfactual Grounding & Real-Time Loop

| Model (`5,000` steps, `n_action_steps = 50`) | Standard Success (40 unseen) | Counterfactual Switch Acc (20×2) | Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scripted Expert (Oracle)** | 100.0% *(40/40)* | 100.0% | — | — | — |
| **SmolVLA Baseline** *(clean train)* | 22.5% | 10.0% | 12.54 | 6.16 | **79.8 Hz** |
| **SmolVLA + Vision Aug** | **50.0%** | **15.0%** | 12.61 | 5.86 | **79.3 Hz** |

### 4.2 Harsh-Environment Visual Robustness Sweep (`severity = 1.0`)

| Perturbation Mode | SmolVLA Baseline | SmolVLA + Vision Aug | Absolute Gain |
| :--- | :---: | :---: | :---: |
| **`clean`** | 25.0% | **55.0%** | **+30.0 pp** |
| **`dust_haze`** | 5.0% | **50.0%** | **+45.0 pp** |
| **`low_light`** | 0.0% | **45.0%** | **+45.0 pp** |
| **`cam_jitter`** | 0.0% | **35.0%** | **+35.0 pp** |

Notably, domain randomization didn’t just rescue degraded regimes (`0% → 45%` under `low_light`, `5% → 50%` under `dust_haze`)—it also **more than doubled clean-scene generalization** (`25% → 55%`), improving every single `(material, hopper)` sub-task (`grey/left: 20% → 50%`, `grey/right: 20% → 40%`, `red/left: 20% → 60%`, `red/right: 30% → 50%`). Vision augmentation acted as strong spatial/appearance regularization against overfitting to the 160 training layouts.

### 4.3 Action-Chunking Horizon Ablation (`n_action_steps = 50` vs. `10`)

Why is **`p95` latency (`5.86 ms`) lower than `mean` latency (`12.61 ms`)**? Because with a 50-step chunk horizon, **49 out of 50 control ticks (98%)** simply pop a pre-computed action from the queue in `~5.8 ms`, while only **1 in 50 ticks (2%)** runs the heavy VLM + flow-matching pass (`~350 ms`)—falling above the 95th percentile.

Testing a tighter replanning horizon (`--n-action-steps 10`, replanning every `1.0 s`) on the 5k Baseline checkpoint with 10-step settled early termination revealed a sharp systems-vs-control trade-off:

| Baseline 5k Chunk Horizon | Standard Success | Counterfactual Switch Acc | Mean Steps to Success | Mean Latency (ms) | p95 Latency (ms) | Control Loop (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`n_action_steps = 50`** *(replan every 5.0 s)* | 22.5% *(40 eps)* | 10.0% *(20 pairs)* | — | **12.54** | **6.16** | **79.8 Hz** |
| **`n_action_steps = 10`** *(replan every 1.0 s)* | 20.0% *(20 eps)* | 0.0% *(10 pairs)* | 182.5 (`18.25 s`) | 73.38 | 683.62 | **13.6 Hz** |

Replanning 5× more frequently dropped effective throughput by **5.8×** (`79.8 Hz → 13.6 Hz`), pushed the VLM forward pass directly into `p95` (`683.62 ms`), and **degraded** counterfactual accuracy (`10.0% → 0.0%`) because replanning mid-trajectory exposed the clean-trained policy to out-of-distribution intermediate states (covariate shift).

---

## 5. Honest Failure Analysis: Why 50% Standard vs. 15% Counterfactual?

Reporting headline gains without diagnosing failure modes hides the hardest part of VLA training. Three factors explain the gap between `50.0%` standard success and `15.0%` counterfactual switch accuracy at `5,000` steps:

1. **Strict paired metric math:** `prompt_switch_accuracy` marks a scene correct **only if both** contrasting prompts succeed on the identical initial seed with **zero** wrong-material or wrong-hopper contamination (`res_a["success"] and res_b["success"]`). Even if two prompts behaved independently at a `50%` single-episode rate, the expected paired score is only:
   $$0.50 \times 0.50 = 25.0\%$$
   The observed `15.0%` therefore reflects both compounded rollout variance and under-converged language conditioning.
2. **Low effective training epochs:** `5,000` gradient steps at `batch_size = 32` is only ~5 epochs over `31,040` frames (`160` episodes, `40` per task, with `35%` paraphrased prompts)—enough to learn scooping kinematics and visual invariance, but early for robust counterfactual language switching.
3. **Open-loop scoop drift:** Under `5.0 s` open-loop chunks, small early alignment errors during bucket insertion can cause an empty or partial scoop without mid-phase visual correction.

*(Transparency note: Per-episode `target_in_target_hopper` and `contamination_count` fields are already logged in `results_5k/metrics.json` on Hugging Face Hub, though we have not yet tallied an aggregate breakdown of empty scoop vs. wrong material vs. wrong hopper across all 40/20 rollouts. Likewise, a `10,000`-step `smolvla_augmented` checkpoint has finished training, and its full evaluation sweep is queued next.)*

---

## 6. What’s Built Next & v2 Roadmap

To turn `vla-quarry-benchmark` from a single-model SmolVLA experiment into a **model-agnostic VLA training, evaluation, and edge-deployment framework**, I have already implemented and unit-tested (`5/5 pytest` passing) the v2 training architecture locally, and mapped out three concrete empirical milestones:

### Already Implemented Locally (`v2` Architecture)
- **Model-Agnostic Policy Registry (`src/policies/registry.py`):** Clean unified interface supporting **`SmolVLA`**, **`ACTPolicy`**, and **`DiffusionPolicy`** swapped via YAML configs (`configs/`).
- **Selective VLM LoRA + Full-Rank Action Head (`src/train/train_policy.py`):** Supports `--use-lora` (`r = 16` on the VLM backbone while keeping the continuous Flow-Matching Action Expert full-rank) with clean `merge_and_unload()` checkpoint export, automatic trainable parameter counting (`count_parameters`), `peak_vram_gb` logging, W&B tracking (`--wandb`), and multi-checkpoint evaluation (`--checkpoints`).

### Next Empirical Milestones
1. **10k Scaling Evaluation:** Benchmark the completed `10,000`-step `smolvla_augmented` checkpoint across standard generalization, counterfactual prompt switching, and the 4-mode perturbation sweep.
2. **Multi-Policy & PEFT Ablation:** Run head-to-head comparisons of **Selective VLM LoRA vs. Full Action-Head Fine-Tuning** (VRAM, trainable %, closed-loop success) alongside **non-language baselines (`ACT`, `Diffusion Policy`)** on the identical counterfactual suite to quantify the exact lift of language conditioning.
3. **Edge VLA Control (`edge-vla-control`):** Combine this robotics benchmark with my Master’s thesis work on LLM quantization at NXP Semiconductors:
   - **Selective mixed-precision quantization:** Quantize the VLM/LLM backbone to INT8/INT4 while preserving FP16/BF16 on the vision encoder and continuous Flow-Matching Action Expert, mapping latency vs. success Pareto curves across `torch.compile`, ONNX Runtime, and TensorRT.
   - **Real-time staleness sweeps:** Measure closed-loop degradation across `chunk_horizon × injected_latency (0–300 ms)` and synchronous vs. asynchronous chunk execution.
   - **Jetson Orin & ROS2 deployment:** Decouple perception/control into a ROS2-ready Policy Server/Client targeting **NVIDIA Jetson Orin**, with sim-to-real checkpoint rank-correlation metrics (MMRV / Pearson correlation).

---

## References & Links

- **Project Repository:** [github.com/guohere/vla-quarry-benchmark](https://github.com/guohere/vla-quarry-benchmark)
- **Checkpoints, Dataset & HD Rollouts:** [huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla](https://huggingface.co/deepfakehiddenlayer/vla-quarry-smolvla)
- **SmolVLA:** Shukor et al., *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)) · [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- **Flow Matching:** Lipman et al., *Flow Matching for Generative Modeling* ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747))
- **Action Chunking (ACT) & Diffusion Policy:** Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* ([arXiv:2303.04137](https://arxiv.org/abs/2303.04137))
- **Physics Engine:** Todorov et al., *MuJoCo: A physics engine for model-based control* ([mujoco.org](https://mujoco.org))
