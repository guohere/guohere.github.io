---
title: 'FedAb: Cross-Pharma Federated LoRA Adaptation of ESM-2 for Antibody Developability'
titleDe: 'FedAb: Föderierte LoRA-Adaption von ESM-2 für Antikörper-Entwickelbarkeit'
summary: 'Governance-aware Federated Learning benchmark and wet-lab triage toolkit combining Flower (FedProx / FedAvg), PEFT LoRA on ESM-2 (150M), Rényi Differential Privacy, SHA-256 audit logging, and membership inference audits.'
summaryDe: 'Governance-orientiertes Federated-Learning-Benchmark- und Triage-Toolkit mit Flower (FedProx / FedAvg), PEFT-LoRA auf ESM-2 (150M), Rényi Differential Privacy, SHA-256-Audit-Log und Membership-Inference-Audits.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'ML Engineer & Author'
roleDe: 'ML Engineer & Autor'
status: 'Completed'
metrics: 'FedProx beats Local-Only & FedAvg (0.7084 AUROC, 53% lower ECE) with 98.77% bandwidth saved (7.04 MB vs 570.58 MB)'
metricsDe: 'FedProx übertrifft Local-Only & FedAvg (0,7084 AUROC, 53 % geringerer ECE) bei 98,77 % Bandbreitenersparnis (7,04 MB vs. 570,58 MB)'
tags: ['Federated Learning', 'Flower', 'ESM-2', 'PEFT LoRA', 'Differential Privacy', 'PyTorch', 'Docker']
repoUrl: 'https://github.com/guohere/fed_ab'
featured: true
order: 3
---

## Problem Statement

Pharmaceutical companies hold proprietary therapeutic antibody sequences that cannot leave internal data silos, yet isolated local datasets struggle to generalize to novel germline clusters. **FedAb** evaluates whether **Federated LoRA fine-tuning** of the `facebook/esm2_t30_150M_UR50D` protein language model can deliver strong, calibrated antibody developability screening across non-IID pharma cohorts with auditable privacy guarantees, engineered to train on a single 16 GB T4 GPU and run candidate triage on CPU.

## System Architecture & Governance

- **Zero-Leakage Bio-ML Splitting:** Uses `rapidfuzz` Levenshtein identity + `scipy` single-linkage clustering at `< 0.75` heavy-chain identity for strictly leakage-free train/test splits (`1,900` train vs. `509` novel held-out test antibodies on `SAbDab_Chen`). Decomposes single-linkage mega-clusters via **UPGMA** + stratified Dirichlet (`alpha = 0.5`) to form realistic non-IID silos (`[616, 455, 622, 207]`).
- **Communication-Efficient LoRA FL (`Flower`):** Adapts rank-16 PEFT LoRA on `query/key/value` plus a masked mean-pool head (`1.84M` trainable parameters = **1.23%** of backbone), shrinking wire payload from **`570.58 MB` to `7.04 MB` (98.77% reduction)** per round.
- **Privacy, Governance & Auditability:** Includes a pre-flight policy gate, per-round **Rényi Differential Privacy $(\varepsilon, \delta)$ accountant**, a tamper-evident **SHA-256 hash-chained `audit_log.jsonl`** (`47/47` rounds verified, zero raw sequence egress), and an empirical **Membership Inference Attack (MIA)** audit (`MIA AUROC = 0.4157` under `FedProx + DP`, confirming zero memorization advantage).
- **Production Triage Tooling:** Ships with a typed `fedab` CLI (`predict`, `audit`, `mia`), Gradio screening UI, temperature-scaled probabilities with a `< 50%` VH out-of-distribution guard, Dockerfile, and GitHub Actions CI (`pytest` + `mypy`).

## Benchmark Results (`SAbDab_Chen`, `< 0.75` Homology Split)

| Method | AUROC ↑ | AUPRC ↑ | Spearman ↑ | ECE ↓ | Accuracy ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pooled-Centralized** *(Upper Bound)* | **0.8266** | **0.4733** | **0.4335** | 0.0773 | **83.10%** |
| **FedProx (`mu = 0.05`, 8r × 1ep)** | **0.7084** | **0.3301** | **0.2767** | **0.0505** | **81.53%** |
| **FedAvg (`mu = 0.0`, 8r × 1ep)** | 0.7059 | 0.3002 | 0.2733 | 0.0854 | 78.00% |
| **Local-Only** *(Mean of 4 Silos)* | 0.6825 | 0.3208 | 0.2423 | 0.1066 | 80.70% |
| **FedProx + DP (`sigma = 0.1`)** | 0.6690 | 0.2761 | 0.2243 | 0.0440 | 82.12% |
| **FedProx + DP (`sigma = 0.5`)** | 0.6171 | 0.2677 | 0.1554 | 0.0142 | 82.12% |

![FedAb Method Comparison: Discrimination and Calibration](https://raw.githubusercontent.com/guohere/fed_ab/main/results/method_comparison.png)

![FedAb Federated Convergence Across Rounds](https://raw.githubusercontent.com/guohere/fed_ab/main/results/federated_convergence.png)

## Key Takeaways

1. **FedProx Stabilizes Non-IID Drift:** While `FedAvg` test loss degraded after Round 3 (`0.451 → 0.527`), `FedProx (mu = 0.05)` reduced test loss monotonically through Round 8 (`0.801 → 0.441`) and cut calibration error in half (`0.0505` vs. `0.1066` Local-Only).
2. **Multi-Metric Evaluation Under DP Noise:** High DP noise ($\sigma \ge 0.5$) collapses predictions toward the majority class (`82.12%`), making accuracy/ECE appear strong while true discrimination (`AUROC`, `Spearman`) degrades, proving why multi-metric reporting is essential in clinical screening.
