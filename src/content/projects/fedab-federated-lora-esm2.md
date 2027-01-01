---
title: 'FedAb: Federated LoRA ESM-2'
titleDe: 'FedAb: Föderiertes LoRA für ESM-2'
summary: 'Cross-pharma federated LoRA fine-tuning of ESM-2 (150M) for antibody developability using Flower (FedProx / FedAvg), Rényi Differential Privacy, and SHA-256 audit logging.'
summaryDe: 'Föderiertes LoRA-Fine-Tuning von ESM-2 (150M) für Antikörper-Entwickelbarkeit über Pharma-Silos hinweg mit Flower (FedProx / FedAvg), Rényi Differential Privacy und SHA-256-Audit-Log.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'ML Engineer & Author'
roleDe: 'ML Engineer & Autor'
status: 'Completed'
metrics: 'FedProx beats Local-Only & FedAvg (0.7084 AUROC, 53% lower ECE) with 98.77% bandwidth saved (7.04 MB vs 570.58 MB)'
metricsDe: 'FedProx übertrifft Local-Only & FedAvg (0,7084 AUROC, 53 % geringerer ECE) bei 98,77 % Bandbreitenersparnis (7,04 MB vs. 570,58 MB)'
tags: ['Federated Learning', 'Flower', 'ESM-2', 'PEFT LoRA', 'Differential Privacy']
repoName: 'guohere/fed_ab'
repoUrl: 'https://github.com/guohere/fed_ab'
coverImage: 'https://raw.githubusercontent.com/guohere/fed_ab/master/results/method_comparison.png'
coverAlt: 'FedAb benchmark comparing Pooled-Centralized, FedProx, FedAvg, Local-Only, and Differential Privacy across AUROC and calibration'
coverBg: 'light'
featured: true
order: 9
---

## Overview

**FedAb** evaluates whether **Federated LoRA fine-tuning** of `facebook/esm2_t30_150M_UR50D` can deliver calibrated antibody developability screening across isolated non-IID pharmaceutical silos without raw sequence sharing.

- **Zero-Leakage Homology Splitting:** Uses `rapidfuzz` Levenshtein identity + `scipy` clustering at `< 0.75` heavy-chain identity (`1,900` train across 4 non-IID silos vs. `509` novel held-out antibodies on `SAbDab_Chen`).
- **98.77% Bandwidth Reduction:** Rank-16 PEFT LoRA (`1.84M` trainable parameters = `1.23%`) cuts per-round wire payload from `570.58 MB` to `7.04 MB`.
- **Governance & Privacy:** Includes a Rényi Differential Privacy accountant, tamper-evident SHA-256 hash-chained `audit_log.jsonl`, and Membership Inference Attack (MIA) auditing (`MIA AUROC = 0.4157`).

## Benchmark Results (`SAbDab_Chen`, `< 0.75` Homology Split)

| Method | AUROC | AUPRC | Spearman | ECE | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pooled-Centralized** *(Upper Bound)* | **0.8266** | **0.4733** | **0.4335** | 0.0773 | **83.10%** |
| **FedProx (`mu = 0.05`, 8r x 1ep)** | **0.7084** | **0.3301** | **0.2767** | **0.0505** | **81.53%** |
| **FedAvg (`mu = 0.0`, 8r x 1ep)** | 0.7059 | 0.3002 | 0.2733 | 0.0854 | 78.00% |
| **Local-Only** *(Mean of 4 Silos)* | 0.6825 | 0.3208 | 0.2423 | 0.1066 | 80.70% |
| **FedProx + DP (`sigma = 0.1`)** | 0.6690 | 0.2761 | 0.2243 | 0.0440 | 82.12% |

![FedAb Federated Convergence Across Rounds](https://raw.githubusercontent.com/guohere/fed_ab/master/results/federated_convergence.png)
