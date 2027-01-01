---
title: 'Semantic VLM Auditing'
titleDe: 'Semantic VLM Auditing'
summary: 'Structured visual scene and safety-compliance auditing with Qwen2.5-VL / Qwen3-VL, calibrated SigLIP 2 fusion, PEFT LoRA, unseen typographic prompt-injection tests, and a FastAPI + Gradio app.'
summaryDe: 'Strukturiertes visuelles Sicherheits-Auditing mit Qwen2.5-VL / Qwen3-VL, kalibrierter SigLIP-2-Fusion, PEFT-LoRA, Prompt-Injection-Stresstests und einer FastAPI- + Gradio-Oberfläche.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'AI Engineer & Author'
roleDe: 'AI Engineer & Autor'
status: 'Completed'
metrics: '0.854 Hazard F1 · 0.929 AUROC · 0.060 ECE · 100% strict JSON · 20.6% FN-ASR with calibrated fusion'
metricsDe: '0,854 Hazard-F1 · 0,929 AUROC · 0,060 ECE · 100 % striktes JSON · 20,6 % FN-ASR mit kalibrierter Fusion'
tags: ['Qwen2.5-VL', 'SigLIP 2', 'PEFT LoRA', 'FastAPI', 'Gradio']
repoName: 'guohere/Semantic_VLM'
repoUrl: 'https://github.com/guohere/Semantic_VLM'
demoUrl: 'https://guohere.github.io/Semantic_VLM/'
coverImage: 'https://raw.githubusercontent.com/guohere/Semantic_VLM/master/assets/real_samples_demo.png'
coverAlt: 'Real construction-site hard-hat compliance photos alongside unseen typographic prompt-injection stress tests'
coverBg: 'dark'
featured: true
order: 4
---

## Overview

**Semantic VLM Auditing** is a modular visual safety-compliance auditing laboratory built on **Qwen2.5-VL / Qwen3-VL** and **SigLIP 2**, verified on real construction-site photographs (`keremberke/hard-hat-detection`) on an NVIDIA L4 GPU.

It systematically compares three methods:
1. **Zero-Shot Structured JSON Prompting:** Enforces a strict 5-field JSON schema with validity and repair telemetry.
2. **Multi-Modal Fusion & Calibration:** Combines fast **SigLIP 2 Base** visual scoring (`61.7 ms` L4 p50) with single-pass Qwen-VL token log-probabilities, sharply reducing calibration error and typographic prompt-injection vulnerability.
3. **PEFT LoRA Fine-Tuning (`r = 8`):** Assistant-only `-100` loss-masked LoRA fine-tuning with `merge_and_unload()` export and an interactive **FastAPI + Gradio** demonstrator.

Explore the full interactive walkthrough on the **[project page](https://guohere.github.io/Semantic_VLM/)**.

## Verified NVIDIA L4 Benchmark Results

| Method | Hazard F1 | AUROC | AP | ECE | Strict JSON | Unseen Typo FN-ASR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` (`Qwen2.5-VL-3B`) | 0.672 | 0.556 | 0.583 | 0.388 | **100.0%** | 50.0% |
| `siglip_only` (`SigLIP 2 Base`) | 0.692 | 0.781 | 0.799 | 0.103 | - | - |
| `fusion_calibrated` | 0.713 | 0.778 | 0.797 | 0.069 | **100.0%** | **20.6%** |
| **`lora` (`r = 8`, merged)** | **0.854** | **0.929** | **0.940** | **0.060** | **100.0%** | 39.4% |
