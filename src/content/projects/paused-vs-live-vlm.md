---
title: 'Paused vs. Live VLM'
titleDe: 'Paused vs. Live VLM'
summary: 'Playwright + 40 Hz virtual-clock closed-loop benchmark quantifying the real-time latency collapse cliff of compact VLMs (Qwen3.5-4B, Gemma-4-E4B) across paused oracle, live realtime, and dual-loop OpenCV reflex control.'
summaryDe: 'Playwright- und 40-Hz-Virtual-Clock-Benchmark zur Messung des Echtzeit-Latenz-Einbruchs kompakter VLMs (Qwen3.5-4B, Gemma-4-E4B) im Vergleich zwischen Paused-Oracle, Live-Realtime und OpenCV-Reflex-Steuerung.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'AI Engineer & Author'
roleDe: 'AI Engineer & Autor'
status: 'Completed'
metrics: '25 ms deterministic virtual clock (0.000 ms drift) · 3 control modes · 5 open-weight VLMs (2B to 4B)'
metricsDe: 'Deterministische 25-ms-Virtual-Clock (0,000 ms Drift) · 3 Steuermodi · 5 Open-Weight-VLMs (2B bis 4B)'
tags: ['Qwen3.5-4B', 'Gemma-4', 'Playwright', 'OpenCV', 'Closed-Loop Control']
repoName: 'guohere/paused-vs-live-vlm'
repoUrl: 'https://github.com/guohere/paused-vs-live-vlm'
coverImage: 'https://raw.githubusercontent.com/guohere/paused-vs-live-vlm/master/assets/demos/m2_flappy_seed42_250ms.gif'
coverAlt: 'Three-panel headless Chromium closed-loop demo comparing paused oracle, 250 ms delayed realtime, and fast OpenCV reflex control'
coverBg: 'dark'
featured: true
order: 3
---

## Overview

**Paused vs. Live VLM** is a controlled **Playwright + deterministic 40 Hz virtual-clock (`25 ms` tick)** benchmark that exposes the **Real-Time Latency Collapse Cliff** of compact open-weight Vision-Language Models in closed-loop control.

The exact same VLM is evaluated across three controlled execution modes:
1. **`paused_oracle`:** A deterministic JS clock hook freezes the world with zero drift while the VLM thinks.
2. **`raw_realtime`:** The environment advances by the VLM's actual measured inference latency (`infer_ms`), showing how latency breaks reactive control.
3. **`action_chunked_cv`:** Dual-loop System-2 VLM planning paired with a `<10 ms` pixel-only OpenCV System-1 reflex tracker (`cv_reflex.py`).

## Evaluated Compact VLM Lineup

- **`Qwen/Qwen3.5-4B`** (150 visual tokens on 320x480, `enable_thinking=False`)
- **`google/gemma-4-E4B-it`** and **`google/gemma-4-E2B-it`** (dynamic soft vision token budgets: 70 / 140 / 280)
- **`Qwen/Qwen3-VL-4B-Instruct`** and **`mistralai/Ministral-3-3B-Instruct-2512`**

![Dino three-panel real-Chromium closed-loop control demo](https://raw.githubusercontent.com/guohere/paused-vs-live-vlm/master/assets/demos/m2_dino_seed42_250ms.gif)

![Latency collapse cliff plot across control modes](https://raw.githubusercontent.com/guohere/paused-vs-live-vlm/master/outputs/results/fig1_latency_collapse_cliff.png)
