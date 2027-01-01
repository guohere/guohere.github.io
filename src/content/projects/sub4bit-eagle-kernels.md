---
title: 'Sub-4-Bit EAGLE-3 Kernels'
titleDe: 'Sub-4-Bit EAGLE-3 Kernels'
summary: 'Fused 2-bit (W2A16) and ternary OpenAI Triton GPU kernels plus C++17 AVX2/NEON T-MAC LUT CPU kernels built specifically for EAGLE-3 speculative draft layers.'
summaryDe: 'Fused-2-Bit-(W2A16)- und Ternär-GPU-Kernel in OpenAI Triton sowie C++17-AVX2/NEON-T-MAC-LUT-CPU-Kernel speziell für EAGLE-3-Draft-Layer beim Speculative Decoding.'
period: 'Dec 2026'
periodDe: 'Dez. 2026'
role: 'ML Systems Engineer'
roleDe: 'ML Systems Engineer'
status: 'Completed'
metrics: '5.36x to 14.94x CPU speedup over PyTorch FP32 (7.6x to 13.0x over naive 2-bit unpack) · 0.9998 cosine similarity'
metricsDe: '5,36x bis 14,94x CPU-Speedup gegenüber PyTorch FP32 (7,6x bis 13,0x gegenüber naivem 2-Bit-Unpack) · 0,9998 Kosinus-Ähnlichkeit'
tags: ['OpenAI Triton', 'C++17 AVX2 / NEON', '2-Bit Quantization', 'EAGLE-3', 'LUT Kernels']
repoName: 'guohere/sub4bit-eagle-kernels'
repoUrl: 'https://github.com/guohere/sub4bit-eagle-kernels'
coverImage: 'https://raw.githubusercontent.com/guohere/sub4bit-eagle-kernels/master/results/cpu_lut_benchmark.png'
coverAlt: 'CPU AVX2 T-MAC lookup-table 2-bit kernel benchmark against naive 2-bit unpacking and PyTorch FP32 on EAGLE-3 layer shapes'
coverBg: 'light'
featured: true
order: 8
---

## Overview

Built as a direct systems follow-up to my NXP Master's thesis on quantized EAGLE-3 speculative decoding, **sub4bit-eagle-kernels** implements real fused **2-bit (`W2A16`)** and **ternary (`{-1, 0, +1}`)** inference kernels on both GPU and CPU:

- **GPU Track (OpenAI Triton):** Coalesced 2-bit packing (`4 x uint2` per `uint8`), unified affine register dequantization, Split-K GEMV for `M=1` decoding, Split-K fused GEMM for `M=2..16`, and L2-swizzled Tensor Core GEMM.
- **CPU Track (C++17 + AVX2 / ARM NEON):** Minimal single-file (~350 LOC) **T-MAC-style `g=4` bit-serial LUT micro-kernel** using `_mm256_shuffle_epi8` (`VPSHUFB`) / NEON `vqtbl1q_s8` to replace expensive 2-bit unpacking.

> Read the full technical walkthrough in the **[Sub-4-Bit CPU Inference Kernels Blog Post](/blog/sub-4-bit-cpu-inference-kernels/)**.

## Verified Local CPU Results (x86_64 AVX2, `G=64`, `uint2`)

| EAGLE-3 Layer Shape (`N x K`) | C++ AVX2 LUT (ms) | Naive 2-Bit Unpack (ms) | PyTorch FP32 (ms) | Speedup vs. FP32 | Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3 fc (2048 x 4096)` | **0.197** | 1.505 | 1.057 | **5.36x** | 0.99983 |
| `Qwen3 qkv (4096 x 2048)` | **0.157** | 1.496 | 1.234 | **7.84x** | 0.99983 |
| `Qwen3 gate/up (6144 x 2048)` | **0.184** | 2.221 | 2.291 | **12.46x** | 0.99972 |
| `Qwen3 down (2048 x 6144)` | **0.259** | 2.173 | 1.991 | **7.68x** | 0.99983 |
| `Llama-1B gate/up (8192 x 2048)` | **0.219** | 2.856 | 3.280 | **14.94x** | 0.99981 |

![CPU speculative decoding bandwidth analysis across quantization levels](https://raw.githubusercontent.com/guohere/sub4bit-eagle-kernels/master/results/cpu_thesis_analysis.png)
