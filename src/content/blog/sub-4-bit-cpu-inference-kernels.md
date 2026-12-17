---
title: 'How Sub-4-Bit CPU Inference Kernels Actually Work: LUTs, Bit-Packing & Fused Dequantization'
titleDe: 'Wie Sub-4-Bit-CPU-Inferenzkernel wirklich funktionieren: LUTs, Bit-Packing & Fused Dequantisierung'
description: 'Why naive 2-bit and 1-bit quantization fails to speed up CPU inference, and how real sub-4-bit kernels (T-MAC, bitnet.cpp TL1/TL2/I2_S, and llama.cpp Q2_K/TQ1_0) eliminate unpacking overhead using SIMD lookup tables, plus how the same ideas translate to Triton/CUDA on GPUs.'
descriptionDe: 'Warum naive 2-Bit- und 1-Bit-Quantisierung auf CPUs oft langsamer ist, und wie echte Sub-4-Bit-Kernel (T-MAC, bitnet.cpp TL1/TL2/I2_S und llama.cpp Q2_K/TQ1_0) mithilfe von SIMD-Lookup-Tabellen den Unpacking-Overhead beseitigen, inklusive Brücke zu Triton/CUDA auf GPUs.'
pubDate: 2026-12-05
category: 'Engineering'
tags: ['Quantization', 'Sub-4-Bit Kernels', 'T-MAC', 'bitnet.cpp', 'llama.cpp', 'SIMD', 'Triton']
featured: true
---

In my Master’s thesis on quantization and speculative decoding at NXP Semiconductors, we trained **EAGLE-3** draft models down to **2-bit and 1-bit** with Quantization-Aware Training (QAT), recovering FP32 token acceptance rates. Yet on standard CPU runtimes, dropping from 4-bit to 2-bit or 1-bit often delivers **zero speedup (or even a slowdown)** unless you replace generic 8-bit unpacking with a **true sub-4-bit kernel**.

This post breaks down **why naive sub-4-bit inference stalls on CPUs**, how state-of-the-art kernels (**T-MAC**, **`bitnet.cpp`**, and **`llama.cpp`**) solve it at the SIMD register level using official paper schematics and concise pseudocode, and how the same principles carry over to **Triton / CUDA** on GPUs.

---

## 1. The Unpacking Wall: Why Sub-4-Bit Models Stall Without Real Kernels

During autoregressive LLM decoding (`batch = 1`), matrix-vector multiplication (GEMV) is **memory-bandwidth-bound**: moving weights from RAM into CPU registers dominates runtime. In theory, shrinking weights from 4-bit → 2-bit → 1-bit cuts memory traffic by 2×–4× and should scale throughput linearly.

In practice, CPUs have **no native 1-bit, 2-bit, or 3-bit multiply-add (MAC) instructions**; hardware SIMD units operate on `int8`, `int16`, or `fp16/fp32`. Traditional mixed-precision GEMV (`mpGEMV`) therefore executes **decode-then-MAC**:

1. Load packed 2-bit or 3-bit weights from RAM.
2. Bit-shift, mask, and unpack them into `int8` or `fp16` registers.
3. Run standard `int8` dot-product (`DOT` / `VNNI`) or `fp16` FMA instructions.

Below 4 bits, **step 2 (bit-manipulation & unpacking) explodes**. As Microsoft’s T-MAC benchmark demonstrates across Apple M2, Raspberry Pi 5, Jetson AGX Orin, and x86 Surface CPUs, unpacking-based `llama.cpp` stops improving below 4-bit (and even gets **~15% slower at 3-bit than 4-bit**), whereas lookup-table (LUT) kernels scale **linearly faster all the way down to 1-bit**:

![T-MAC vs llama.cpp Single-Thread GEMV Latency from 4-bit down to 1-bit](https://raw.githubusercontent.com/microsoft/T-MAC/main/assets/gemv_t1.png)

*Figure 1: Single-thread GEMV latency (`ms`, lower is better) across Apple M2, Raspberry Pi 5, Jetson AGX Orin, and Surface CPU. Unpacking-based `llama.cpp` (teal) plateaus or slows down below 4 bits, while LUT-based `T-MAC` (coral) scales linearly from 4-bit down to 1-bit. Source: Wei et al., [T-MAC (EuroSys 2025, arXiv:2407.00088)](https://arxiv.org/abs/2407.00088) · [microsoft/T-MAC](https://github.com/microsoft/T-MAC).*

---

## 2. Taxonomy of Sub-4-Bit CPU Kernels

Modern CPU sub-4-bit kernels fall along two orthogonal axes: **(a) Compute paradigm** (Multiply-Add `MAD` vs. Lookup Table `LUT`) and **(b) Grouping granularity** (`Bit-wise` bit-planes vs. `Element-wise` weight tuples).

![Taxonomy of Sub-4-Bit Edge mpGEMM Kernels](https://paper-assets.alphaxiv.org/figures/2502.11880/x3.png)

*Figure 2: The 2×2 design space of low-bit CPU `mpGEMM` kernels, contrasting `llama.cpp` (`QX_K`, `TQX_0`), `T-MAC`, and `bitnet.cpp` (`TL`, `I2_S`). Source: Wang et al., [Bitnet.cpp (arXiv:2502.11880)](https://arxiv.org/abs/2502.11880).*

![MAD vs Bit-Wise LUT vs Element-Wise LUT Computation](https://paper-assets.alphaxiv.org/figures/2502.11880/x4.png)

*Figure 3: Computing the dot product of 4 activations $[x, y, z, m]$ and 4 ternary weights $[a, b, c, d]$ via **(1) MAD-based** multiply-accumulate, **(2) Bit-wise LUT (T-MAC)**, and **(3) Element-wise LUT (`bitnet.cpp` TL)**. Source: Wang et al., [Bitnet.cpp (arXiv:2502.11880)](https://arxiv.org/abs/2502.11880).*

| Framework / Kernel | Category | Weight Format & Packing | Effective Bits/Weight | Best Use Case |
| :--- | :--- | :--- | :---: | :--- |
| **`llama.cpp` `Q2_K`** | Bit-wise MAD | 256-elem super-block: 16 sub-blocks of 16 weights (`2-bit` quants + 4-bit sub-scales/mins + two `fp16` super-scales) | ~2.63 bpw | General 2-bit PTQ models (`GGUF`) |
| **`llama.cpp` `TQ1_0`** | Element-wise MAD | Packs **5 ternary trits per byte** ($3^5 = 243 < 256$) across 240 elems + 4/byte for last 16 + `fp16` scale | **1.6875 bpw** | Tightest memory footprint for ternary models |
| **`llama.cpp` `TQ2_0`** | Element-wise MAD | Packs **4 ternary weights per byte** (2 bits each) across 256 elems + `fp16` scale | 2.0625 bpw | Faster than `TQ1_0` on compute-bound CPUs |
| **`bitnet.cpp` `I2_S`** | Element-wise MAD | 2-bit ternary weights + per-tensor `int8` activation scaling (matches BitNet b1.58 training exactly; supports $K \bmod 128 = 0$) | 2.0 bpw | **Exact lossless** inference for BitNet b1.58 |
| **`T-MAC`** | Bit-wise LUT | Decomposes any $n$-bit weight ($n \in \{1,2,3,4\}$) into $n$ 1-bit planes; 4 bits → 16-entry in-register LUT | $1.0\text{–}4.0$ bpw | Unified 1/2/3/4-bit CPU kernel (GPTQ, QAT, BitNet) |
| **`bitnet.cpp` `TL1` / `TL2`** | Element-wise LUT | `TL1` (ARM): 2 ternary weights → $3^2=9$ LUT (4-bit idx). `TL2` (x86): **3 ternary weights → 5 bits** (4-bit idx + 1-bit sign) | **2.0 / 1.67 bpw** | Fastest ternary CPU inference (up to 6.2× over FP16) |

---

## 3. Inside T-MAC: Turning Multiplication into SIMD Table Lookups

**T-MAC** (*EuroSys 2025*, Microsoft Research) makes a simple but radical observation: **for 1-bit weights, multiplication is just conditional addition.** And if you group $g = 4$ 1-bit weights together, there are only $2^4 = 16$ possible binary patterns (`0000` through `1111`).

Instead of unpacking weights and multiplying them by activations $[a_0, a_1, a_2, a_3]$ thousands of times across every output row $M$, T-MAC:
1. **Offline (once before serving):** Decomposes an $n$-bit integer weight matrix $W$ into $n$ separate **1-bit matrices** ($W = \sum_{b=0}^{n-1} 2^b W^{(b)}$), packs every $g = 4$ weights along $K$ into a 4-bit LUT index (`0..15`), and tiles/interleaves them for sequential cache-friendly loads.
2. **Online: Precompute LUT (tiny cost, $O(K)$):** For each group of 4 activations $[a_0, a_1, a_2, a_3]$, precompute all $2^4 = 16$ partial sums ($\pm a_0 \pm a_1 \pm a_2 \pm a_3$). Because the table is reused across **all $M$ rows** (e.g., $M = 4096$), building the LUT costs almost nothing!
3. **Online: In-Register SIMD Lookup (`TBL` / `PSHUFB`):** Load the 16-entry `int8[16]` table directly into a **single 128-bit CPU SIMD register** (ARM NEON `vqtbl1q_s8`, or duplicated across both 128-bit lanes of a 256-bit x86 AVX2 `_mm256_shuffle_epi8` register). One single-cycle shuffle instruction performs **16 (ARM) or 32 (AVX2) 4-element dot products simultaneously, with zero multiplications!**
4. **Online: Bit-Serial Shift-and-Add:** Combine the $n$ bit-planes using powers of two ($\text{acc}_0 + 2 \cdot \text{acc}_1 + \dots$) and multiply once by the block scale.

![T-MAC Offline Bit-Serial Decomposition and Online LUT Execution](https://paper-assets.alphaxiv.org/figures/2407.00088/x2.png)

*Figure 4: T-MAC end-to-end architecture: offline bit-serial decomposition & tile permutation (top) paired with online LUT precomputation, SIMD table lookup, and bit-serial aggregation (bottom). Source: Wei et al., [T-MAC (EuroSys 2025, arXiv:2407.00088)](https://arxiv.org/abs/2407.00088).*

![T-MAC Hardware Register-Level Execution vs llama.cpp DOT](https://paper-assets.alphaxiv.org/figures/2407.00088/x3.png)

*Figure 5: Register-level micro-kernel comparison: T-MAC (left) loads one 16-byte LUT into a SIMD register and executes `TBL` (`PSHUFB` on x86) across 32 output rows at once, whereas `llama.cpp` (right) decodes packed weights into `int8` before running `DOT`. Source: Wei et al., [T-MAC (EuroSys 2025, arXiv:2407.00088)](https://arxiv.org/abs/2407.00088).*

### Three Systems Tricks That Make LUTs Actually Fast
Building a naive LUT in RAM would be *slower* than FMA due to random memory accesses. T-MAC makes LUTs beat FMA via three crucial engineering optimizations:
- **Mirror Consolidation:** Every positive combination $(+a_0 + a_1 + a_2 + a_3)$ is the exact negation of $(-a_0 - a_1 - a_2 - a_3)$, cutting table precomputation and storage in **half** losslessly.
- **Table Quantization:** Quantizing the 16-entry table dynamically from `fp16` to `int8` (per 4-activation group!) lets the **entire 16-byte table fit inside one 128-bit SIMD register** without spilling to L1 cache.
- **Temporal-First (`K`-First) Axis Reordering:** Traditional GEMM loops over output rows $M$ then reduction axis $K$. T-MAC loops over a tile of $K$ **first**, builds one tiny register-resident LUT, and sweeps it across a wide tile of $M$ rows (`M_tm = 32+`) so the LUT stays hot in registers.

### Pseudocode: 2-Bit Bit-Serial LUT GEMV Kernel (`y = W_2bit @ x`)

```python
# OFFLINE (done once when saving model weights):
# Split 2-bit weight matrix W[M, K] (values in {0,1,2,3}) into bit-plane 0 and bit-plane 1.
# Pack every group of g=4 consecutive bits along K into a 4-bit index in [0..15].
W_idx_bit0 = pack_4bits_per_nibble(W & 1)             # shape [M, K/4], 4 bits per entry
W_idx_bit1 = pack_4bits_per_nibble((W >> 1) & 1)      # shape [M, K/4], 4 bits per entry

# ONLINE (executed per decode token on CPU):
y = zeros(M, dtype=float32)
for k_group in range(0, K, 4):                        # 1. Temporal-first loop along K
    a0, a1, a2, a3 = x[k_group : k_group + 4]
    # 2. Precompute all 16 sums for this 4-activation group -> quantize to int8[16]
    lut_i8, lut_scale = quantize_to_int8([
        b0*a0 + b1*a1 + b2*a2 + b3*a3                 # all 16 patterns 0000..1111
        for b0, b1, b2, b3 in binary_4bit_patterns()
    ])
    lut_reg = simd_load_128bit(lut_i8)                # stays resident in 1 SIMD register!

    # 3. Sweep across all M output rows reusing the SAME register-resident LUT
    for m_tile in range(0, M, 32):
        idx0 = unpack_nibbles_to_u8(W_idx_bit0[m_tile:m_tile+32, k_group//4])
        idx1 = unpack_nibbles_to_u8(W_idx_bit1[m_tile:m_tile+32, k_group//4])

        # Single SIMD instruction: NEON vqtbl1q_s8 / AVX2 _mm256_shuffle_epi8
        sum_bit0 = simd_table_lookup(lut_reg, idx0)   # 32 parallel lookups, 0 multiplies
        sum_bit1 = simd_table_lookup(lut_reg, idx1)

        # 4. Bit-serial combine (bit0 + 2 * bit1) and accumulate with scale
        y[m_tile:m_tile+32] += (sum_bit0 + 2 * sum_bit1) * lut_scale * weight_scale[m_tile:m_tile+32]
```

*Source: Algorithm 1 & §3–§4 of Wei et al., [T-MAC (EuroSys 2025, arXiv:2407.00088)](https://arxiv.org/abs/2407.00088).*

---

## 4. Going Sub-2-Bit: `bitnet.cpp` (`TL1`/`TL2`) & `llama.cpp` (`TQ1_0`)

Ternary weights $\{-1, 0, +1\}$ carry only $\log_2(3) \approx 1.58$ bits of information, which creates a **memory alignment dilemma**:
- Storing each ternary weight in **2 bits** (`TQ2_0`, `I2_S`, or 2-bit T-MAC) is byte-aligned and fast, but wastes `26%` extra memory bandwidth.
- Packing **5 trits per byte** (`llama.cpp` `TQ1_0`, since $3^5 = 243 < 256$) reaches **`1.6875 bpw`**, but requires integer divisions/multiplies by 3 to unpack every trit.

**`bitnet.cpp` (`TL2`, Microsoft, Feb 2025)** solves both alignment and sub-2-bit packing simultaneously with **Signed-Unsigned Weight Splitting**:
1. Group **3 ternary weights** together ($3^3 = 27$ combinations).
2. Apply **mirror symmetry** ($-w$ is the negation of $+w$): `27` combinations shrink to **14 unsigned entries (`0..13`)**, which fit cleanly in a **4-bit SIMD LUT index** (`0..15`) plus **1 separate sign bit**.
3. Store the **4-bit indices** in one packed byte array (two 4-bit nibbles per byte, perfectly aligned!) and the **1-bit signs** in a separate bitmask array (8 signs per byte, also perfectly aligned!). Total storage: **5 bits per 3 weights = `1.67 bpw`**, with **zero misaligned 5-bit loads**!

![bitnet.cpp TL2 Signed-Unsigned Weight Splitting Workflow](https://paper-assets.alphaxiv.org/figures/2502.11880/x5.png)

*Figure 6: `bitnet.cpp` `TL2` kernel: grouping 3 ternary weights into a byte-aligned 4-bit LUT index (0..13) plus a separate 1-bit sign array achieves `1.67 bpw` while keeping SIMD `PSHUFB` lookups fully aligned. Source: Wang et al., [Bitnet.cpp (arXiv:2502.11880)](https://arxiv.org/abs/2502.11880) · [microsoft/BitNet](https://github.com/microsoft/BitNet).*

*(Note on exact lossless inference: `bitnet.cpp` also ships `TL1_1`/`TL2_1` using int16 split-byte pack/unpack lookups without extra LUT quantization, plus `I2_S`, an element-wise MAD kernel matching BitNet b1.58’s per-tensor INT8 activation scaling exactly.)*

---

## 5. How the Same Problem Maps to GPU Kernels (Triton / CUDA)

If you move from **CPU** to **GPU** (Triton or CUDA), the bottleneck is still **memory bandwidth** (HBM → SRAM/registers), but the winning compute strategy flips:

| Dimension | CPU Sub-4-Bit Kernel (`C++` / NEON / AVX2) | GPU Sub-4-Bit Kernel (`Triton` / `CUDA`) |
| :--- | :--- | :--- |
| **Hardware Bottleneck** | Weak SIMD FMA throughput + unpacking instructions compete directly with compute | Massive Tensor Core / FP16 ALU headroom; HBM memory bandwidth is the bottleneck |
| **Winning Mechanism** | **In-register LUT (`TBL` / `PSHUFB`)** to eliminate multiplies and bit-unpacking overhead | **Fused Dequant-GEMM:** keep weights packed (`2-bit` / `4-bit`) in HBM, unpack in **registers/SRAM** on the fly, feed straight into `tl.dot` / Tensor Cores |
| **Why Fusion Matters** | Avoids writing unpacked `int8` weights back to L1/L2 cache | Avoids materializing an unpacked `fp16` weight matrix in HBM (which would erase the 4×–8× bandwidth win!) |

### Pseudocode: Fused 2-Bit Dequantize + MatMul Tile in Triton

```python
# Inside a Triton kernel computing tile C[m_block, n_block] = A[m_block, :] @ W_2bit[:, n_block]
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

for k in range(0, K, BLOCK_K):
    a_tile = tl.load(A_ptr + offsets_a)                         # [BLOCK_M, BLOCK_K] fp16

    # Load packed uint8 weights (4 x 2-bit weights per byte) from HBM -> 4x less memory traffic!
    w_packed = tl.load(W_packed_ptr + offsets_w)                # [BLOCK_K // 4, BLOCK_N] uint8
    scale = tl.load(Scale_ptr + offsets_scale)                  # group scale (fp16)

    # Unpack 2-bit -> fp16 INSIDE REGISTERS (never written back to HBM!)
    shifts = tl.arange(0, 4) * 2                                # shifts: [0, 2, 4, 6]
    w_int2 = (w_packed[:, None, :] >> shifts[None, :, None]) & 0x3
    w_fp16 = ((w_int2.to(tl.float16) - zero_point) * scale).reshape(BLOCK_K, BLOCK_N)

    acc += tl.dot(a_tile, w_fp16)                               # Tensor Core MMA

tl.store(C_ptr + offsets_c, acc.to(tl.float16))
```

Notice the unifying principle across **both CPU and GPU**: you **never** unpack a full sub-4-bit weight matrix in RAM/HBM. Every bit stays packed until the exact instant it enters a register, where CPUs consume it via **SIMD `TBL`/`PSHUFB` table lookups** and GPUs unpack it in registers straight into **Tensor Core `dot` tiles**.

---

## 6. Four-Step Checklist for Building Your First Sub-4-Bit Kernel

If you want to bridge QAT research (like 2-bit / 1-bit EAGLE-3 drafts) into real measured latency gains:

1. **Micro-benchmark one real layer first:** Pick a single linear projection from your model (e.g., an EAGLE-3 draft MLP `down_proj` or `qkv_proj`) and compare your kernel’s effective bandwidth (`GB/s`) against the hardware’s theoretical memory ceiling (`STREAM` / `CUDA` bandwidth) and an `int4` / `fp16` baseline.
2. **Match QAT format 1:1 to kernel layout:** Align block size (e.g., 32, 64, or 128), zero-point / symmetry (symmetric ternary `{-1, 0, +1}` vs. asymmetric `uint2`), and scale dtype (`fp16` per group) during training so deployment requires zero lossy re-quantization.
3. **Verify numerically before optimizing:** Assert `max_abs_err` and `cosine_similarity` against an FP32 dequantized PyTorch reference across edge shapes (non-multiple-of-128 `K`, `batch = 1`, and small speculative verification batches `batch = 4..8`).
4. **Profile end-to-end speculative rounds:** Measure whether shrinking draft weight bytes actually moves end-to-end tokens/sec once LM-head projection and target verification are included.

---

## References & Official Sources

- **T-MAC (EuroSys 2025):** Wei et al., *T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge* ([arXiv:2407.00088](https://arxiv.org/abs/2407.00088)) · [microsoft/T-MAC GitHub](https://github.com/microsoft/T-MAC)
- **`bitnet.cpp` (System Paper & Technical Report):** Wang et al., *Bitnet.cpp: Efficient Edge Inference for Ternary LLMs* ([arXiv:2502.11880](https://arxiv.org/abs/2502.11880)); *1-bit AI Infra: Part 1.1* ([arXiv:2410.16144](https://arxiv.org/abs/2410.16144)) · [microsoft/BitNet GitHub](https://github.com/microsoft/BitNet)
- **BitNet b1.58:** Ma et al., *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* ([arXiv:2402.17764](https://arxiv.org/abs/2402.17764))
- **`llama.cpp` Low-Bit & Ternary Formats:** [`ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) · [GGML Quant Type Documentation (Discussion #17393)](https://github.com/ggml-org/llama.cpp/discussions/17393) · [Ternary Packing (`TQ1_0` / `TQ2_0`) Explanation](https://compilade.net/blog/ternary-packing)
- **Triton GPU Kernels:** [OpenAI Triton Tutorials (Vector Add, Fused Softmax, Matrix Multiplication)](https://triton-lang.org/main/getting-started/tutorials/index.html)
