---
title: 'Master Thesis Notes: Quantization & Speculative Decoding (EAGLE-3) for Edge AI'
titleDe: 'Notizen zur Masterarbeit: Quantisierung & Speculative Decoding (EAGLE-3) für Edge AI'
description: 'Visual and concise notes from my Master’s thesis at NXP Semiconductors: how EAGLE-3 speculative decoding, RTN quantization, and QAT (STE) work, with original paper figures, clean pseudocode, and source references.'
descriptionDe: 'Kompakte und visuelle Notizen zu meiner Masterarbeit bei NXP Semiconductors: wie EAGLE-3 Speculative Decoding, RTN-Quantisierung und QAT (STE) funktionieren – mit Originalgrafiken, Pseudocode und Quellen.'
pubDate: 2026-11-24
updatedDate: 2026-12-04
category: 'Master Thesis'
tags: ['Quantization', 'RTN', 'Speculative Decoding', 'EAGLE-3', 'QAT', 'ONNX Runtime']
featured: true
---

## 1. Why Study Quantization + Speculative Decoding Together?

Both **quantization** and **speculative decoding** speed up LLM inference, yet combining them naively on edge CPUs can actually slow down generation. Once the target model is quantized (e.g., W4A8 or W8A8), its memory bottleneck shrinks, so any extra draft latency or drop in token acceptance rate immediately erodes net throughput.

In my Master’s thesis at **NXP Semiconductors**, I evaluated **Qwen3-1.7B** and **Llama-3.2-1B-Instruct** paired with **EAGLE-3** drafts across an independent target (FP32 → 2-bit) and draft (FP32 → 1-bit) precision matrix on **ONNX Runtime**.

---

## 2. How EAGLE-3 Speculative Decoding Works

Standard decoding runs the full LLM once per token. Speculative decoding pairs it with a tiny **draft head** that guesses $K$ future tokens cheaply, while the **target model** verifies all $K$ tokens in **one parallel forward pass**, guaranteeing a mathematically lossless output distribution via rejection sampling ($\alpha(x_i) = \min(1, p(x_i)/q(x_i))$).

Compared to earlier EAGLE-1/2, **EAGLE-3** introduces two core ideas:
- **Multi-layer feature fusion (`FC`):** Fuses low-, mid-, and high-level target hidden states $[l, m, h]$ into a richer vector $g$, instead of relying only on the top layer.
- **Training-Time Test (TTT):** Drops feature-regression loss and unrolls $K$ draft steps during training (feeding the draft model’s own outputs $a_I, a_{\text{do}}, \dots$ back into itself), so multi-step acceptance stays high and scales with training data.

![EAGLE-3 Inference Pipeline Diagram](https://arxiv.org/html/2503.01840v1/method.png)

*Figure 1: EAGLE-3 multi-layer feature fusion (`l, m, h → g`) and 3-step autoregressive drafting (`a_I, a_do`). Source: Li et al., [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840) · [Official GitHub](https://github.com/SafeAILab/EAGLE).*

### Pseudocode: EAGLE-3 Draft & Verify Loop

```python
# 1. Fuse low-, mid-, and high-level hidden states from the frozen target model
g_hist = fc(concat(h_low, h_mid, h_high))

# 2. Draft K candidate tokens cheaply with the 1-layer EAGLE-3 head
draft_tokens, draft_probs = [], []
feat = g_hist
for step in range(K):
    a_next = draft_decoder(concat(embed(last_token), feat))
    q = softmax(pruned_lm_head(a_next))       # e.g., 32k vocab mapped via d2t
    tok = sample(q)
    draft_tokens.append(tok); draft_probs.append(q)
    feat = concat(feat, a_next)               # feed draft's own output forward

# 3. Verify all K tokens in ONE parallel forward pass of the target LLM
p_list, new_taps = target_llm(prefix + draft_tokens)

# 4. Lossless rejection sampling (accept prefix + 1 correction or bonus token)
for tok, p, q in zip(draft_tokens, p_list, draft_probs):
    if rand() < min(1.0, p[tok] / q[tok]):
        accept(tok)
    else:
        emit(sample(normalize(max(0, p - q))))
        break
else:
    emit(sample(p_list[-1]))                  # all K accepted -> free bonus token
```

*Source: Speculative sampling proof in Leviathan et al. ([ICML 2023, arXiv:2211.17192](https://arxiv.org/abs/2211.17192)); EAGLE-3 multi-layer fusion & TTT in Li et al. ([NeurIPS 2025, arXiv:2503.01840](https://arxiv.org/abs/2503.01840)).*

---

## 3. How RTN (Round-to-Nearest) Quantization Works

**Round-to-Nearest (RTN)** is the simplest data-free post-training quantization (PTQ) method: it maps floating-point weights directly to uniform $b$-bit integers using a scale factor $s$ (and an optional zero-point $z$ for asymmetric ranges):

$$
s_g = \frac{\max(|w_g|)}{2^{b-1} - 1}, \qquad q_g = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_g}{s_g}\right),\, -(2^{b-1}-1),\, 2^{b-1}-1\right), \qquad \hat{w}_g = s_g \cdot q_g
$$

**Why granularity matters:** A single outlier filter or weight stretches the scale $s$ for the entire tensor if quantized **layer-wise**. Splitting weights into **per-channel** or **small groups** (e.g., `group_size = 128` or `32`) keeps each scale tight around local weights.

![Layerwise vs. Channelwise Quantization Granularity](https://arxiv.org/html/2103.13630v3/quantization_granularity.png)

*Figure 2: Layer-wise quantization forces one wide clipping range (red) across all filters, while channel-wise / group-wise quantization fits tight per-channel ranges (green). Source: Gholami et al., [A Survey of Quantization Methods for Efficient Neural Network Inference (arXiv:2103.13630)](https://arxiv.org/abs/2103.13630).*

### Pseudocode: Group-Wise Symmetric RTN

```python
def rtn_quantize(W, bits=4, group_size=128):
    qmax = 2**(bits - 1) - 1                   # e.g., 7 for INT4, 127 for INT8
    groups = reshape_into_groups(W, group_size)

    scale = max(abs(groups)) / qmax            # one FP16 scale per group
    Q = clip(round(groups / scale), -qmax, qmax).to(int)

    # Storage: packed b-bit integers Q + FP16 scales
    # Inference / dequantization: W_hat = Q * scale
    return Q, scale
```

*Note:* Group-wise RTN works well at **INT8 / INT4**, where outliers are isolated, but at **≤ 2 bits** on tiny draft models, uniform rounding error overwhelms the representation, which is why **QAT** becomes necessary. Source: Gholami et al. ([arXiv:2103.13630](https://arxiv.org/abs/2103.13630)).

---

## 4. Quantization-Aware Training (QAT) with Straight-Through Estimator

Post-training quantization (PTQ) on compact EAGLE-3 draft heads can lose up to **80%** of baseline acceptance rate at ultra-low bit-widths. **QAT** simulates quantization during training (fake quantization) and uses the **Straight-Through Estimator (STE)** to pass gradients straight through the non-differentiable rounding step:

$$
\hat{w} = s \cdot \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right), q_{\min}, q_{\max}\right), \qquad \frac{\partial \mathcal{L}}{\partial w} \approx \frac{\partial \mathcal{L}}{\partial \hat{w}}
$$

![Quantization-Aware Training and Straight-Through Estimator Loop](https://arxiv.org/html/2103.13630v3/qat.png)

*Figure 3: QAT forward pass applies fake quantization (`r → Q`), while the backward pass uses STE (`dL/dr ≈ dL/dQ`) to update full-precision shadow weights. Source: Gholami et al., [A Survey of Quantization Methods for Efficient Neural Network Inference (arXiv:2103.13630)](https://arxiv.org/abs/2103.13630).*

### Pseudocode: Fake Quantization with STE

```python
def fake_quantize_ste(w, bits=4):
    qmax = 2**(bits - 1) - 1
    scale = max(abs(w)) / qmax
    w_q = clip(round(w / scale), -qmax, qmax) * scale
    return w + stop_gradient(w_q - w)          # forward uses w_q; backward passes 1:1 gradient to w
```

---

## 5. Key System-Level Findings

| Optimization Step | Target Effect | Observed Outcome |
| :--- | :--- | :--- |
| PTQ on EAGLE-3 Draft | Fast offline compression | Up to 80% acceptance rate drop at extreme low bits |
| QAT via vLLM Speculators | Train draft down to 1-bit | Recovers FP32 draft acceptance rate |
| Olive W8A8 / W4A8 + LM Head Pruning (128k → 32k) | Cut CPU drafting overhead | 1.10–1.33× speed-up on quantized targets; up to 6.6× vs. FP32 CPU |

---

## References

1. Y. Li, F. Wei, C. Zhang, H. Zhang, *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, NeurIPS 2025: [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) · [GitHub](https://github.com/SafeAILab/EAGLE).
2. Y. Leviathan, M. Kalman, Y. Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023: [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
3. A. Gholami, S. Kim, Z. Dong, Z. Yao, M. W. Mahoney, K. Keutzer, *A Survey of Quantization Methods for Efficient Neural Network Inference*, 2021: [arXiv:2103.13630](https://arxiv.org/abs/2103.13630).
