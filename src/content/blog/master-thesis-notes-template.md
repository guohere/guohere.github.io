---
title: 'Master Thesis Notes: Quantization & Speculative Decoding (EAGLE-3) for Edge AI'
titleDe: 'Notizen zur Masterarbeit: Quantisierung & Speculative Decoding (EAGLE-3) für Edge AI'
description: 'Deep dive into my Master’s thesis at NXP Semiconductors: how EAGLE-3 speculative decoding, RTN quantization, and Quantization-Aware Training (QAT) work under the hood—with core PyTorch functions and end-to-end runnable demos.'
descriptionDe: 'Vertiefung zu meiner Masterarbeit bei NXP Semiconductors: wie EAGLE-3 Speculative Decoding, RTN-Quantisierung und Quantization-Aware Training (QAT) im Detail funktionieren – inklusive PyTorch-Kernfunktionen und ausführbarer Demos.'
pubDate: 2026-11-24
updatedDate: 2026-12-04
category: 'Master Thesis'
tags: ['Quantization', 'RTN', 'Speculative Decoding', 'EAGLE-3', 'QAT', 'ONNX Runtime']
featured: true
---

## 1. Why Study Quantization + Speculative Decoding Together?

Both **quantization** and **speculative decoding** speed up LLM inference, yet combining them naively on edge CPUs can actually slow down generation. When a target model is quantized (e.g., W4A8 or W8A8), its memory bottleneck shrinks—meaning any overhead from the draft model or drop in token acceptance rate hurts net throughput immediately.

In my thesis at **NXP Semiconductors**, I evaluated **Qwen3-1.7B** and **Llama-3.2-1B-Instruct** paired with **EAGLE-3** drafts across an independent target (FP32 → 2-bit) and draft (FP32 → 1-bit) precision matrix on **ONNX Runtime**.

---

## 2. How EAGLE-3 Speculative Decoding Works

Standard autoregressive decoding runs the full target LLM once per generated token—spending most of its time moving model weights from memory (memory-bandwidth bound). **Speculative decoding** breaks that bottleneck: a tiny **draft model** proposes $K$ candidate tokens cheaply, and the **target LLM** verifies all $K$ tokens in **one parallel forward pass**, accepting valid prefixes while guaranteeing a mathematically **lossless** output distribution.

**EAGLE-3** improves significantly over vanilla speculative decoding and earlier EAGLE-1/2 designs through four key mechanisms:

1. **Multi-Layer Feature Fusion (`fc`):** Instead of conditioning only on the target’s final hidden state, EAGLE-3 taps hidden states from three depths—**early** (local syntax), **middle** (semantics), and **late** (next-token intent)—concatenates them ($[h_{\text{low}}, h_{\text{mid}}, h_{\text{high}}] \in \mathbb{R}^{3d}$), and projects them into $\mathbb{R}^{d}$ via a learned fusion layer `fc`.
2. **Single-Layer Draft Decoder + Pruned Draft Vocabulary (`d2t`):** The fused feature $g_t$ is combined with the next-token embedding $e(x_{t+1})$ and passed through a single lightweight Transformer decoder layer. To cut CPU/edge projection cost, its LM head outputs a **pruned vocabulary** (e.g., 32k instead of 128k tokens) mapped back to target IDs through a lookup table `d2t`.
3. **Direct Token Prediction & Training-Time Test (TTT):** EAGLE-1/2 predicted future target hidden states, which hit a scaling ceiling. EAGLE-3 drops feature regression and instead **unrolls $K$ draft steps during training**, feeding the draft model’s *own* predicted hidden states back into itself with decaying KL weights ($0.8^k$) so acceptance stays high across multi-step drafts.
4. **Lossless Rejection Sampling:** For each drafted token $x_i$ with target probability $p(x_i)$ and draft probability $q(x_i)$, accept with probability:

$$
\alpha(x_i) = \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

On the first rejection, resample a correction token from the residual distribution $\operatorname{norm}(\max(0, p - q))$; if all $K$ tokens are accepted, emit one free bonus token from the target’s final position.

```text
Target LLM (frozen / quantized)                     EAGLE-3 Draft Head (1 layer)
  ├─ Layer L_low  ──┐
  ├─ Layer L_mid  ──┼─▶ concat [3d] ─▶ fc [d] ─▶ g_t
  └─ Layer L_high ──┘                              │
                                                   ▼
                  e(x_{t+1}) ──▶ concat [2d] ─▶ 1-Layer Decoder ─▶ Pruned LM Head (d2t)
                                                   │                     │
                                    (feed h' back for K steps)           ▼
                                                                K Draft Tokens
                                                                         │
  Target verifies all K tokens in 1 parallel pass ◀──────────────────────┘
  └─▶ Accept prefix + 1 correction/bonus token (mathematically lossless)
```

### Core Function: EAGLE-3 Draft & Verify Step

Below is the core `eagle3_speculative_step` function showing multi-step autoregressive drafting, single-pass parallel target verification, and lossless rejection sampling:

```python
import torch
import torch.nn.functional as F


@torch.no_grad()
def eagle3_speculative_step(
    prefix_ids: torch.Tensor,      # (1, N) accepted tokens so far
    g_hist: torch.Tensor,          # (1, N - 1, d) fused target features for prefix[:-1]
    target,                        # MiniTargetLLM returning (logits, fused_taps)
    draft,                         # Eagle3DraftHead with .fc, .forward_step(), .d2t
    k: int = 4,                    # number of speculative tokens to draft
    temperature: float = 0.0,      # 0.0 = exact greedy, >0 = lossless rejection sampling
):
    """Run one EAGLE-3 speculative cycle (K cheap draft steps + 1 parallel target verify)."""
    N = prefix_ids.size(1)
    emb_hist = target.embed(prefix_ids[:, 1:])  # (1, N - 1, d), aligned 1-to-1 with g_hist
    h_hist = g_hist

    draft_tokens: list[int] = []
    draft_full_probs: list[torch.Tensor] = []

    # 1. Draft K tokens autoregressively using the tiny 1-layer EAGLE-3 head
    for _ in range(k):
        draft_logits, h_out = draft.forward_step(emb_hist, h_hist)
        last_logits = draft_logits[0, -1]  # (V_draft,)

        if temperature <= 0.0:
            d_idx = int(last_logits.argmax().item())
            tok_id = int(draft.d2t[d_idx].item())
            draft_full_probs.append(torch.empty(0))
        else:
            q_sub = F.softmax(last_logits / temperature, dim=-1)
            d_idx = int(torch.multinomial(q_sub, num_samples=1).item())
            tok_id = int(draft.d2t[d_idx].item())
            # Scatter pruned draft probabilities back into full target vocab space
            q_full = torch.zeros(target.vocab_size, device=prefix_ids.device)
            q_full.scatter_(0, draft.d2t, q_sub)
            draft_full_probs.append(q_full)

        draft_tokens.append(tok_id)
        next_emb = target.embed(torch.tensor([[tok_id]], device=prefix_ids.device))
        emb_hist = torch.cat([emb_hist, next_emb], dim=1)
        h_hist = torch.cat([h_hist, h_out[:, -1:]], dim=1)

    # 2. Verify all K draft tokens in ONE parallel target forward pass
    draft_tensor = torch.tensor([draft_tokens], dtype=torch.long, device=prefix_ids.device)
    cand_ids = torch.cat([prefix_ids, draft_tensor], dim=1)  # (1, N + k)
    target_logits, target_taps = target(cand_ids)

    # 3. Accept matching prefix and emit 1 correction (or bonus) token
    accepted = 0
    for i in range(k):
        t_logits = target_logits[0, N - 1 + i]
        cand_tok = draft_tokens[i]

        if temperature <= 0.0:
            target_tok = int(t_logits.argmax().item())
            if cand_tok == target_tok:
                accepted += 1
            else:
                next_tok = target_tok
                break
        else:
            p = F.softmax(t_logits / temperature, dim=-1)
            q = draft_full_probs[i]
            accept_prob = min(1.0, float((p[cand_tok] / q[cand_tok].clamp(min=1e-9)).item()))
            if torch.rand(1).item() < accept_prob:
                accepted += 1
            else:
                residual = (p - q).clamp(min=0.0)
                residual = residual / residual.sum().clamp(min=1e-9)
                next_tok = int(torch.multinomial(residual, num_samples=1).item())
                break
    else:
        # All K drafted tokens accepted -> sample one free bonus token from final position
        bonus_logits = target_logits[0, N - 1 + k]
        if temperature <= 0.0:
            next_tok = int(bonus_logits.argmax().item())
        else:
            next_tok = int(torch.multinomial(F.softmax(bonus_logits / temperature, dim=-1), 1).item())

    emitted = draft_tokens[:accepted] + [next_tok]
    new_prefix = torch.cat(
        [prefix_ids, torch.tensor([emitted], dtype=torch.long, device=prefix_ids.device)],
        dim=1,
    )
    # Reuse fused features directly from the verification pass (zero extra target calls)
    new_g_hist = draft.fuse_target_features(target_taps[:, : N + accepted])
    return new_prefix, new_g_hist, accepted
```

### End-to-End Working Demo: EAGLE-3 (TTT Training + Lossless Verification)

Copy and run this self-contained PyTorch script (`python eagle3_demo.py`) on CPU or GPU—no external checkpoints required. It trains an EAGLE-3 draft head with **3-step Training-Time Test (TTT) unrolling** and verifies **100% exact token equivalence** against vanilla decoding:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniTargetLLM(nn.Module):
    def __init__(self, vocab_size=64, d_model=64, n_heads=4, n_layers=6, tap_ids=(1, 3, 5)):
        super().__init__()
        self.vocab_size = vocab_size
        self.tap_ids = tap_ids
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
                batch_first=True, norm_first=True, dropout=0.0,
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        T = input_ids.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1)
        x = self.embed(input_ids)
        taps = []
        for idx, layer in enumerate(self.layers):
            x = layer(x, src_mask=mask)
            if idx in self.tap_ids:
                taps.append(x)
        logits = self.lm_head(self.norm(x))
        return logits, torch.cat(taps, dim=-1)  # (B, T, V), (B, T, 3*d)


class Eagle3DraftHead(nn.Module):
    def __init__(self, d_model=64, n_heads=4, d2t: torch.Tensor | None = None):
        super().__init__()
        assert d2t is not None
        self.register_buffer("d2t", d2t.long())
        self.fc = nn.Linear(3 * d_model, d_model, bias=False)
        self.input_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.decoder = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            batch_first=True, norm_first=True, dropout=0.0,
        )
        self.norm = nn.LayerNorm(d_model)
        self.draft_lm_head = nn.Linear(d_model, len(d2t), bias=False)

    def fuse_target_features(self, fused_taps: torch.Tensor) -> torch.Tensor:
        return self.fc(fused_taps)

    def forward_step(self, token_embs: torch.Tensor, hidden_feats: torch.Tensor):
        T = token_embs.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=token_embs.device), diagonal=1)
        x = self.input_proj(torch.cat([token_embs, hidden_feats], dim=-1))
        h_out = self.norm(self.decoder(x, src_mask=mask))
        return self.draft_lm_head(h_out), h_out


def eagle3_ttt_loss(target: MiniTargetLLM, draft: Eagle3DraftHead, seqs: torch.Tensor, ttt_steps: int = 3):
    """Training-Time Test (TTT): unroll draft head for `ttt_steps` using its own hidden states."""
    with torch.no_grad():
        target_logits, fused_taps = target(seqs)

    h_cur = draft.fuse_target_features(fused_taps)[:, :-1]  # (B, T - 1, d)
    total_loss = torch.tensor(0.0, device=seqs.device)

    for k in range(ttt_steps):
        emb = target.embed(seqs[:, 1 + k :])                # (B, T - 1 - k, d)
        h_in = h_cur if k == 0 else h_cur[:, :-1]           # feed previous draft hidden state
        draft_logits, h_out = draft.forward_step(emb, h_in)

        # Match target distribution restricted to the pruned draft vocabulary (d2t)
        t_sub = target_logits[:, 1 + k :, :].index_select(-1, draft.d2t)
        p_target = F.softmax(t_sub, dim=-1)
        log_q_draft = F.log_softmax(draft_logits, dim=-1)
        step_kl = F.kl_div(log_q_draft, p_target, reduction="none").sum(dim=-1).mean()

        total_loss = total_loss + (0.8 ** k) * step_kl
        h_cur = h_out

    return total_loss


@torch.no_grad()
def vanilla_greedy_generate(target: MiniTargetLLM, prompt: torch.Tensor, max_new_tokens: int):
    ids = prompt.clone()
    for _ in range(max_new_tokens):
        logits, _ = target(ids)
        next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_tok], dim=1)
    return ids


def main():
    # Combine this block with eagle3_speculative_step() above into eagle3_demo.py
    torch.manual_seed(42)
    target = MiniTargetLLM(vocab_size=64, d_model=64, n_heads=4, n_layers=6).eval()

    # Synthetic on-policy sequences generated by the frozen target model
    prompts = torch.randint(0, 32, (16, 4))
    on_policy_seqs = vanilla_greedy_generate(target, prompts, max_new_tokens=16)

    # Frequency-based LM-head pruning: keep the top-32 active tokens (like 128k -> 32k)
    counts = torch.bincount(on_policy_seqs.reshape(-1), minlength=target.vocab_size)
    d2t = torch.topk(counts, k=32).indices.sort().values
    draft = Eagle3DraftHead(d_model=64, n_heads=4, d2t=d2t)

    # Train EAGLE-3 draft head with 3-step Training-Time Test (TTT)
    opt = torch.optim.AdamW(draft.parameters(), lr=3e-3)
    for epoch in range(1, 61):
        opt.zero_grad()
        loss = eagle3_ttt_loss(target, draft, on_policy_seqs, ttt_steps=3)
        loss.backward()
        opt.step()
        if epoch in (1, 20, 60):
            print(f"[TTT Train] epoch={epoch:02d}  kl_loss={loss.item():.4f}")

    # Compare vanilla greedy decoding vs. EAGLE-3 speculative decoding
    draft.eval()
    test_prompt = on_policy_seqs[:1, :4]
    max_new = 16
    ref_ids = vanilla_greedy_generate(target, test_prompt, max_new_tokens=max_new)

    # EAGLE-3 prefill + speculative loop (uses eagle3_speculative_step defined above)
    with torch.no_grad():
        logits, taps = target(test_prompt)
        first_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
        spec_ids = torch.cat([test_prompt, first_tok], dim=1)
        g_hist = draft.fuse_target_features(taps)

    accepted_counts = []
    target_calls = 1
    while spec_ids.size(1) - test_prompt.size(1) < max_new:
        spec_ids, g_hist, acc = eagle3_speculative_step(
            spec_ids, g_hist, target, draft, k=4, temperature=0.0
        )
        accepted_counts.append(acc)
        target_calls += 1

    spec_ids = spec_ids[:, : test_prompt.size(1) + max_new]
    exact_match = torch.equal(ref_ids, spec_ids)
    mean_accept_len = 1.0 + (sum(accepted_counts) / max(len(accepted_counts), 1))
    print(f"Exact token match vs. vanilla target : {exact_match}")
    print(f"Target forward passes                : {target_calls} (vanilla: {max_new})")
    print(f"Mean accepted tokens per pass (tau)  : {mean_accept_len:.2f}")


if __name__ == "__main__":
    main()
```

---

## 3. How RTN (Round-to-Nearest) Quantization Works

**Round-to-Nearest (RTN)** is the fastest, data-free post-training quantization (PTQ) baseline used in edge deployment pipelines (such as Microsoft Olive and ONNX Runtime). It maps floating-point weights directly onto a uniform integer grid without requiring calibration data or backpropagation.

### Symmetric vs. Asymmetric & Granularity

For a weight group $w_g$ quantized to $b$ bits:

- **Symmetric RTN** (zero-point fixed at $0$, fastest for integer GEMM kernels):

$$
s_g = \frac{\max(|w_g|)}{2^{b-1} - 1}, \qquad q_g = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_g}{s_g}\right),\, -(2^{b-1}-1),\, 2^{b-1}-1\right), \qquad \hat{w}_g = s_g \cdot q_g
$$

- **Asymmetric RTN** (uses both scale $s_g$ and zero-point $z_g$, better for skewed distributions):

$$
s_g = \frac{\max(w_g) - \min(w_g)}{2^b - 1}, \qquad z_g = \operatorname{round}\!\left(-\frac{\min(w_g)}{s_g}\right), \qquad \hat{w}_g = s_g \cdot (q_g - z_g)
$$

**Why granularity matters so much:** In real LLMs, a handful of large **outlier weights** dominate the dynamic range.
- **Per-tensor RTN** shares one scale $s$ across the entire matrix—so one outlier crushes the resolution of every normal weight.
- **Per-channel / Group-wise RTN** (`group_size = 128` or `32`) isolates outliers inside tiny blocks, drastically lowering quantization error at the cost of storing one FP16 scale per group.

### Core Function: Group-Wise RTN Quantizer

```python
import torch


def rtn_quantize_groupwise(
    w: torch.Tensor,
    num_bits: int = 4,
    group_size: int = 128,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize a 2D weight matrix (out_features, in_features) with group-wise RTN.

    Returns (q_int, scales, zero_points, w_dequantized).
    Set group_size=-1 for per-tensor or group_size=0 for per-channel quantization.
    """
    assert w.ndim == 2 and num_bits >= 2, "Expected 2D weight tensor and num_bits >= 2."
    out_f, in_f = w.shape

    if group_size == -1:
        # Per-tensor: flatten entire matrix into one group
        w_grouped = w.reshape(1, 1, -1)
        pad = 0
    else:
        g = in_f if group_size == 0 else group_size
        pad = (g - (in_f % g)) % g
        w_padded = torch.nn.functional.pad(w, (0, pad)) if pad > 0 else w
        w_grouped = w_padded.reshape(out_f, -1, g)

    if symmetric:
        qmax = (1 << (num_bits - 1)) - 1
        qmin = -qmax
        scales = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
        zeros = None
        q = torch.clamp(torch.round(w_grouped / scales), qmin, qmax)
        w_hat = q * scales
    else:
        qmin, qmax = 0, (1 << num_bits) - 1
        w_min = w_grouped.amin(dim=-1, keepdim=True)
        w_max = w_grouped.amax(dim=-1, keepdim=True)
        scales = (w_max - w_min).clamp(min=1e-8) / qmax
        zeros = torch.clamp(torch.round(-w_min / scales), qmin, qmax)
        q = torch.clamp(torch.round(w_grouped / scales) + zeros, qmin, qmax)
        w_hat = (q - zeros) * scales

    if group_size == -1:
        w_deq = w_hat.reshape(out_f, in_f)
    else:
        w_deq = w_hat.reshape(out_f, -1)[:, :in_f]

    return q.to(torch.int8), scales.to(torch.float16), zeros, w_deq
```

### End-to-End Working Demo: RTN Precision & Outlier Sweep

Run `python rtn_demo.py` to quantize a `1024 × 1024` linear projection with realistic LLM outlier channels across **INT8**, **INT4 (per-tensor vs. group-128 vs. group-32)**, and **INT2**, measuring memory footprint, weight RMSE, and forward-pass output fidelity:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class RTNLinear(nn.Module):
    """Drop-in quantized Linear wrapper storing int8 codes + FP16 group scales."""

    def __init__(self, linear: nn.Linear, num_bits: int = 4, group_size: int = 128, symmetric: bool = True):
        super().__init__()
        self.num_bits = num_bits
        self.group_size = group_size
        self.symmetric = symmetric
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        q, scales, zeros, _ = rtn_quantize_groupwise(
            linear.weight.detach().float(), num_bits=num_bits, group_size=group_size, symmetric=symmetric
        )
        self.register_buffer("qweight", q)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros if zeros is not None else torch.empty(0))
        self.bias = nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None

    def dequantize_weight(self) -> torch.Tensor:
        w_hat = self.qweight.float()
        if self.zeros.numel() > 0:
            w_hat = (w_hat - self.zeros.float()) * self.scales.float()
        else:
            w_hat = w_hat * self.scales.float()
        return w_hat.reshape(self.out_features, -1)[:, : self.in_features]

    def packed_memory_mb(self) -> float:
        # Theoretical packed bit-width for weights + FP16 metadata (scales & optional zeros)
        weight_bytes = (self.qweight.numel() * self.num_bits) / 8.0
        meta_bytes = self.scales.numel() * 2 + (self.zeros.numel() * 2 if self.zeros.numel() > 0 else 0)
        return (weight_bytes + meta_bytes) / (1024 ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantize_weight().to(x.dtype), self.bias)


def main():
    # Combine this block with rtn_quantize_groupwise() above into rtn_demo.py
    torch.manual_seed(0)
    layer = nn.Linear(1024, 1024, bias=False)
    with torch.no_grad():
        # Inject realistic heavy-tailed outlier channels (common in transformer projections)
        layer.weight[:, :4] *= 18.0

    x = torch.randn(8, 1024)
    with torch.no_grad():
        y_ref = layer(x)

    fp32_mb = layer.weight.numel() * 4 / (1024 ** 2)
    configs = [
        ("INT8 per-channel", 8, 0, True),
        ("INT4 per-tensor", 4, -1, True),
        ("INT4 group=128", 4, 128, True),
        ("INT4 group=32", 4, 32, True),
        ("INT4 asym g=32", 4, 32, False),
        ("INT2 group=32", 2, 32, True),
    ]

    print(f"{'Config':<18} | {'Size (MB)':>9} | {'Ratio':>6} | {'W-RMSE':>8} | {'Out CosSim':>10} | {'Rel L2 Err':>10}")
    print("-" * 76)
    for name, bits, g, sym in configs:
        q_layer = RTNLinear(layer, num_bits=bits, group_size=g, symmetric=sym)
        with torch.no_grad():
            y_q = q_layer(x)
            w_rmse = torch.sqrt(F.mse_loss(q_layer.dequantize_weight(), layer.weight)).item()
            cos_sim = F.cosine_similarity(y_q, y_ref, dim=-1).mean().item()
            rel_l2 = (torch.norm(y_q - y_ref) / torch.norm(y_ref)).item()
            mb = q_layer.packed_memory_mb()
        print(f"{name:<18} | {mb:9.3f} | {fp32_mb / mb:5.2f}x | {w_rmse:8.5f} | {cos_sim:10.5f} | {rel_l2:9.2%}")


if __name__ == "__main__":
    main()
```

Notice what happens when you run this sweep: **per-tensor INT4** degrades sharply because those 4 outlier channels inflate the global scale, **group-wise INT4 (`g=32` / `g=128`)** immediately isolates the outliers and restores near-1.0 cosine similarity, and **INT2 RTN** collapses—which explains why compact EAGLE-3 draft heads require **Quantization-Aware Training (QAT)** below 4 bits!

---

## 4. Quantization-Aware Training (QAT) with Straight-Through Estimator

Post-training quantization (PTQ) on compact draft heads can lose up to **80%** of baseline acceptance rate at ultra-low bit-widths. By introducing fake quantization during training with the Straight-Through Estimator (STE), gradients flow cleanly through the non-differentiable rounding operator:

$$
\hat{w} = s \cdot \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right), q_{\min}, q_{\max}\right), \qquad \frac{\partial \mathcal{L}}{\partial w} \approx \frac{\partial \mathcal{L}}{\partial \hat{w}}
$$

Below is a minimal PyTorch illustration of symmetric fake quantization using the STE trick:

```python
import torch

def fake_quantize_ste(w: torch.Tensor, num_bits: int = 4) -> torch.Tensor:
    """Symmetric per-tensor fake quantization using the Straight-Through Estimator."""
    qmax = (1 << (num_bits - 1)) - 1
    scale = w.abs().amax().clamp(min=1e-8) / qmax
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (w_q - w).detach()
```

---

## 5. Key System-Level Findings

| Optimization Step | Target Effect | Observed Outcome |
| :--- | :--- | :--- |
| PTQ on EAGLE-3 Draft | Fast offline compression | Up to 80% acceptance rate drop at extreme low bits |
| QAT via vLLM Speculators | Train draft down to 1-bit | Recovers FP32 draft acceptance rate |
| Olive W8A8 / W4A8 + LM Head Pruning (128k → 32k) | Cut CPU drafting overhead | 1.10–1.33× speed-up on quantized targets; up to 6.6× vs. FP32 CPU |

## Next Posts in This Series

- Deep dive into extending **vLLM Speculators** with QAT modules.
- Profiling **ONNX Runtime** CPU bottlenecks and LM-head vocabulary pruning.
