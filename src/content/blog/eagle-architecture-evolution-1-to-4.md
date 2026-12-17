---
title: 'Inside the EAGLE Draft Architecture: Evolution from EAGLE-1 to EAGLE-3.1 and EAGLE-4'
titleDe: 'EAGLE-Draft-Architektur im Detail: Entwicklung von EAGLE-1 bis EAGLE-3.1 und EAGLE-4'
description: 'A visual, pseudocode-guided deep dive into how EAGLE draft models evolved from feature extrapolation (EAGLE-1/2) to multi-layer fusion & Training-Time Test (EAGLE-3), post-norm stability (EAGLE-3.1), and hardware-adaptive low-rank drafting (EAGLE-4), including the exact workflow difference between generating the first draft token vs. subsequent tokens.'
descriptionDe: 'Eine visuelle Analyse mit kompaktem Pseudocode zur Entwicklung der EAGLE-Draft-Architektur, von Feature-Extrapolation (EAGLE-1/2) über Multi-Layer-Fusion & Training-Time Test (EAGLE-3) und Post-Norm-Stabilität (EAGLE-3.1) bis zu hardware-adaptivem Drafting (EAGLE-4), inklusive genauem Ablaufvergleich zwischen erstem und folgenden Draft-Tokens.'
pubDate: 2026-12-04T21:55:00Z
category: 'AI & LLMs'
tags: ['Speculative Decoding', 'EAGLE-3', 'EAGLE-4', 'LLM Inference', 'Architecture', 'vLLM']
featured: true
---

During my Master’s thesis on quantization and speculative decoding at NXP Semiconductors, I spent months working inside **EAGLE-3** draft heads. One question that comes up constantly (both in engineering interviews and when porting EAGLE to runtimes like vLLM, SGLang, or ONNX Runtime) is:

> **What actually changed inside the EAGLE draft model from EAGLE-1 to EAGLE-4, and how does generating the *first* draft token differ from generating the *rest* of the draft tokens?**

This post walks through the full architectural evolution (**EAGLE-1 → EAGLE-2 → EAGLE-3 → EAGLE-3.1 → EAGLE-4**) using official paper schematics and concise pseudocode, focusing on the exact dataflow mechanisms rather than boilerplate code.

---

## 1. The Big Picture: EAGLE-1 through EAGLE-4 at a Glance

Every generation of EAGLE attaches a tiny **1-layer Transformer drafter** directly to the frozen target LLM’s internal hidden states, then verifies a tree of candidate tokens in **one parallel forward pass** of the target model (preserving exact target output distribution via rejection sampling). What changed across versions is *what* the drafter predicts, *what* features it reads, *how* it projects to vocabulary, and *how* it sizes the draft tree:

| Generation | Venue / Date | Target Features Read | Draft Input Mixing | Prediction Objective | Draft LM Head | Tree / Budget Strategy | Core Breakthrough |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EAGLE-1** | ICML 2024 | Top hidden state $f_t$ (2nd-to-last layer, $d$) | External `FC(2d → d)` on `[e_{t+1}, f_t]` every step | **Feature regression** (Smooth L1) + token loss | Shared frozen target `lm_head` | **Static** heuristic draft tree | Feature-level autoregression + shifted token embeddings resolve sampling uncertainty |
| **EAGLE-2** | EMNLP 2024 | Same as EAGLE-1 | Same as EAGLE-1 | Same as EAGLE-1 *(identical weights)* | Shared frozen target `lm_head` | **Dynamic context-aware tree** (Expansion + Reranking) | Uses draft confidence scores as acceptance-rate proxies (~1.4× over EAGLE-1) |
| **EAGLE-3** | NeurIPS 2025 | **3-layer fusion** `[h_low, h_mid, h_high]` ($3d \to d$ on Step 0) | **Internal `2d` attention:** `RMSNorm(e) ⊕ RMSNorm(h)` | **Direct token prediction** via **Training-Time Test (TTT)** | Independent **pruned** `lm_head` (~32k vocab + `d2t` map) | Dynamic draft tree (EAGLE-2 style) | Drops feature-regression bottleneck → acceptance scales with training data |
| **EAGLE-3.1** | vLLM / TorchSpec (May 2026) | Same 3 layers, **per-layer `RMSNorm` before `FC`** | Same `2d` attention; feeds **post-norm** `h_out` to next step | Same TTT objective | Same EAGLE-3 head *(checkpoint compatible)* | Same dynamic tree / vLLM config | Eliminates **attention drift** in deep speculation & long contexts (up to 2× acceptance length) |
| **EAGLE-4** | Eagle AI (Oct 2026) | 3 target aux hidden states + **sliding-window** draft attention | 1-layer Transformer drafter (compact edge-to-GPU) | Direct token prediction | **Low-rank shortlist + exact full-rank rerank** (full vocab) | **EAGLE-Harness:** hardware- & batch-size-aware dynamic tree/chain | One drafter adapts from batch `C=1` (`3.59×`) to `C=512` (`1.34×`); cuts draft pass latency by >40% without vocab pruning |

---

## 2. EAGLE-1 & EAGLE-2: Feature-Level Autoregression + Dynamic Trees

### EAGLE-1: Why Predict Features Instead of Tokens?
Standard speculative sampling runs a standalone small draft LLM purely on token IDs. **EAGLE-1** observed that hidden features from the target LLM’s second-to-last layer ($f_t$) are far more regular than raw discrete tokens, *provided* you resolve sampling uncertainty by pairing each feature $f_t$ with the **next sampled token’s embedding** $e_{t+1}$ (shifted by one step).

![Token-Level Speculative Sampling vs EAGLE Feature-Level Autoregression](https://arxiv.org/html/2406.16858v2/d.png)

*Figure 1: Standard token-level drafting vs. EAGLE-1/2 feature-level autoregression, pairing shifted tokens $t_{k+1}$ with target features $f_k$ to predict the next feature $\hat{f}_{k+1}$ and token $t_{k+2}$. Source: Li et al., [EAGLE-2 (EMNLP 2024, arXiv:2406.16858)](https://arxiv.org/abs/2406.16858).*

Inside an **EAGLE-1** draft step:
1. Concatenate `[embed(t_{k+1}), f_k]` (width $2d$) and project back to $d$ via `fc = Linear(2d → d)` on **every** draft step.
2. Run a single standard `d`-wide Transformer decoder layer to predict the *next* target feature $\hat{f}_{k+1}$.
3. Pass $\hat{f}_{k+1}$ through the target model’s **frozen** `lm_head` to sample $t_{k+2}$.
4. **Training bottleneck:** Because EAGLE-1 trains with a combined **Smooth L1 feature-regression loss** $\|\hat{f} - f_{\text{target}}\|$ plus token classification loss, the drafter is forced to imitate target hidden features instead of optimizing purely for next-token probability, causing accuracy to plateau even as training data scales up.

### EAGLE-2: Same Weights, Smarter Tree
**EAGLE-2** does **not** change the draft model weights or architecture at all; it changes **how candidate tokens are organized into a draft tree** before target verification:

![Tree Verification in EAGLE vs Chain Verification](https://arxiv.org/html/2406.16858v2/v.png)

*Figure 2: Chain verification vs. tree verification: a single target forward pass verifies multiple candidate continuations in parallel using a tree attention mask. Source: Li et al., [EAGLE-2 (EMNLP 2024, arXiv:2406.16858)](https://arxiv.org/abs/2406.16858).*

- **EAGLE-1** used a fixed, context-blind tree shape, wasting verification slots on low-confidence branches and under-exploring easy continuations.
- **EAGLE-2** showed that the draft model’s own confidence score closely tracks real acceptance probability, introducing a two-phase **Dynamic Draft Tree**:
  1. **Expansion:** At each depth, expand only the top-$K$ frontier nodes ranked by cumulative log-probability (`parent_score + log_prob`).
  2. **Reranking:** Once expansion finishes, pick the globally top-$N$ highest-scoring nodes across the entire tree (preserving parent-before-child order) as the exact verify set sent to the target LLM.

*Sources: Li et al., [EAGLE (ICML 2024, arXiv:2401.15077)](https://arxiv.org/abs/2401.15077); Li et al., [EAGLE-2 (EMNLP 2024, arXiv:2406.16858)](https://arxiv.org/abs/2406.16858).*

---

## 3. EAGLE-3: Multi-Layer Fusion, Direct Token Prediction & Training-Time Test

**EAGLE-3** fundamentally redesigned the draft architecture to break EAGLE-1/2’s data-scaling ceiling:

1. **Multi-Layer Target Feature Fusion (`3d → d`):** Top-layer target hidden states are already heavily compressed for the immediate next token and discard rich syntax/context needed 3–5 tokens ahead. EAGLE-3 taps **low, mid, and high** layers ($[h_{\text{low}}, h_{\text{mid}}, h_{\text{high}}] \in \mathbb{R}^{3d}$) and compresses them via `fc(3d → d)` into a fused representation $g$.
2. **Abandoning Feature Regression via Training-Time Test (TTT):** EAGLE-3 drops Smooth L1 feature loss completely and trains purely with token cross-entropy/KL loss against target distributions. Because the draft layer’s output $a_t$ is no longer constrained to match a target hidden state, EAGLE-3 simulates multi-step inference *during training* by unrolling $K$ steps and feeding its own unconstrained output $a_t$ back into itself, eliminating train/test distribution mismatch.
3. **Internal `2d` Attention Mixing:** Instead of squashing `[embed, hidden]` through `fc(2d → d)` before attention, EAGLE-3 applies separate `RMSNorm`s to `input_emb` and `hidden_states`, concatenates them to **$2d$**, and feeds that $2d$ vector directly into `self_attn` (`q_proj`, `k_proj`, `v_proj` take $2d \to d$), while keeping the residual connection cleanly on `hidden_states` ($d$).
4. **Independent Pruned Draft LM Head (`d2t`):** Because modern LLMs have huge vocabularies (128k–256k), sharing the target `lm_head` makes the draft’s final linear projection dominate runtime. EAGLE-3 trains its own compact draft `lm_head` over the top ~32k frequent tokens and maps draft IDs back to target IDs via a static offset table `d2t`.

![EAGLE-3 Multi-Layer Feature Fusion and 3-Step Autoregressive Drafting](https://arxiv.org/html/2503.01840v3/method.png)

*Figure 3: EAGLE-3 pipeline showing **Step ①** (consuming fused target features $g_{\text{how}}, g_{\text{can}}$) vs. **Steps ② & ③** (feeding back the drafter’s own unconstrained outputs $a_{\text{I}}, a_{\text{do}}$ alongside newly drafted token embeddings). Source: Li et al., [EAGLE-3 (NeurIPS 2025, arXiv:2503.01840)](https://arxiv.org/abs/2503.01840) · [Official SafeAILab/EAGLE Repo](https://github.com/SafeAILab/EAGLE).*

---

## 4. Deep Dive: First Draft Token (`Step 0`) vs. Remaining Draft Tokens (`Steps 1..D`)

This is the single most important implementation detail in EAGLE-3 (and where most custom inference ports run into subtle bugs). Even though both phases call the **same** 1-layer Transformer (`midlayer`), **Step 0** and **Steps `1..D`** differ in five critical ways:

| Dimension | Step 0: First Draft Token *(Draft Extend / Prefill)* | Steps `1..D`: Remaining Draft Tokens *(Tree Expansion)* |
| :--- | :--- | :--- |
| **Hidden-State Input** | **Target LLM’s 3-layer stack** $[h_{\text{low}}, h_{\text{mid}}, h_{\text{high}}] \in \mathbb{R}^{L_{\text{new}} \times 3d}$ from all newly accepted/prefilled tokens | **Drafter’s own previous output** $a_{d-1} \in \mathbb{R}^{K \times d}$ from the top-$K$ frontier parents |
| **Does `self.fc` (`3d → d`) run?** | **Yes** (`hidden.shape[-1] == 3d != d`) → projects $3d \to d$ to form $g$ | **No (skipped)** (`hidden.shape[-1] == d`) → feeds $a_{d-1}$ directly into `midlayer` |
| **Token IDs (`input_ids`)** | **1-step shifted accepted tokens** (`input_ids[:, kv_len:]`), ending with the target’s newly sampled token $t_{\text{last}}$ | The **top-$K$ drafted token IDs** selected at depth $d-1$ (mapped to target vocab via `d2t` before `embed_tokens`) |
| **Attention Mask & Positions** | Standard **causal mask** over $L_{\text{new}}$ sequential positions (`kv_len .. len_posi - 1`) | **Tree attention mask** over `K` parallel frontier nodes sharing the same `position_id = len_posi`; each node attends only to committed KV + its own ancestors |
| **Draft KV Cache (`stable_kv`)** | **Commits & saves** `stable_kv` for all verified tokens (permanent for future rounds) | Appends temporary speculative KV entries for tree expansion only (**discarded** at the end of the round) |

### Pseudocode: Inside One EAGLE-3 Drafting Round (`topK_generate`)

```python
# ── Shared 1-Layer Draft Block (called in BOTH Step 0 and Steps 1..D) ──────
def draft_step(hidden, token_ids, past_kv, attn_mask, pos_ids):
    e_in = embed_tokens(token_ids)                   # [B, L, d] (frozen target embeddings)
    if hidden.shape[-1] != e_in.shape[-1]:           # ONLY true on Step 0 (3d -> d)
        hidden = fc(hidden)                          # fuse [h_low, h_mid, h_high] -> g

    residual = hidden
    qkv_in = concat(input_layernorm(e_in),           # [B, L, 2d] separate RMSNorms
                    hidden_norm(hidden), dim=-1)
    h = residual + self_attn_2d_to_d(qkv_in, past_kv, attn_mask, pos_ids)
    h_out = h + mlp(post_attention_layernorm(h))
    return h_out, updated_kv


# ── Phase A: STEP 0 (First Draft Token) (Target Features -> Root Children) ─
# hidden_3d: [1, L_new, 3d] tapped from target's low/mid/high layers
# shifted_ids: newly accepted tokens shifted by +1 (ending with target's sampled token)
out_0, stable_kv = draft_step(hidden_3d, shifted_ids, past_kv=stable_kv,
                              attn_mask=CAUSAL, pos_ids=range(kv_len, len_posi))
last_h = out_0[:, -1]                                # state for predicting 1st draft token
logits_0 = draft_lm_head(final_norm(last_h))         # pruned vocab (e.g., 32k)
top_idx, scores = topk(log_softmax(logits_0), K)     # top-K first draft candidates
next_tokens = top_idx + d2t[top_idx]                 # map draft vocab -> target vocab
frontier_h = last_h.repeat(K)                        # all K children share root state
kv_cache = stable_kv                                 # branch off committed KV


# ── Phase B: STEPS 1..D (Subsequent Draft Tokens) (Self-Feedback + Tree) ──
for depth in range(D):
    # fc() is SKIPPED here because frontier_h already has dim d
    out_d, kv_cache = draft_step(frontier_h, next_tokens, past_kv=kv_cache,
                                 attn_mask=tree_mask, pos_ids=fill(len_posi))
    len_posi += 1

    logits_d = draft_lm_head(final_norm(out_d))
    cand_idx, cand_logp = topk(log_softmax(logits_d), K)      # K×K children
    cum_scores = cand_logp + scores[:, None]                  # cumulative path score
    best_flat_idx, scores = topk(cum_scores.flatten(), K)     # prune frontier to top-K

    parent_idx = best_flat_idx // K
    frontier_h = out_d[:, parent_idx]                         # feed drafter's OWN output!
    next_tokens = map_d2t(cand_idx.flatten()[best_flat_idx])  # next depth's token IDs
    tree_mask = update_ancestor_mask(tree_mask, parent_idx)

# Finally, globally rerank all collected nodes by cum_scores -> pick top-N tree for target verify
```

Notice a subtle detail at the end of `draft_step`: in **EAGLE-3**, `frontier_h` receives the **unnormalized** `out_d` (before `final_norm`), while `final_norm(out_d)` is only passed to `draft_lm_head`. That exact wire is what **EAGLE-3.1** fixed next!

*Source: Verified directly against [`SafeAILab/EAGLE/eagle/model/cnets.py`](https://github.com/SafeAILab/EAGLE/blob/main/eagle/model/cnets.py) (`LlamaDecoderLayeremb`, `Model.forward`, and `Model.topK_genrate`).*

---

## 5. Beyond EAGLE-3: EAGLE-3.1 (May 2026) & EAGLE-4 (Oct 2026)

If you stopped tracking EAGLE right after the NeurIPS 2025 EAGLE-3 paper, two major 2026 releases reshaped how EAGLE is trained and served in production:

### 5.1 EAGLE-3.1: Fixing Attention Drift with Two Normalization Tweaks
In May 2026, the **EAGLE Team, vLLM Team, and TorchSpec Team** identified why EAGLE-3’s acceptance length often degraded on long contexts, unfamiliar chat templates, or deeper speculation steps: **attention drift**.

1. **Imbalanced multi-layer fusion on Step 0:** High-layer target hidden states naturally have much larger activation magnitudes than low-layer states, dominating the unnormalized `FC` input.
2. **Unbounded residual growth across Steps `1..D`:** Feeding the **pre-norm** `h_out` back into the next draft step lets hidden-state norms grow across speculation depth, pulling the draft layer’s attention off sink tokens and onto its own generated tokens.

![EAGLE 3 vs EAGLE 3.1 Architecture Comparison](https://vllm.ai/blog-assets/figures/2026-05-26-eagle-3-1/pre-norm-vs-post-norm.png)

*Figure 4: EAGLE-3 (left) vs. EAGLE-3.1 (right). EAGLE-3.1 adds per-layer `RMSNorm` before `FC` and taps `h_out` **after** the final `RMSNorm` (post-norm feedback) so each speculation step operates on a stabilized, bounded representation. Source: EAGLE, vLLM & TorchSpec Teams, [EAGLE 3.1 Blog (May 26, 2026)](https://vllm.ai/blog/2026-05-26-eagle-3-1).*

Just those two normalization placements deliver up to **2× longer acceptance length on long-context workloads** (e.g., `2.03×` per-user throughput on `Kimi-K2.6-NVFP4` at `C=1` and `1.66×` at `C=16` in vLLM v0.22.0) while remaining config-compatible with the existing EAGLE-3 code path.

### 5.2 EAGLE-4: Full-Vocab Low-Rank Head + Hardware-Adaptive `EAGLE-Harness`
Released in **October 2026** by Eagle AI ([`eagle-hq/EAGLE-4`](https://github.com/eagle-hq/EAGLE-4)), **EAGLE-4** addresses the two biggest pain points left in production speculative decoding:

1. **EAGLE Efficient LM Head (Solving the Vocab Bottleneck Without Truncation):**
   - In EAGLE-3, shrinking the draft `lm_head` meant **truncating the vocabulary** (e.g., keeping only the top 32k tokens via `d2t`), which hurts acceptance on rare code tokens, multilingual text, or domain-specific identifiers.
   - EAGLE-4 replaces hard pruning with a **two-stage exact scorer**: a cheap **low-rank projection** (`d → r → V`) first shortlists the top candidates across the *entire* vocabulary, and the full-rank LM head rows re-score **only that shortlist**, cutting single draft-step latency by **>40%–55.6%** (`574 µs → 255 µs` in profiled runs) with **zero vocabulary truncation**.
2. **Sliding-Window Draft Attention:** Caps the draft layer’s long-context KV attention cost while retaining 3-layer target feature inputs.
3. **`EAGLE-Harness` (One Drafter for Every Batch Size & Hardware):**
   - Earlier drafters were tuned for `batch_size = 1`. At high concurrency (`C = 64–512`), verification becomes compute-bound, so fixed large draft trees actually **slow down** serving (e.g., competing DSpark / DFlash 2 drop to `0.67×–0.78×` vanilla at `C = 512`).
   - `EAGLE-Harness` profiles real hardware draft and verify costs at startup, then dynamically chooses **at runtime** whether to deepen/widen the tree or stop drafting early based on token confidence, context length, and current batch size:

```python
# Conceptual EAGLE-4 runtime loop inside EAGLE-Harness
cost_table = profile_hardware_costs(draft_model, target_model)   # measured once at startup

while depth < max_depth:
    # 1. Single-layer sliding-window draft + two-stage Efficient LM Head (full vocab)
    h_d = eagle4_draft_layer(frontier_h, next_tokens, window_kv, tree_mask)
    shortlist = low_rank_head(h_d).topk(M)                       # cheap full-vocab shortlist
    exact_probs = exact_lm_head_rows(h_d, shortlist)             # exact score on shortlist only

    # 2. Cost-aware early stopping based on live batch size & calibrated cost table
    expected_extra_tokens = estimate_gain(exact_probs, frontier_scores)
    if expected_extra_tokens / cost_table.draft_step_ms(batch_size) < threshold:
        break                                                    # stop early under heavy load
    expand_frontier(shortlist, exact_probs)

verify_width = cost_table.optimal_verify_width(batch_size, ctx_len)
verify_with_target(top_nodes(tree, verify_width))
```

![EAGLE-4 Single-Request Speedup on Qwen3.8-27B](https://raw.githubusercontent.com/eagle-hq/EAGLE-4/main/docs/assets/paper_results.png)

*Figure 5: EAGLE-4 single-request speedup (`3.59×` over vanilla decoding on Qwen3.8-27B, 4× NVIDIA B300, temperature 0) vs. MTP, DSpark, and DFlash 2; under `EAGLE-Harness`, the exact same drafter also retains positive speedups up to 64–512 concurrent requests (`1.39×` at `C=64` in SGLang, `1.34×` at `C=512` in the paper). Source: Eagle AI Team, [eagle-hq/EAGLE-4](https://github.com/eagle-hq/EAGLE-4).*

*(Note on parallel-drafting offshoots: Alongside the main autoregressive EAGLE-1→4 line, community variants like **P-EAGLE** (`arXiv:2602.01469`, Feb 2026) and **FastEagle** (`arXiv:2509.20416`) eliminate the sequential loop in Steps `1..D` by predicting all $K$ depths in a single parallel forward pass using masked placeholders or cascaded layers, trading a slightly larger drafter for lower draft-loop latency.)*

---

## 6. Key Takeaways for Edge & Production Deployment

Putting this evolution next to my Master’s thesis work on **quantized EAGLE-3 on edge CPUs**:

1. **Step 0 vs. Steps `1..D` is where serving bugs hide:** Always remember that `fc(3d → d)` runs **only once per round** on target features, whereas Steps `1..D` run on the drafter’s own `d`-dim states with tree attention and throwaway speculative KV slots.
2. **LM head compute is the silent bottleneck for small/quantized targets:** EAGLE-3 solved it via static 32k vocabulary pruning (`d2t`), which I also used on CPU to turn a quantized-target slowdown into a `1.10–1.33×` speedup, while **EAGLE-4** generalizes that exact insight with a two-stage low-rank shortlist over the full vocabulary.
3. **Stability and budget adaptation matter as much as peak `C=1` speed:** **EAGLE-3.1**’s post-norm feedback fixes long-context drift for free, and **EAGLE-4**’s cost-table harness proves speculative decoding must adapt its tree budget to hardware and batch size rather than hard-coding one static depth.

---

## References & Official Sources

- **EAGLE-1:** Li et al., *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* (ICML 2024, [arXiv:2401.15077](https://arxiv.org/abs/2401.15077))
- **EAGLE-2:** Li et al., *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* (EMNLP 2024, [arXiv:2406.16858](https://arxiv.org/abs/2406.16858))
- **EAGLE-3:** Li et al., *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* (NeurIPS 2025, [arXiv:2503.01840](https://arxiv.org/abs/2503.01840)) · [SafeAILab/EAGLE GitHub](https://github.com/SafeAILab/EAGLE)
- **EAGLE-3.1:** EAGLE Team, vLLM Team & TorchSpec Team, *EAGLE 3.1: Advancing Speculative Decoding* ([vLLM Blog, May 26, 2026](https://vllm.ai/blog/2026-05-26-eagle-3-1))
- **EAGLE-4:** Eagle AI Team, *EAGLE-4: One Flexible Drafter for All Batch Sizes and Hardware* ([`eagle-hq/EAGLE-4`](https://github.com/eagle-hq/EAGLE-4) · [Architecture Docs](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/architecture.md))
- **Parallel Offshoots:** P-EAGLE ([arXiv:2602.01469](https://arxiv.org/abs/2602.01469), vLLM Speculators); FastEagle ([arXiv:2509.20416](https://arxiv.org/abs/2509.20416))
