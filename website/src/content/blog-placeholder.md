---
title: Proving Inference on NVIDIA Nemotron 3 Ultra 550B-A55B
subtitle: Extending Anthropic’s FlashProve across five architectural limits, rescaling 0.27% of squared-ReLU expert neurons reversibly, and verifying 18.4 MB proofs on 8×H200 GPUs.
date: 2026-12-28
authors: [Lucid Computing Research]
---

> **Manuscript integration status:** This page is rendered from the verified proof-bundle draft (`claims.json`, `START-HERE.md`, RFC 0018, and RFC 0019). The site loader automatically switches to the repository’s final flagship blog post Markdown file once merged into `docs/blog/`.

## Overview

NemoFlash extends Anthropic’s open-source [FlashProve](https://github.com/anthropics/FlashProve) (pinned at `v0.20.0`, commit `c0b9013`) to generate cryptographic proofs of inference for **NVIDIA Nemotron 3 Ultra 550B-A55B** (`549.31B` backbone parameters, `54.99B` active parameters per token, `108` transformer/hybrid blocks mapped to `60` FlashProve layers) on a single **8×H200 SXM** node [ours] [hf].

Between 24 and 27 December 2026, Lucid Computing produced two publicly checkable batch proofs on rescaled Nemotron 3 Ultra BF16 weights [measured]:

- **24 December (`one-reply`):** `"What is 2 + 2? Reply with just the digit."` $\to$ `"4"` (30 prompt tokens, 1 reply token, score $G = 0$). Batch proof size is **18,435,474 bytes** (`18.44 MB`), generated in **200.7 s** (whole command) on 8×H200 and verified in **25.6 s** on 64 CPU threads of a second machine with Lean and the proved verifier. A third machine derived the verifier key independently from the three source texts and accepted the proof while rejecting both a 1-bit reply edit and a 1-bit proof edit.
- **27 December (`eight-replies`):** Eight prompts of 989–991 tokens (`7,923` input tokens total) with 8 exact next-token replies in a single **18,433,394-byte** (`18.43 MB`) batch proof ($G = 0$ on all eight tokens), proved in **192 s** (whole command) and verified in **25 s** on CPU and rechecked with Lean on a second machine.

In a separate steady-state throughput benchmark on the same 8×H200 node, proving **112 requests per batch** averaged **207.2 s** per batch (`541 tok/s`, or `68 tok/s/GPU`), corresponding to **32.8×** the per-token time of BF16 vLLM prefill (`17,725 tok/s`, without NVLS) [measured]. At 8 requests per batch, steady-state proving averaged **22.1 s** per batch (`363 tok/s`, **48.9×** overhead).

## Why Nemotron 3 Ultra Fits FlashProve’s Primitives — and Where It Breaks Them

FlashProve’s `bf16` hybrid route (`functions/hybrid`) already supports every block kind used by Nemotron 3 Ultra: Mamba-2 state-space mixers, NoPE grouped-query attention, and Latent-MoE blocks with non-gated squared-ReLU ($\operatorname{ReLU}^2$) routed experts, a squared-ReLU shared expert, and a sigmoid router with FP32 selection bias [up] [hf].

The obstacle is scale. Ultra exceeds **five explicit bounds** of upstream FlashProve (`B1`–`B5`), summarized below [ours] [up]:

| Bound | Dimension | Ultra 550B | Upstream Limit | Work Required |
|---|---|---:|---:|---|
| `B1` | FlashProve layers | 60 | $\le 48$ | Python cap lifted to 64 (`UltraWide` shape) |
| `B2` | Mamba-2 width ($d_{\text{inner}} = 64 \cdot H$) | $256 \times 64 = 2^{14}$ | $H < 256$ (strict) | **Lean 4 re-proof** (`Scan.ok`, `MixScanTop.wide`) |
| `B3` | Mamba-2 heads per group | 32 | $\le 16$ | CUDA `addStates` re-tiled over member halves |
| `B4` | Shared expert hidden width | 10,240 | $\le 2^{13} = 8{,}192$ | **Lean 4 re-proof** (`Experts.ok`, `MixExpertsTotal`) |
| `B5` | Per-card expert table capacity | 2,621,440 / 327,680 | $\le 2^{21}$ / $\le 2^{18}$ | Planner and kernel table capacity lifted |

All 27 patches on top of upstream `c0b9013` are maintained as a linear patch queue (`fork commit 23533063368f5e9a627ba44c50f2dce65a63660d`), and `lean/tools/check.sh` passed twice on the widened Lean predicates with zero `sorry` and zero new axioms [measured].

## Squared-ReLU Gauge Invariance: Fixing the Converter Refusal Without Touching the Verifier

When converting the pinned NVIDIA BF16 checkpoint (`77df655d`, 232 shards, `1.121 TB`), FlashProve’s stock converter refused three early MoE blocks: checkpoint blocks **1**, **3**, and **5** (frame layers 0, 1, and 2) [measured].

In FlashProve’s `bf16` hybrid route, each MoE layer chooses a single power-of-two latent gain that must simultaneously:
1. keep the largest squared-ReLU sum below the upper clamp ($2^{15}$), and
2. keep the sum of faint lines below a fixed rounding-error ceiling [up].

In blocks 1, 3, and 5, those two constraints are mathematically disjoint: even at the **lowest clamp-safe exponent**, the faint-line sum exceeds the allowed bound by up to **10.8 orders of magnitude** ($1.24 \times 10^{-16}$ vs. $1.92 \times 10^{-27}$ in block 1) [measured]. No single layer-wide gain can satisfy both conditions.

Rather than weakening FlashProve’s converter rules or modifying the Lean verifier, RFC 0018 exploits an exact symmetry of the non-gated squared-ReLU expert layer. For any routed expert neuron with up-projection row $U \in \mathbb{R}^{d_{\text{latent}}}$ and paired down-projection column $D \in \mathbb{R}^{d_{\text{latent}}}$, positive scaling commutes with $\operatorname{ReLU}$ and squaring doubles the exponent:

$$
\operatorname{ReLU}^2\!\left(2^q U x\right) \cdot \left(2^{-2q} D\right)
= \left(2^q \operatorname{ReLU}(U x)\right)^2 \cdot 2^{-2q} D
= 2^{2q} \operatorname{ReLU}^2(U x) \cdot 2^{-2q} D
= \operatorname{ReLU}^2(U x) \cdot D
$$

For each offending neuron with positive squared-sum statistic $s$, we choose a negative power-of-two shift divisible by 4:

$$
q = \min\!\left(0,\; 4 \left\lfloor \frac{\text{target} - \operatorname{frexp}(s).\text{exponent}}{4} \right\rfloor \right)
$$

Because $q$ is an integer power of two, multiplying BF16 weights by $2^q$ and $2^{-2q}$ shifts only the 8-bit BF16 exponent field while leaving every mantissa bit untouched (checked against overflow and subnormal underflow). Applying this gauge transformation to **336,168 expert neuron pairs** (`0.27%` of routed experts across 15 shards, `1,376,944,128` BF16 words) satisfies all 96 gain checks of the **untouched** FlashProve converter [measured]:

| Checkpoint Block | Frame Layer | Original Exp. | Target Exp. | Lowest Clamp-Safe Exp. | Faint Total vs. Limit | Rescaled Neurons |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 0 | $-7$ | $-23$ | $-10$ | $1.24\times 10^{-16}$ vs. $1.92\times 10^{-27}$ | 7,570 |
| 3 | 1 | $-4$ | $-20$ | $-7$ | $5.60\times 10^{-14}$ vs. $1.17\times 10^{-24}$ | 72,094 |
| 5 | 2 | $-3$ | $-11$ | $-6$ | $1.56\times 10^{-12}$ vs. $5.26\times 10^{-15}$ | 256,504 |

Three independent checks validate the derived checkpoint [measured]:
1. **Exact byte-for-byte invertibility:** Applying the inverse shifts recovers NVIDIA’s published SHA-256 on all 15 modified shards (including safetensors headers).
2. **Bit-for-bit PyTorch logit equality:** Across **4,097 prompts** (`537,001,984` next-token scores in BF16 products / FP32 inter-block arithmetic), original and rescaled checkpoints produced **0 differences**.
3. **FlashProve reference equality:** On the proved prompt in FlashProve’s Python reference arithmetic, all `131,072` vocabulary logits matched with **0 differences**.

## Eliminating 1.06 TB of Redundant Page Cache (RFC 0019)

FlashProve’s default hybrid setup converts routed experts into `714` transposed binary files (`1.040 TB`) and symlinks the original checkpoint directory so the prover reads the remaining `949` non-expert views directly from source shards. On Ultra, pinning both trees in the OS page cache sums to **2,161.75 GB**, exceeding a `1,984 GiB` allocation before runtime buffers [measured].

RFC 0019 writes those `949` direct BF16 views (`60.31 GB`) alongside the `714` transposed files (`1,663` regular files totaling **1,100.98 GB**), detaching the symlinked source checkpoint from the prover’s cache walk. That single change saves **1,060.77 GB** of host page-cache pressure while preserving every weight bit and leaving the verifier, commitments, and Lean theorems untouched [measured].

## Measuring Overhead Honestly

A single cold-start run (`one-reply` on 24 December) took `319.2 s` to write + prove versus `120.6 s` for an unproved control (`2.65×`), but nearly all of that time was reloading `1.1 TB` of weights from storage (generation itself took `5.4 s`).

To measure real steady-state cost, we ran 15 consecutive proving batches on 8×H200 (averaging batches 1–9 per upstream protocol) and compared per-token proving time against vLLM BF16 prefill on the exact same node [measured]:

- **vLLM BF16 prefill (8×H200, no NVLS):** `17,725 tok/s` (`~21,314 tok/s` rough zero-allreduce estimate [est]).
- **Prover at 112 requests/batch:** `207.2 s/batch` (`206.6–207.8 s`), `541 tok/s` (`68 tok/s/GPU`) — **32.8×** overhead (`~39×` vs. zero-traffic estimate).
- **Prover at 8 requests/batch:** `22.1 s/batch` (`21.9–22.3 s`), `363 tok/s` (`45 tok/s/GPU`) — **48.9×** overhead (`~59×` vs. zero-traffic estimate).

Note that these overhead factors are **not** directly comparable to Anthropic’s published `12×–22×` range on Llama 4 Maverick / Nemotron 3 Super: hardware, model sizes, and vLLM precision (FP8 experts upstream vs. BF16 here, without NVLS) all differ, and the timed proofs passed only the prover’s own unproved check rather than the client verifier.

## Explicit Caveats and Next Steps

Every claim in this release carries explicit cryptographic boundaries documented in `claims.json` and on our verification page:

1. **Commitment vs. model identity:** The proof binds replies to a cryptographic commitment; linking that commitment to rescaled Nemotron 3 Ultra rests on Lucid’s records until third parties independently re-commit from NVIDIA’s release.
2. **Unlisted key & unreviewed fork patches:** Full Lean verification uses Lucid’s 27-patch fork (`PR #69`), whose widened Lean predicates have not yet been audited outside Lucid.
3. **Stand-in safeguard & FlashProve arithmetic:** Score $G = 0$ certifies exactness under FlashProve’s specified arithmetic (not necessarily vLLM or NVIDIA’s kernel rounding), and the safeguard model is FlashProve’s stand-in.
4. **No external check yet:** Independent verification by outside researchers is the immediate next milestone — start on the Verify It Yourself page using either the 3-minute Docker quick-check on unchanged upstream FlashProve or the full Lean reproduction.
