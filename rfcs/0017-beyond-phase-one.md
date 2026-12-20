---
rfc: 0017
title: Beyond phase 1: classes, integers, Blackwell, multi-node and Kimi K3
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-20
depends-on: [0001]
supersedes: []
milestone: M6
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0017: Beyond phase 1: classes, integers, Blackwell, multi-node and Kimi K3

## Summary

Phase 1 proves Nemotron 3 Ultra with the bf16 hybrid route, as a class of one, on 8×H200 (RFC 0001). This RFC records what each next step would take, so that none is started by accident or blocked by a phase-1 shortcut:

| Track | What it buys | Size of the work | Verdict |
|---|---|---|---|
| A. Ultra in a class with Super (`hidden-bf16-XL`) | hides *which* model | medium: a new class; every member pays Ultra's pace | after M5, if a provider asks for it |
| B. The integer route (`int_hybrid`) for Ultra | ~3–4× throughput [est] | large: Super-sized constants in Python, CUDA and Lean | first candidate for phase 2 |
| C. Blackwell port (sm_100) | more HBM, faster serving | large: >100 kernels, CUTLASS Sm90 collectives, BF16 rounding | wait for upstream, or after B |
| D. More than 8 cards, multi-node | room for >1.3T models | very large: protocol, soundness note, prover | only with E |
| E. Kimi K3 (2.8T) | the largest open model | a new system version | not planned |
| F. Nemotron 4 watch | a successor target | none until weights ship | watch |

Every track is gated on phase 1's definition of done (RFC 0001 S1–S7). None of them may change phase-1 keys.

## Motivation

The user's question was whether FlashProve can go *bigger*. Phase 1 answers it for 550B on one node. The engineering we do in phase 1 determines whether the next steps are cheap or expensive. Two examples:
- If RFC 0006 widens latent MoE by generalising the bf16 functions, the same generalisation serves track B.
- If RFC 0009 hard-codes 8 cards anywhere new, track D gets harder.

This RFC sets rules phase 1 must follow (§Design, "Constraints on phase 1") and gives each track a trigger, a cost and an owner question.

## Goals / Non-goals

**Goals.**
- For each track: what changes, where upstream it lives (with citations), the cost, and the condition to start it.
- A small set of constraints on phase-1 code that keep these tracks open.

**Non-goals.**
- Designing any track to RFC depth. Each becomes its own RFC when started.
- Committing to dates.

## Design

### Constraints on phase 1

1. **No new Ultra-only constants where a parameter would do.** Each bound RFCs 0005–0007 widen is widened as a parameter with a ceiling, not set to Ultra's value. Lean bounds stay symbolic where the proof allows.
2. **No new card-count assumptions.** Do not add any code that assumes 8 cards beyond what upstream already does (`MAX_CARDS = 8` [up] `upstream:prover/machine.h:30`).
3. **Keys name their function versions** (RFC 0002 §3 rule 3), so a later class or integer key never collides with a phase-1 key.

### A. Ultra in a class with Super: `hidden-bf16-XL`

**What a class is.** Upstream's `hidden-bf16` is a class of public architecture whose bounds "are the larger of Maverick's and Nemotron Super's sizes, but for heads and vocabulary" [up] `upstream:spec/HIDING.md:75`. A key in a class hides which member it serves, within what shows: kinds, bounds, budgets, time, and the tokenizer that clients hold [up] `upstream:spec/HIDING.md:73-83`. Phase 1's `ultra-bf16` is a class of one, so it hides the weights but names the model ([SPEC §6.5](../docs/SPEC.md)).

**The XL class.** A class whose bounds are the larger of Super's and Ultra's sizes. Ultra is at least as large as Super on every axis [ours, from `configs/nemotron-3-{super,ultra}.json`]:

| Axis | Super | Ultra | XL bound |
|---|---|---|---|
| d_model | 4096 | 8192 | 8192 |
| Mamba heads (groups) | 128 (8) | 256 (8) | 256 (8) |
| attention heads / KV heads | 32 / 2 | 64 / 2 | 64 / 2 |
| experts, top-k | 512, 22 | 512, 22 | 512, 22 |
| latent, expert hidden, shared hidden | 1024, 2688, 5376 | 2048, 5120, 10240 | Ultra's |
| FlashProve layers | 48 | 60 | 60 |
| vocabulary | 131072 | 131072 | 131072 |

So XL is Ultra's shape with Super as a padded member. Every phase-1 widening (RFCs 0005–0007) carries over unchanged. The class needs:
- a class text with the bound list above;
- padding rules for Super (zero rows, as `released.py shape()` already pads latent and shared [up] `upstream:functions/super/released.py:44-45`);
- one listed key per length, which all providers must take [up] `upstream:spec/HIDING.md:83`.

**Its cost: every member pays the slowest member's pace.** "A provider names its model if it picks the most requests that fit its cards, or the pace and count of batches that its model keeps up with: all take those of the slowest" [up] `upstream:spec/HIDING.md:83`; see also [up] `upstream:spec/MIXED.md:96`. On H200, per `tools/hbm_estimate.py` [ours, est: upstream's fitted formula, used beyond its fitted widths]:

| Slots per card at | 1K | 2K | 4K | 8K |
|---|---|---|---|---|
| Super alone | 30 | 15 | 6 | 2 |
| Ultra alone (and so XL, at least) | 15 | 7 | 3 | 1 |

A Super provider in XL therefore gives up half its slots at 1K–8K. It also runs at Ultra's batch pace: 627 tok/s/H100 for Super [up] `upstream:guide/performance.md:14` against 100–170 tok/s/H200 for Ultra [est, SPEC §8]. That is roughly a 4–6× loss for Super [est]. Upstream's own class accepts the same trade between Maverick and Super.

**Hiding limits specific to this pair.**
- Super and Ultra have the same vocabulary size [hf]. Whether their tokenizers are byte-identical is **unknown**, and it decides whether "the tokenizer, which every client needs" names the member [up] `upstream:spec/HIDING.md:82`.
- Time separates members "more so with length" [up] `upstream:spec/HIDING.md:82`. Super padded to Ultra's shape must be served at Ultra's pace (above), and its writer's latency too.

**Trigger.** A provider who wants to hide which Nemotron it serves. **Cost** [est]: one class text, padding, a new key set, ~1 week of engineering plus one keep campaign (RFC 0011's budget per key).

### B. The integer route for Ultra (`int_hybrid`)

**Why.** On Super, upstream's integer `hidden` spec proves 2,260 tok/s/H100 against 627 for `hidden-bf16` [up] `upstream:guide/performance.md:11,14`: about 3.6×. Applied to Ultra's bf16 estimate, that is ~360–610 tok/s/H200 [est: assumes the same ratio holds at twice the width]. Integer keys approximate bf16 rather than reproduce it, and need calibration on Ultra's activations (the `super` functions' fitted gains).

**What is Super-specific today.** The integer hybrid route is written for Super's sizes. Each item below must be generalised to a parameter, not raised to Ultra's value (constraint 1).

| Layer | Place | What is fixed | Ultra needs |
|---|---|---|---|
| Menu | `functions/menu/takes.py:27-37` | `super` family: width ≤ 5120, members ≤ 16 a group, shared ≤ 2^13, latent = 1024 exactly [up] | 8192, 32, 10240, 2048 |
| Menu | `functions/menu/classes.py:169` | rooms `neurons=2**13, shared=2**13, groups=8, picks=24` [up] | shared 10240 |
| Function | `functions/super/rules.py:35-53, 66-72` | `SUPER` dict (width 4096, latent 1024, neurons 2688, shared 5376, heads 128, pattern) and `assert c[key] <= SUPER[key]` for width, groups, latent, experts, chosen, neurons, shared [up] | lift the asserts to the class's bounds |
| Function | `functions/super/convert.py:38` | `INPUTS` anchored at 4096, `o` at 96·HEAD, `shared_down` at 5376 [up] | ratios at Ultra's sizes |
| Function | `functions/super/released.py:44` | `shape(config, latent=1024)` [up] | latent from the config |
| CUDA | `functions/super/format.h:90-91` | `LATENT` cut and `LATENT_BOX{11, 3, 5, 1024}` [up] | a 2048 box; kernels re-checked |
| Lean | `lean/KL/NemF.lean:23-25, 47-49, 74-80` | cuts and lines at width 4096, `latentCut` at 1024 [up] | parameterised, then re-proved |
| Lean | `lean/KL/SuperSizes.lean:28` | 512 experts and 22 picks in the routing theorem [up] | unchanged for Ultra (also 512, 22) |
| Lean | `lean/KL/EvalBoundsHybrid.lean:21-23` | norm bounds "at the ratio d : 4096" [up] | already a ratio; check the constants at 8192 |
| Semantics | `spec/semantics/int_hybrid.md:83,100` | reference rows at D / 4096 [up] | already a ratio |
| Compiler | `spec/COMPILER.md:72` | "the stream's 8,192 channels" are a fixed room [up] | Ultra's d_model is exactly 8192: at the edge, no slack |
| Constants | `THIRD_PARTY.md:18` | 17 constants of `functions/super/format.h` (and twins in Lean and `readable/`) "may depend on" Ultra [up] | re-fit or confirm on Ultra |

Two further points:
- The ints and wide families stop at `WIDEST = 5632` for `functions/ints/norm.cu` [up] `upstream:functions/menu/takes.py:17`. Whether the `super` kernels share that ceiling is **unknown** and is the first thing to read.
- Super's Mamba heads are 128 against Ultra's 256. Upstream's integer heads ceiling is `HEADS = dict(..., super=256, ...)`, from `functions/super/linear.cuh` [up] `upstream:functions/menu/takes.py:49`. Ultra sits exactly at it.

**Trigger.** Phase 1 at S7, and a throughput need above the bf16 route's. **Cost** [est]: 2–3 engineer-months, most of it Lean re-proof of `NemF`/`NemBase` at a symbolic width, plus calibration (RFC 0008's method, re-run).

### C. Blackwell port (sm_100)

**Facts.** The prover builds for `sm_90a` only [up] `upstream:Makefile:38`. "Over 100 of its about 1,450 kernels compile to traps for Blackwell" [up] `upstream:spec/LIMITS.md:125`. Long bf16 requests "rest on how an H100 cuts BF16 products, which no manual promises. A card that cuts otherwise stops, says so and proves none of them" [up] `upstream:spec/LIMITS.md:132`. Upstream adds: "By a count, newer cards would speed serving up more than proving" [up] `upstream:spec/LIMITS.md:125`.

**Work.**
1. Port the trapping kernels, starting with CUTLASS's Sm90 collectives (WGMMA, TMA warp-specialised).
2. Re-establish BF16 product rounding on sm_100. This is a test before it is a port: if Blackwell's BF16 MMA cuts differently, long bf16 is closed there until the reference semantics change.
3. Re-fit rooms (`functions/exact/takes.py` `ROOM = 88e9` [up] `upstream:functions/exact/takes.py:20`) for 192 GB cards.

**Gain** [est, `tools/hbm_estimate.py --hbm 192`]: Ultra goes from 15/7/3/1 to 21/10/4/1 slots a card at 1K/2K/4K/8K (the tool's proportional room; the H200 plan is 14/7/3/1, RFC 0009). Serving gains more: Ultra's FP8 copy fits 8×B200 (RFC 0012).

**Trigger.** Upstream ships a Blackwell build (preferred: we inherit it through RFC 0002's rebase), or H200 supply ends. **Cost** [est]: 3–6 engineer-months if done here. Not before track B, since both touch the same kernels.

### D. More than 8 cards and multi-node

Eight is written into four layers:

| Layer | Where | What |
|---|---|---|
| Protocol parameters | `spec/PARAMETERS.md:10` | `cards: pos = 8` [up] |
| Program format | `spec/MACHINE.md:16` | `"cards": 1\|2\|4\|8` [up] |
| Prover | `prover/machine.h:30` | `MAX_CARDS = 8` sizes static arrays (`foldrows.cu:232`, `rounds.cu:21`, `machine.h:79,104`) [up] |
| Security argument | `spec/SECURITY.md:199` | outside points miss the domain "over p if it has at most 2^31 points, which holds on up to 8 cards, and which audit and Lean test", so "an unopened column holds a uniform element in each row" [up] |

The security line is the hard one. Row r of card k has index `cards × r + k` [up] `upstream:spec/MACHINE.md:55`, so the evaluation domain grows with the card count. Past 2^31 points the argument that unopened columns stay uniform (hiding) must be redone, together with the audit and Lean checks that enforce it. This is a change to proved code. It needs a new Lean statement and re-proof, not a constant bump.

The prover's cards talk by CUDA peer access and IPC handles inside one machine (`cudaDeviceEnablePeerAccess` [up] `upstream:prover/main.cpp:638`; `cudaIpcOpenMemHandle` [up] `upstream:prover/pinners.cpp:63`). There is no NCCL or other network collective in `prover/` or `functions/` [ours: grep at the pin]. The program's shared sums and `spread` total "over all cards" [up] `upstream:spec/MACHINE.md:36,42`. Multi-node therefore means a new transport under every collective op.

**What it buys.** The bf16 total cap is 51 × 26,095,796,224 ≈ 1.33e12 weights [up] `upstream:spec/TAKEN.md:48`, `upstream:functions/exact/takes.py:19,45`. It is per text, not per card, so more cards alone do not lift it. Track D matters only together with a new cap, i.e. with track E.

**Trigger.** Only as part of E. **Cost** [est]: a new protocol version; 6+ engineer-months including Lean.

### E. Kimi K3 feasibility

**The model** [hf, `moonshotai/Kimi-K3` card and config]:
- 2.8T total (2.78T stored), 104B active;
- 93 layers (1 dense), 69 Kimi Delta Attention + 24 gated MLA, Attention Residuals;
- hidden 7168, 96 heads;
- 896 experts, top-16, 2 shared; latent 3584, expert hidden 3072; SiTU-GLU;
- vocabulary 160K, 1M context;
- released as MXFP4 weights with MXFP8 activations (QAT), ≈ 1.4–1.5 TB.

Research note 01 §6 has the comparison.

**Memory arithmetic** [est, from the [hf] sizes; assumes three matrices an expert, as a gated GLU has]:

| Quantity | Value | Limit | Verdict |
|---|---|---|---|
| Routed weights in one layer: 896 × 3 × 3072 × 3584 | 29.6e9 | 26.1e9 a layer [up] `upstream:spec/TAKEN.md:48` | over, by 13% |
| Routed weights in 92 MoE layers | 2.72e12 | 1.33e12 in all [up] `upstream:functions/exact/takes.py:45` | over, ~2× |
| BF16 bytes stored | ≈ 5.6 TB | P1 host 4 TB (RFC 0003); upstream's 2 TB | over |
| BF16 streamed a card a batch, 8 cards | ≈ 700 GB | Ultra ≈ 137 GB (SPEC §8) | ~5× Ultra |
| HBM of 8×H200 / 8×B200 | 1.13 / 1.54 TB | 5.6 TB bf16; 1.4 TB MXFP4 | serving only in MXFP4, on B200 |
| Active parameters | 104B | Ultra 55B | ~1.9× proving work a token |

**New kinds.** Nothing in K3's mixer or MLP is offered upstream:
- KDA (a delta-rule linear attention, not Mamba-2's scan);
- gated MLA (latent attention);
- AttnRes (residuals across layers);
- SiTU-GLU;
- two shared experts beside many chosen ones, which upstream lists as not offered [up] `upstream:guide/your-model.md:19`;
- MX formats.

Each is a new function with Python, CUDA and Lean, and FlashProve's bf16 route would prove a bf16 upcast, not the MXFP4/MXFP8 arithmetic K3 was trained to run.

**Verdict.** K3 is a new system version, not a port. It needs tracks C and D, a raised weight cap, a host beyond 6 TB or weights streamed from disk, MX numerics, and five new block kinds. **Not planned.** We will revisit if upstream adds MLA or delta-rule attention, or multi-node.

### F. Nemotron 4 watch

Nemotron 4 (Ultra, Super, Lightning) was announced on 2026-12-01 with no weights, and Super is due "early 2027" (research note 01 §2, press sources). Its architecture is unknown. When weights appear, run the `model-scout` skill on the repository and revision. A successor that stays in the Mamba-2 + latent-MoE family is a phase-1-style port. One that adds new kinds goes the way of track E.

## Soundness, hiding and trust impact

- **A** adds hiding of the member, within the limits upstream lists [up] `upstream:spec/HIDING.md:73-83`. No soundness change.
- **B** changes numerics from exact bf16 to integer approximations. Soundness of the statement is unchanged, but the statement is weaker (closeness to a calibrated reference).
- **C** is a prover port. Soundness rests on the verifier, not the prover, but the BF16-rounding assumption must hold or long bf16 must close [up] `upstream:spec/LIMITS.md:132`.
- **D** changes a proved argument (SECURITY.md:199) and requires new Lean proofs.
- **E** inherits all of the above.

## Resource impact

All figures are [est]:

| Track | Engineering | Machines |
|---|---|---|
| A | ~1 week + keep | P1 and P2 as phase 1 |
| B | 2–3 months | P2 Lean (134 min a full check [up] `upstream:lean/RUNS.md:222`, more with new proofs), P1 calibration |
| C | 3–6 months | 8×B200 |
| D, E | 6–12+ months | multi-node, >6 TB host or disk streaming |

## Test and acceptance plan

This RFC is accepted when:
1. The constraints on phase 1 are adopted by RFCs 0005–0007 and 0009 (reviewers check each).
2. Each track's citations are re-verified at the pin by the `rfc-review` skill.

It has no implementation of its own. Each track, once started, becomes an RFC with its own plan.

## Alternatives considered

1. **Pursue K3 instead of Ultra.** Rejected in RFC 0001: five new kinds, ~5× memory, more than 8 cards.
2. **Start track B in phase 1** (integer route first). Rejected: it needs more new Lean than the bf16 route (RFC 0001's route comparison), and bf16 gives exact replies, the stronger first claim.
3. **No forward planning.** Rejected: constraint 1 alone avoids months of rework in track B.

## Risks and open questions

1. Are Super's and Ultra's tokenizers byte-identical? This decides track A's hiding. *Action:* compare the tokenizer files at both pinned revisions (RFC 0004).
2. Does the `super` CUDA family share `norm.cu`'s `WIDEST = 5632`? *Action:* read `functions/super/*.cu` before track B starts.
3. Does sm_100's BF16 MMA round products as H100's does? *Action:* a micro-test on one B200 (cheap), before any port.
4. Will upstream move past 8 cards or onto Blackwell itself? If so, tracks C and D become a rebase (RFC 0002).
5. **Is K3's per-expert parameter count 3 × 3072 × 3584?** It assumes a gated GLU with three matrices. *Action:* read K3's safetensors index before quoting the layer overage outside this RFC.

## References

- Upstream (at the pin): `spec/HIDING.md` §7, `spec/MIXED.md:96`, `guide/performance.md:11,14`, `functions/menu/takes.py`, `functions/menu/classes.py`, `functions/super/{rules,convert,released}.py`, `functions/super/format.h`, `lean/KL/{NemF,SuperSizes,EvalBoundsHybrid}.lean`, `spec/semantics/int_hybrid.md`, `spec/COMPILER.md:72`, `THIRD_PARTY.md:18`, `Makefile:38`, `spec/LIMITS.md:125,132`, `spec/PARAMETERS.md:10`, `spec/MACHINE.md:16,36,42,55`, `spec/SECURITY.md:199`, `prover/machine.h:30`, `spec/TAKEN.md:48`, `functions/exact/takes.py:19,45`, `guide/your-model.md:19`
- [docs/SPEC.md](../docs/SPEC.md) §12
- [Research note 01: model selection](../docs/research/01-model-selection.md)
- [Research note 04: resource model](../docs/research/04-resource-model.md)
- [RFC 0001](0001-project-scope-and-target-model.md), [RFC 0002](0002-upstream-fork-and-patch-queue.md), [RFC 0003](0003-hardware-platform.md)
- `moonshotai/Kimi-K3` model card [hf]
