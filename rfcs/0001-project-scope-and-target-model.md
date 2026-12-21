---
rfc: 0001
title: Project scope and target model
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: []
supersedes: []
milestone: M0
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0001: Project scope and target model

## Summary

NemoFlash ports FlashProve 0.20.0 to **NVIDIA Nemotron 3 Ultra 550B-A55B**. It proves Ultra's BF16 master weights on FlashProve's **bf16 hybrid route** (`functions/hybrid`), under a public-architecture spec, `ultra-bf16`, first at 1K tokens and then at 8K. The reference node is **8×H200 with 4 TB of host RAM**.

This RFC fixes four things that every other RFC builds on:
- the target and its pinned revision;
- the route;
- the scope and non-goals;
- the definition of done.

## Motivation

Upstream FlashProve proves Llama 4 Maverick (400B, 17B active) in every spec. It proves Nemotron 3 Super (120B, 12B active) in its integer class and in hidden-bf16 [up] `upstream:spec/MODELS.md` §6 (last line: "Maverick fits all listed classes, and Nemotron 3 Super those in integers and hidden-bf16, without its least step"). Upstream says these are the only known members with experts: "with this tree's converters and at these sizes Maverick and Nemotron 3 Super are the known members with experts, and the second alone has Mamba" [up] `upstream:spec/MIXED.md:96`.

A FlashProve author has said the DSL "should be flexible enough to at least support larger models", but that they had not tried it. Proving a model larger than Maverick tests three things at once:
- whether the DSL, the Lean definitions and the prover really are size-generic;
- where they are not;
- what it costs.

[research/01-model-selection.md](../docs/research/01-model-selection.md) surveys every open model above 400B as of 2026-12-20. Only Nemotron 3 Ultra uses no block kind that FlashProve lacks [hf, up]. Every other candidate needs at least one new hand-written function and new Lean theorems: MLA, linear or delta-rule attention, sparse attention with an indexer, mHC, or native 4-bit formats. "No new kind of layer can be written and proved" from a text alone [up] `upstream:ARCHITECTURE.md:25`.

## Goals / Non-goals

### Goals

| ID | Goal |
|---|---|
| G1 | Prove replies of Ultra 550B-A55B (BF16 master weights) under FlashProve's protocol, verified by clients on a CPU |
| G2 | Keep the Lean guarantees: every key kept by Lean, every widened predicate re-proved |
| G3 | Measure honest pass rates and adversarial detection on Ultra |
| G4 | Reproducible: pinned upstream, pinned checkpoint, reproducible client builds, every number traceable |
| G5 | Document the path to ≥ 1T models without building it |

### Non-goals (phase 1), with the reason for each

| Non-goal | Why |
|---|---|
| Integer routes (`fastest`, `hidden`) | Nemotron support there is Super-specific. It fixes `latent = 1024`, d_model ≤ 5,120, experts ≤ 512 and top_k ≤ 24 [up] `upstream:spec/TAKEN.md:17,30-31,58`, and `lean/KL/NemBase.lean` fixes d = 4096. RFC 0017 |
| Hiding which model answered (a class with Super or Maverick) | Every member would pay Ultra's slots and pace: "all providers take the slots and pace of the slowest" [up] `upstream:spec/MIXED.md:96`. RFC 0017 |
| Proving NVFP4 or FP8 arithmetic | The bf16 scheme has no such formats, and upstream refuses quantized checkpoints [up] `upstream:statement/source.py:48`. NVFP4 *servers* are an adversary in RFC 0013 |
| Contexts above 8K | No long form beside Mamba-2 or latent experts in bf16 [up] `upstream:spec/TAKEN.md:42` ("no chunked") |
| More than 8 GPUs, multi-node, Blackwell | Protocol and kernel work; see RFC 0017 |
| The MTP head | It drafts tokens and is not part of the model's function; left out as upstream leaves out Super's [up] `upstream:examples/nemotron.model:3` |

## Design

### 1. Target

| Item | Value |
|---|---|
| Model | NVIDIA Nemotron 3 Ultra 550B-A55B |
| Repository | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` |
| Revision | `77df655d5e9f8362164ed14dd8b48f8bce657498` [hf] (lastModified 2026-08-24) |
| Size | 1,121,049,257,984 bytes; 560,524,578,816 parameters stored [hf]; 549,308,968,960 in the backbone [ours] |
| License | OpenMDW-1.1 [hf] |
| Config | pinned copy at [configs/nemotron-3-ultra.json](../configs/nemotron-3-ultra.json) |

The Base checkpoint (`…-Base-BF16`) has an identical config [hf]. We prove the post-trained (instruct) checkpoint, because clients query a chat model. Moving the pin is a change to this RFC.

### 2. Route

The **bf16 hybrid route**: a bf16 model text with Mamba2 and latent MoE derives "a bounded shape of functions/hybrid" [up] `upstream:spec/COMPILER.md:11`. Its sizes are set exactly to Ultra's, as "a class of one" [up] `upstream:spec/COMPILER.md:13`.

| Route | Speed on Super, per H100 [up] | Bounds Ultra breaks | Lean work |
|---|---|---|---|
| **bf16 hybrid** | 627 tok/s (hidden-bf16) | 5 (SPEC §5.2) | re-prove 2 predicates (Mamba width `Scan.ok`, shared hidden `Experts.ok`), both expected light; lift 2 Lean checks that no theorem reads (heads a group, expert table) |
| int_hybrid | 2,260 tok/s (hidden) | ≥ 9 | regenerate Super-specific `KL/NemBase`, `NemF`, `SuperSizes` and `EvalBoundsHybrid`, plus format changes |

Speeds are from `upstream:guide/performance.md:11,14` [up]. The integer route is 3.6× faster on Super (2,260 against 627 tok/s per H100 [ours, arithmetic]), but it is a re-design for Ultra, not a resize. Phase 1 accepts the slower route to reach a sound end-to-end result.

### 3. Specs

| Spec | Context | First milestone |
|---|---|---|
| `ultra-bf16` | 1K | M3 |
| `ultra-bf16-8K` | length keys to 8K | M5 |

RFC 0010 writes them. Each hides **the weights, not the model's kind**: the guarantee of upstream's public bf16 spec on Maverick [up] `upstream:README.md` (table, row "bf16, exact sums").

### 4. Work breakdown

| Work package | RFC | Kind |
|---|---|---|
| Upstream fork and patch queue | 0002 | engineering |
| Hardware | 0003 | procurement and ops |
| Checkpoint ingestion, source text | 0004 | engineering |
| Mamba-2 wider (B2, B3) | 0005 | **Lean re-proof** (B2) + kernel re-tiling (B3) |
| Latent MoE wider (B4, B5) | 0006 | **Lean re-proof** (B4) + capacity spike (B5) |
| Depth 60 (B1) [ours; 48 up: `spec/TAKEN.md:42`] | 0007 | engineering, first run past 48 |
| Numerics calibration | 0008 | measurement |
| Prover memory on H200 | 0009 | engineering |
| Specs and keys | 0010 | engineering + Lean runs |
| Lean keep, listing, trust | 0011 | engineering + release |
| Serving | 0012 | engineering |
| Evaluation | 0013 | research (measurement) |
| Tests, perf, ops | 0014–0016 | engineering |
| Beyond phase 1 | 0017 | design only |

### 5. Definition of done

These are the criteria of SPEC §3.3, restated as gates:

| ID | Gate |
|---|---|
| S1 | ≥ 30 Ultra replies at 1K proved under `ultra-bf16` on 8×H200; `./fp verify` → `PASSED`; one flipped byte → `NO` |
| S2 | The key kept by Lean; widened predicates re-proved; `lean/tools/check.sh` green |
| S3 | ≥ 80 tok/s per GPU at 1K (goal 150) |
| S4 | Proofs ≤ 64 MiB; client verification ≤ 10 s on one core |
| S5 | Honest pass rates on ≥ 5 languages, judged at temperatures 0 and 1, plus group pass rates at 0.6; ≥ 4 dishonest servers measured |
| S6 | `ultra-bf16-8K` passes S1 and S2 |
| S7 | Every number in docs traceable; CI green |

Phase 1 ends at M6 (SPEC §9), when S1–S7 hold.

### 6. Invariants

1. We do not weaken a guarantee in order to pass a gate. If a guarantee cannot hold for Ultra, the RFC says so and the release names the gap. Examples: hiding refused by `index --hiding`, or a clamp the converter cannot meet.
2. Each change to upstream is the smallest that serves Ultra. Changes to listed upstream keys are out of scope.
3. Estimates stay labelled `[est]` until a run replaces them.

## Soundness, hiding and trust impact

This RFC adds no mechanism. It sets the bar that later RFCs must meet:
- soundness as upstream's, for keys Lean keeps;
- hiding of weights where `index --hiding` and `klq` pass;
- trust in our key list in place of Anthropic's (RFC 0011).

Choosing a public-architecture spec means clients learn that the model is Ultra-shaped. That is a deliberate non-goal of hiding, not a leak.

## Resource impact

Set by RFCs 0003 and 0009. In summary [est]:
- P1: an 8×H200, 4 TB RAM, ≥ 16 TB NVMe node, for about 7–8.5 weeks across M0–M6 (≈ 9,400–11,400 GPU-hours plus 25% contingency; SPEC §9, RFC 0003).
- P2: a CPU node with ≥ 1.5 TB RAM for planning and Lean.
- About 26–29 person-weeks in total (SPEC §9).

## Test and acceptance plan

This RFC is accepted when:
1. `python3 tools/nemotron_params.py configs/nemotron-3-ultra.json` reproduces §1's numbers. It does: `tests/test_tools.py::ParamModel`.
2. A maintainer confirms the pinned revision's `config.json` matches `configs/nemotron-3-ultra.json` byte for byte.
3. RFCs 0002 and 0003 are accepted, which makes M0 possible.

It is implemented when S1–S7 hold.

## Alternatives considered

1. **Kimi K3 (2.8T / 104B).** It needs new functions for KDA, gated MLA, AttnRes and SiTU-GLU, and MX formats. Its BF16 form is ≈ 5.6 TB, beyond one node [hf, est]. Rejected for phase 1; RFC 0017.
2. **Other ≥ 400B MoE models** (DeepSeek V4, Qwen3.8/3.5, GLM-5, Mistral Large 3/4, MiniMax-M3, Ling). Each needs new kinds (research note 01 §6.1). Rejected.
3. **Nemotron 3 Super again, at 8K or faster.** Upstream has done it. It teaches nothing about scale.
4. **Ultra on the integer route.** Faster (3.6× on Super [up: `guide/performance.md:11,14`; ours, arithmetic]), but Super-specific at protocol level. Deferred to RFC 0017.
5. **Ultra in hidden-bf16's class with Maverick and Super.** It would widen a listed class's bounds and slow every member to Ultra's pace. Deferred to RFC 0017.
6. **Proving the NVFP4 checkpoint.** It would need a new number scheme in the DSL and in Lean. Out of scope.
7. **Waiting for Nemotron 4 Ultra.** It has no weights and no date [web]. Watched in RFC 0017.

## Risks and open questions

1. **The Mamba lifts are harder than estimated** (SPEC R1): B2's re-proof touches more lemmas than found, or B3's re-tiled kernel does not fit its shared memory. *Action:* RFC 0005's two-week spike before M2's estimate is committed.
2. **The checkpoint revision moves.** NVIDIA updated it on 2026-08-24 [hf]. *Action:* pin by commit (done). The shard hashes in `configs/ultra-checkpoint.sha256` (RFC 0004) refuse other bytes.
3. **"Ultra-shaped" is not the same as "Ultra".** A proof shows nearness to *committed* weights. Someone trusted must vouch that they are NVIDIA's release [up] `upstream:ARCHITECTURE.md:23`. *Action:* RFC 0011 names the voucher.
4. **License compatibility of publishing Ultra-derived artefacts** (commitments, fitted gains) under OpenMDW-1.1. *Action:* RFC 0002 review.
5. **Instruct or Base.** Clients ask a chat model, but the score's calibration may differ between the two. *Action:* RFC 0013 measures on the pinned instruct checkpoint only.

## References

- [docs/SPEC.md](../docs/SPEC.md) §§1, 3, 4, 5
- [research/01-model-selection.md](../docs/research/01-model-selection.md), [research/02-flashprove-system-map.md](../docs/research/02-flashprove-system-map.md)
- Upstream: `README.md`, `ARCHITECTURE.md`, `spec/COMPILER.md`, `spec/MIXED.md`, `spec/MODELS.md`, `spec/TAKEN.md`, `guide/performance.md`, `THIRD_PARTY.md`
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16>
