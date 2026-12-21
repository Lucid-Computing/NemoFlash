---
rfc: 0007
title: Depth beyond 48 layers
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0004]
supersedes: []
milestone: M1
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0007: Depth beyond 48 layers

## Summary

Ultra's 108 blocks make **60** FlashProve layers [ours: `tools/nemotron_params.py`]:
- 12 `*E` (attention + MoE);
- 12 `M` (a lone Mamba);
- 36 `ME` (Mamba + MoE).

The bf16 hybrid shape refuses more than 48 (blocker B1). The cap is a Python refusal and the size of the listed shape. It is not a Lean bound: Lean's walk allows 96, in a check that no theorem reads [up: `functions/hybrid/takes.py:33`, `lean/KL/DslWalkFloats.lean:101`, `lean/KL/Walk.lean:34-35`; the Motivation quotes each].

This RFC:
- lifts the Python cap to 64 [ours: `fork/patches/0008`];
- shows that a public Ultra text has **no** tenant bits;
- checks every depth-proportional envelope at 60 layers: frame words, files, matrices, proof size, the planner, audit and Lean's keep;
- defines the tests that make "deeper than ever run" safe to claim.

It is M1 work because it needs no Lean re-proof, and the first full-depth runs (M1 calibration, [RFC 0008](0008-numerics-calibration.md)) need it.

## Motivation

All `[up]` at the pin:

- `yield c["layers"] <= 48, offered("layers: a depth", c["layers"], "up to 48", "beside Mamba2 or latent")` (`functions/hybrid/takes.py:33`).
- The listed shape: `WIDE = exact.WIDE | {"idle": True, "tenants": True, "layers": 48, …}` (`functions/hybrid/rules.py:23-38`).
- The documented limit: "where either is named: depth to 48" (`spec/TAKEN.md:42`).
- The run evidence: every hybrid key that has run is at most 48 deep. Four `tests/unseen` texts went "from text to verdict at full security … all on made-up weights" (`spec/TAKEN.md:46`), and hidden-bf16 lists `private depth <= 48` (`examples/hidden-bf16.model`).
- Lean: `(Z.layers ≤ if F.long then 51 else 96, "layers", "at most 96, and 51 with rounded_scores")` sits in `cards` (`lean/KL/DslWalkFloats.lean:101`). `carded` runs it, under the docstring "What planner and cards take beyond that. No theorem reads it." (`lean/KL/Walk.lean:34-35`).
- For contrast, the exact route takes `layers=("layers: a depth", 1, 2, 96)` (`functions/exact/takes.py:13`). Its test row admits 64 and refuses 65: `("framed", "depth <= 3", "depth <= 64", "depth <= 65", "layers")` (`tests/takes.py:164`).

So 48 is the depth that has run beside Mamba-2 and latent experts, not a depth anything has proved impossible [up: the lines above].

## Goals / Non-goals

**Goals.**
1. The bf16 hybrid route admits up to 64 layers beside Mamba-2 or latent experts.
2. Every depth-proportional limit has a stated value at 60 layers, measured where possible.
3. A 60-layer toy runs from text to verdict before any full-size run.

**Non-goals.**
- Depth > 64. Nothing we target needs it: Ultra makes 60 layers [ours: `tools/nemotron_params.py`].
- 96 in Lean is left as is [up: `lean/KL/DslWalkFloats.lean:101`].
- `rounded_scores`, whose Lean cap is 51 [up: `lean/KL/DslWalkFloats.lean:101`]; phase 1 uses `exact_scores` ≤ 8K ([SPEC §6.5](../docs/SPEC.md#65-specs-and-keys-rfc-0010); bf16 context to 8,192 [up: `spec/TAKEN.md:37`]).
- Memory per layer ([RFC 0009](0009-prover-memory-plan.md)).

## Design

### 1. The cap

| File:line [up] | Today | Proposed |
|---|---|---|
| `functions/hybrid/takes.py:33` | `c["layers"] <= 48`, "up to 48" | `c["layers"] <= 64`, "up to 64" |
| `functions/hybrid/rules.py` | `WIDE` `"layers": 48` | `ULTRA_WIDE` `"layers": 64` (new shape, [SPEC §6.3](../docs/SPEC.md#63-widening-the-bf16-hybrid-shape-rfcs-0005-0006-0007)); `WIDE` unchanged |
| `spec/TAKEN.md:42` | "depth to 48" | "depth to 64" (fork's copy) |
| `lean/KL/DslWalkFloats.lean:101` | ≤ 96 | unchanged |

We pick 64 rather than 60 for two reasons. Lean already admits it [up: `lean/KL/DslWalkFloats.lean:101`], and power-of-two depths keep the planner's per-layer arrays aligned. That second reason is an expectation [est]; the planner dry run checks it.

### 2. Tenant bits and houses at 60 layers

`spec/MIXED.md` §2 says: "A layer has two bits s among the weights, for its mixer and its half. **A bit counts only where the layer has both kinds of its pair.** Elsewhere nothing reads it and tables are as any, and a shape without such a layer has no bits" [up: `spec/MIXED.md:17`]. Houses gather only tenants of one bit (`:19`).

[SPEC §6.5](../docs/SPEC.md#65-specs-and-keys-rfc-0010) fixes the phase-1 spec `ultra-bf16`: a public-architecture text, a class of one, offering in each layer only the kinds Ultra has there.
- No layer offers both attention and Mamba-2 as its mixer.
- No layer offers both gated and squared halves.

So **the key has no tenant bits and no houses**, at any depth.

The shape records the kinds instead: "else the line-up ends in 'kinds N' and a sum for each layer (Mamba 1, attention 2, gated 4, squared 8)" [up: `spec/MIXED.md:10`]. For Ultra that is 60 sums: `ME` = 9, `*E` = 10, `M` = 1. That is 60 small public numbers in the line-up, which is negligible.

The `ULTRA_WIDE` shape still inherits `"tenants": True` from `WIDE` [up: `functions/hybrid/rules.py:23-38`; ours: `ULTRA_WIDE = WIDE | {…}` in `fork/patches/0015` does not override it]. It doesn't matter for this text, but keeping it allows a future private-architecture text, as in hidden-bf16. A private text would carry up to 2 × 64 = 128 bits, two a layer [up: `spec/MIXED.md:17`]; that is out of scope.

### 3. Depth-proportional envelopes

| Envelope [up] | Limit | At 60 layers | Status |
|---|---|---|---|
| Weights a layer (`spec/TAKEN.md:48`, `functions/exact/takes.py:19`) | 26,095,796,224 | 11.36 B (an `ME` layer at the bounds) [ours] | ok |
| Weights in all layers (`functions/exact/takes.py:45`, `51 * LAYER`) | 1,330.9 B | 549.3 B backbone [ours] | ok |
| Weights a layer of the **shape** (`DslWalkFloats.lean:105`) | 27,000,000,000 | 26.3 B if `ULTRA_WIDE` keeps `WIDE`'s gated sizes; less if shrunk ([research/03 §5](../docs/research/03-limits-and-gaps.md#5-envelope-checks-of-the-shape-not-bounds-ultra-breaks)) | ok; shrink in [RFC 0010](0010-ultra-specs-and-keys.md) |
| Files a spec (`statement/spec.py:17`, `FILES = 56`) | 56 | files named by the **text** (`file(…)` lines), not by layer. bf16 texts name none [up: `examples/hidden-bf16.model`] | ok, independent of depth |
| Stage matrices (`spec/TAKEN.md:44`) | 2^26 cells a matrix | matrices are per stage, at sizes from `spec/MATRIX.md`'s closed list. A deeper key has more stages, not larger matrices [est] | ok; confirmed by planner dry run |
| Frame words (`spec/TAKEN.md:44`, counted by `host.py`) | 2^26 words | class frames scale words linearly: `words * max(layers, USUAL_DEPTH) // USUAL_DEPTH`, `USUAL_DEPTH = 48` [up: `functions/menu/host.py:22,114`]. If the bf16 frame scales alike: ×1.25 | **measure** |
| Batch proof (`spec/TAKEN.md:44`; `spec/LIMITS.md:72`, `run/kit.py`) | ≤ 64 MiB, warned over 25 MB | hidden-bf16 at 8K: 24.4 MB at ≤ 48 layers [up: `README.md` spec table]. Linear in depth as an upper bound: 24.4 × 60 / 48 = 30.5 MB [est] | ok with margin; **measure** |
| Keep in Lean (`lean/RUNS.md:116`) | — | hidden-bf16: `klv keep` 1,710 s / 52 GiB, klq 3,401 s / 79 GiB. ×1.25 by depth gives about 2,140 s / 65 GiB and 4,250 s / 99 GiB, before any width effect [est] | **measure** (RFC 0011) |
| Security bits reported by keep (`lean/RUNS.md:48,116`) | hidden-bf16 reports `120.22 120.19 107.00 100.29` | more constraints add a little to the ε terms. log₂(1.25) ≈ 0.3 bits if linear [est] | **measure**; floor set in RFC 0010 |
| Planning (`run/README.md:27-30`) | hidden-bf16: 55 min, 110 GB | 1.5–2.5 h, 150–300 GB [SPEC §6.5, est] | **measure** |

None of these blocks 60 layers by arithmetic [est: from the rows above, each tagged]. Four of them are measured by the planner dry run and the 60-layer toy (Test plan, items 2–4) before any full-size run.

### 4. What depth changes in code paths

- **The planner** (`plan/`) lays stages per layer. `run/setup.py` `probed()` counts layers from `header(setup)["config"]["layers"]` for hybrid keys [up: `run/setup.py:223`]. [RFC 0004](0004-checkpoint-ingestion-and-source-text.md) normalises the config it falls back on.
- **Frame stacking.** The bf16 text gives its layers as one list. Upstream tests a hybrid text whose layer line offers stacks [up: `tests/takes.py:169,173,174`: "stacks", "one stack", "one written depth"]. Ultra's public text has a single written depth (60) and no `depth *` stack, the form of the `examples/nemotron.model` layer line.
- **Audit and index.** "index still refuses what audit or Lean's check doesn't pass" [up: `spec/TAKEN.md:44`]. Both run on keys; neither has a depth constant we found. Test item 3 exercises both at 60 layers.
- **Converter.** It splits layers across GPUs as `layers * i // gpus` [up: `run/convert.py:198`]. 60 over 8 cards gives 7 or 8 a card, with no constraint.

## Soundness, hiding and trust impact

**None to Lean's theorems or the protocol.** Depth is a parameter of definitions that are generic in `Z.layers`. The only Lean depth bound sits in `cards`, which no theorem reads, and it is unchanged.

The soundness error of a key depends on its constraint count. `klv keep` recomputes it for each key, and RFC 0010 accepts or refuses the key on that number.

**Hiding:** depth is public in a public-architecture text.

**Trust:** what changes is evidence, not proof. Lean-kept keys past 48 layers beside Mamba-2 have never existed. We are the first to run them and must publish the run records ([RFC 0016](0016-operations-and-provenance.md)).

## Resource impact

At equal width, depth scales per-key cost about linearly [est]:

- planning, keep and klq: ×1.25 over a 48-layer key;
- proof size: at most ×1.25, probably less;
- prover time a token: ×1.25 in layers.

Ultra's widths dominate the totals: d_model 2×, experts 3.8× per token. [RFC 0009](0009-prover-memory-plan.md) and [RFC 0015](0015-performance-targets.md) own those numbers.

## Test and acceptance plan

1. **`tests/takes.py`, both sides,** on the bf16 text `tests/unseen/mixed.model`, against `ULTRA_WIDE`:
   - `("mixed", "depth <= 4", "depth <= 64", "depth <= 65", "layers")` [form of `tests/takes.py:229`];
   - the same row under `WIDE` still refuses 49.
2. **Planner dry run** for a 60-layer `ULTRA_WIDE` key. It records stage count, largest matrix, frame words and planning time and RAM, and passes if every value is within the §3 limits.
3. **60-layer toy.** A made-up checkpoint with Ultra's 60-layer pattern at toy widths (d_model 256, Mamba 8 heads in 2 groups, 8 experts, latent 128) goes through `make toy` and is kept by `klv keep`. A batch is proved, `klv` and `fv` verify it, a changed reply is refused, and audit and index pass. The run records proof size and keep's bits.
4. **Width × depth** (after RFCs 0005 and 0006): the same pattern at Ultra's widths with made-up weights on 8×H200. Proof size must be ≤ 64 MiB, upstream's refusal [up: `spec/TAKEN.md:44`].
5. **Regression:** upstream's 48-layer hidden-bf16 keys [up: `examples/hidden-bf16.model:15`] still verify on the fork. The new shape must not change `WIDE`.

**Done when** 1–3 pass at M1, and 4 and 5 at M2, with logs.

**Status (2026-12-21).** §1's Python cap is written as series 3 of the queue (`fork/patches/0008`, `[rfc0007 1/1]`): `functions/hybrid/takes.py:33` to 64, `spec/TAKEN.md:42`, and item 1's pair in `tests/takes.py` (64 taken, 65 refused) [ours: `fork/patches/0008`]. On 2026-12-20 upstream's `tests/takes.py` ended ok on the whole queue, on CPU as an unprivileged account [ours: the fork's `NEMOFLASH.md`, open items; no RFC 0016 manifest]. No frame past 48 layers has run, so items 2 to 5 are not run. Two departures from §1, found in writing it:
- `ULTRA_WIDE` is not in series 3. Its 256 Mamba heads are refused by `functions/hybrid/scan.py:43` [up] until RFC 0005 lands, so it comes with RFC 0006's series (`fork/patches/0015`).
- Item 1's second line cannot hold as written. `takes.py` bounds each text by the text's own shape (`takes.frame(model)` is `model["shape"]` [up: `functions/exact/takes.py:28-29`]), not by the planner shape `WIDE`. Once §1 lifts the cap, every hybrid text may have up to 64 layers; hidden-bf16 stays at 48 through its own text's `private depth <= 48` [up: `examples/hidden-bf16.model:15`]. Item 5's regression covers what that line meant.

## Alternatives considered

1. **Merge two Ultra blocks into fewer FlashProve layers** (`M` + `ME` → one layer). Both mixers in a layer read the same normed input [up: `spec/MIXED.md:8`], and two sequential blocks don't. Rejected ([research/03 §4](../docs/research/03-limits-and-gaps.md#4-splitting-tricks-and-why-they-were-rejected)).
2. **Raise to 96 to match Lean** [up: `lean/KL/DslWalkFloats.lean:101`]. It is untested territory with no target model. Rejected for phase 1.
3. **Prove Ultra as two half-depth keys chained by the stream.** There is no protocol support for chaining. Rejected.

## Risks and open questions

1. **R1. A planner array or word layout sized for ≤ 48 layers.** *Action:* test item 2 before any GPU time.
2. **R2. Frame words over 2^26** if the bf16 frame scales faster than linearly. *Action:* test item 2. Mitigation: `--padding skip`, as hybrid already uses [up: `run/setup.py:90`].
3. **R3. Keep time and RAM at Ultra width × 60 layers** exceed the host's budget. *Action:* RFC 0011 measures; [RFC 0003](0003-hardware-platform.md) sizes the host at 4 TB.
4. **R4. Bits drop below the floor RFC 0010 sets.** *Action:* read keep's bits on the toy (test item 3) and on Ultra's key.

## Implementation status

Written; its `tests/takes.py` pair ends ok on CPU; no frame past 48 layers has run. Series 3, `[rfc0007 1/1]`, lifts Python's depth cap to 64; `ULTRA_WIDE` came with series 5, as §1 now requires. `python3 tools/fork.py check` replays the queue on the pin: 23 commits on c0b9013294, 0 problem(s) [ours]. The planner dry run (#24) and `mu-60` (#25) are not run.

## References

- [research/03-limits-and-gaps.md §3.1, §5](../docs/research/03-limits-and-gaps.md), [SPEC §5.2, §6.3, §6.5](../docs/SPEC.md)
- upstream: `functions/hybrid/takes.py:33`, `rules.py:23-38`; `functions/exact/takes.py:12-19,45`; `spec/TAKEN.md:42-50`, `spec/MIXED.md:8-19`, `spec/LIMITS.md:72`; `lean/KL/DslWalkFloats.lean:99-105`, `Walk.lean:33-38`; `lean/RUNS.md:48,116`; `statement/spec.py:17`; `functions/menu/host.py:22,114`; `run/setup.py:90,223`; `run/convert.py:195-200`; `tests/takes.py:164,169-176,229`; `examples/hidden-bf16.model`
