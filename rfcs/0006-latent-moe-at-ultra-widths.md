---
rfc: 0006
title: Latent MoE at Ultra widths
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0002, 0004]
supersedes: []
milestone: M2
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0006: Latent MoE at Ultra widths

## Summary

Ultra's latent MoE has these sizes [ours: `tools/nemotron_params.py`]:

| | Ultra | Super |
|---|---|---|
| experts | 512 | 512 |
| top-k | 22 | 22 |
| latent | 2048 | 1024 |
| expert hidden | 5120 | 2688 |
| shared hidden | 10240 | 5376 |

Two of FlashProve's bf16 bounds refuse it.
- **B4:** shared hidden ≤ 2^13 = 8192.
- **B5:** experts × max(hidden, latent) ≤ 2^21. Equivalently, an eighth of the experts times hidden ≤ 2^18, which is one card's expert rows.

A third size, latent 2048, is exactly the Lean maximum 2^11. It is allowed, but has never run.

This RFC proposes:
- **B4:** raise `Experts.ok`'s shared bound to 2^14. That is one Lean definition and a `norm_num` re-check. The only theorem that reads it has about 40 bits of slack.
- **B5:** raise the per-card expert-row bound from 2^18 to 2^19, in Python and in Lean's `cards`, which no theorem reads. A spike first finds the planner or kernel structure behind 2^18. If that structure cannot grow, the experts of one card are tiled into two tables.
- **Latent 2048:** no change, plus a toy at that size.

## Motivation

All `[up]` at the pin. [research/03 §3.4–3.5](../docs/research/03-limits-and-gaps.md#34-b4-shared-hidden-10240-against-213) quotes each line in full.

| Bound | Where | Level |
|---|---|---|
| `… 0 < E.shared ∧ E.shared ≤ 2 ^ 13 ∧ E.shared % 32 = 0` in `Experts.ok` | `lean/KL/MixExperts.lean:14` | lean, read by theorems (`DslWalkFloats.lean:97`, in `limits`) |
| `max(c["picked"], c["shared"]) <= 2**13` | `functions/hybrid/experts.py:37` | python assert |
| `shared=("MoE.shared.hidden", 128, 128, 8192)` | `functions/hybrid/takes.py:14` | python refusal |
| `c["pool"] * n <= 2**21`, n = max(picked, latent) | `takes.py:32` | python refusal |
| `S.pool / 8 * S.picked ≤ 2 ^ 18` | `lean/KL/DslWalkFloats.lean:110`, in `cards` | lean, no theorem reads it (`Walk.lean:34`) |
| "experts / 8 x max(hidden, latent) <= 2^18" | `spec/TAKEN.md:42` | documented |
| `latent <= 2**11`; `E.latent ≤ 2 ^ 11` | `experts.py:37`; `MixExperts.lean:14` | at the edge for Ultra |

Values at Ultra: pool·max = 512 × 5120 = 2,621,440 against 2,097,152. pool/8 × picked = 327,680 against 262,144.

## Goals / Non-goals

**Goals.**
1. The bf16 hybrid shape proves latent MoE with shared ≤ 16384, latent ≤ 2048, picked ≤ 8192, and per-card rows pool/8 × max(picked, latent) ≤ 2^19.
2. Lean is re-proved: no `sorry`, no new axioms.
3. Ultra's expert tables are tiled across 8 cards, with the HBM and host arithmetic given.

**Non-goals.**
- picked > 2^13. That bound is tight in a theorem, below.
- pool > 1024 or top-k > 32. These are `POOL_BITS, PICKS = 10, 32` [up: `experts_format.py:195`]; Ultra is within them.
- The int route's latent 1024 (`NemBase.lean:26`; [RFC 0017](0017-beyond-phase-one.md)).
- Router numerics ([RFC 0008](0008-numerics-calibration.md)).

## Design

### 1. B4: shared ≤ 2^14

**Every place where 2^13 or 8192 constrains `shared`** (searched `lean/KL`, `functions/hybrid`, `statement`):

| Site [up] | Role | Change |
|---|---|---|
| `MixExperts.lean:14` `E.shared ≤ 2 ^ 13` | definition | `E.shared ≤ 2 ^ 14` |
| `MixExpertsTotal.lean:163` `total.size`, via `ok.2.2.2.2.1` | the **only** theorem use | `norm_num` re-closes (below) |
| `MixExperts.lean:46-47` `fellow : Var := ⟨E.shared - 1, 146⟩`, `band : Var := ⟨E.shared / 32 - 1, 146⟩` | variable tops: 16383 and 511 at the new bound | none expected; check every table indexed by them |
| `DslWalkFloats.lean:97` message "hidden to 8192" | walk text | "hidden to 8192, shared to 16384" |
| `experts.py:37` `max(c["picked"], c["shared"]) <= 2**13` | assert | `c["picked"] <= 2**13 and c["shared"] <= 2**14` |
| `takes.py:14` `(…, 128, 128, 8192)` | refusal | `(…, 128, 128, 16384)` |
| `EvalBoundsHybrid.lean:78` `E.shared_hidden ∈ Icc 1 8192` | **int route** semantics | unchanged (phase 2) |

`experts_format.py:110,135` contain `8192` as a sigmoid grid unit, which is unrelated. `Squared(NORMED_GRID, NORMED_TOP, 3)` (`:207`) is a value format, not a size. So nothing named `NORMED_TOP` needs re-proving; [SPEC §6.3](../docs/SPEC.md#63-widening-the-bf16-hybrid-shape-rfcs-0005-0006-0007) names only `Experts.ok`.

**Why the re-proof is arithmetic only.** `total.size` must show `|P.update w X t d| ≤ 2 ^ 272` [up: `MixPart.lean:52`]. The update is the routed latent sum plus `lift × (shared sum)` [up: `MixExperts.lean:33`]:

- latent term ≤ latent · 2^128 · 2^128 ≤ 2^11 · 2^256 = **2^267**;
- shared term ≤ |lift| · shared · |square| · |short| ≤ 2^56 · 2^13 · 2^30 · 2^128 = **2^227**. Here `|lift| ≤ 2^56` comes from `Fit` (`MixExperts.lean:35-36`), `square_le : |square y| ≤ 2 ^ 30` from `MixExpertsTotal.lean:11`, and `Short` means |x| ≤ 2^128.

At 2^14 the shared term is 2^228. The sum is 2^267 + 2^228 < 2^268 ≤ 2^272, so `(by norm_num)` still closes [est: our reading of the proof term]. Shared could in principle reach about 2^57 before this bound binds. We stop at 2^14: it is the smallest change that covers Ultra, and the Python axis `S = axes(s1=shared // 128, s2=2, s3=2, s4=32)` (`experts.py:42`) takes s1 = 80 at 10240 and 128 at 16384.

**Contrast with `picked`.** `picked ≤ 2^13` is used in `fits _ (n := 251)` (`MixExpertsTotal.lean:115`), whose product 2^5 · 2^75 · 2^13 · 2^30 · 2^128 = 2^251 is exactly the budget [est]. Raising `picked` would need a new budget. Ultra's 5120 doesn't need it.

### 2. B5: per-card expert rows

**What the bound counts.** With 8 cards, the expert stack is laid out as `self.P = axes(keeper=c["cards"], member=c["pool"] // c["cards"])` [up: `experts.py:40`]. One card holds pool / 8 = 64 experts.

The Lean form `S.pool / 8 * S.picked ≤ 2 ^ 18` [up: `DslWalkFloats.lean:110`] and the dense form `2**18 // max(n, d) * 8` [up: `functions/exact/takes.py:47`] both bound **the rows of experts held on one card**. Ultra has 64 × 5120 = 327,680; Super has 172,032.

**Its origin is not yet located.** Candidates: the planner's `SMALL = 2**21  # entries on a card` [up: `plan/advice.py:16`], used for "lasting" small matrices (`:270,287`); a row index in a stage word; or a run length. The spike (below) finds it.

**Plan A: widen to 2^19.**
- `takes.py:32` becomes `c["pool"] * n <= 2**22`.
- `DslWalkFloats.lean:110` becomes `S.pool / 8 * S.picked ≤ 2 ^ 19`.
- Neither is read by a theorem, so there is no re-proof.
- The structure that the spike names is widened to match.

**Plan B: two tables a card.** If that structure cannot grow (for example, a protocol word with an 18-bit row index), split each card's 64 experts into two tables of 32:
- `axes(keeper=cards, half=2, member=pool // cards // 2)`;
- 32 × 5120 = 163,840 ≤ 2^18 rows a table;
- the checks become per table: `pool / 16 * picked ≤ 2^18`.

This changes the frame's matrix names and the pick gather (`gathered`). It adds a sum-check instance a layer. It touches no Lean theorem, but it does change constraint layout, so [RFC 0010](0010-ultra-specs-and-keys.md) keys are new either way.

**Per-card table sizes** [ours, from config]:

| | Ultra | Super |
|---|---|---|
| experts a card | 64 | 64 |
| up (latent → hidden) a card | 64 × 5120 × 2048 = 671,088,640 | 176,160,768 |
| down a card | 671,088,640 | 176,160,768 |
| bf16 bytes a card a layer | 2.68 GB | 0.70 GB |
| over 48 MoE layers | 128.8 GB a card | 33.8 GB a card |

128.8 GB a card does not fit beside activations in 141 GB. Expert weights are therefore streamed by layer from host memory. That plan is [RFC 0009](0009-prover-memory-plan.md)'s; this RFC gives it the sizes.

### 3. Latent 2048 at the Lean edge

`E.latent ≤ 2 ^ 11` (`MixExperts.lean:14`), `c["latent"] <= 2**11` (`experts.py:37`) and `latent=(…, 128, 128, 2048)` (`takes.py:12`) are all inclusive, so Ultra is admitted with **no change**.

The 2^267 latent term in `total.size` above, and the `_ < (2 : ℚ) ^ (267 : ℕ)` step in `MixExpertsTotal.lean:111`, were proved for every latent ≤ 2^11, so 2048 is covered.

The variable `entry : Var := ⟨E.latent - 1, 144⟩` reaches 2047, and the latent axes `l1 = latent // 128 = 16, l2 = 2, l3 = 2, l4 = 32` (`experts.py:41`) take it.

What is missing is a run. Every recorded hybrid run used latent 1024 [up: `functions/hybrid/rules.py` `WIDE` `"latent": 1024`; `examples/hidden-bf16.model` `latent = 1024`]. The acceptance plan adds one.

### 4. Accumulation lengths

The inner products whose lengths grow at Ultra [ours]:

| Product | Length (Ultra / Super) | Bound that covers it |
|---|---|---|
| `latent_in` (d → latent) | 8192 / 4096 | d < 2^14 [up: `DslWalkFloats.lean:85`] |
| expert up (latent → hidden) | 2048 / 1024 | latent ≤ 2^11 |
| expert down (hidden → latent) | 5120 / 2688 | picked ≤ 2^13 (tight budget 2^251) |
| `latent_out` (latent → d) | 2048 / 1024 | latent ≤ 2^11 (2^267 term) |
| shared up (d → shared) | 8192 / 4096 | d < 2^14 |
| shared down (shared → d) | **10240** / 5376 | shared ≤ 2^14 after §1 (2^228 term) |
| router (d → pool) | 8192 / 4096 | d < 2^14 |

Lean bounds each sum exactly through these lemmas. The GPU computes them exactly in residues. There is no rounding to accumulate: bf16 rounding happens only where the function says so. Where the shared sum's growth could show is in the floors and clamps of relu² (`min_step_bits 20, clamp_bits 15` [up: `DslWalkFloats.lean:50`]). Those are values, not sizes, and [RFC 0008](0008-numerics-calibration.md) measures them on Ultra's activations.

## Soundness, hiding and trust impact

**B4 changes a Lean predicate that theorems read** (`Experts.ok`). The ROM soundness bound is kept by re-proving `MixExpertsTotal.total` and rebuilding everything that includes `ok`. No protocol message changes.

**B5 changes only checks that no theorem reads**, and Python. Plan B also changes constraint layout. Lean's theorems are generic over layout, so they cover it, but the keys differ.

**Hiding:** the shape's sizes are public; nothing new is revealed.

**Trust:** as for [RFC 0005](0005-mamba2-wide-heads.md). Clients build our Lean, or trust our list ([RFC 0011](0011-lean-keep-listing-and-trust.md)).

## Resource impact

- **HBM.** Expert weights are 2.68 GB a card a layer (§2), about 3.8× Super's. The shared expert is 2 × 10240 × 8192 = 168 M params = 0.34 GB a layer, replicated or split as the frame lays it. The latent projections are 2 × 2048 × 8192 = 34 M params = 0.07 GB a layer.
- **Host.** All routed experts take 515.4 B params = 1.03 TB in bf16 [ours]. The memory plan is [SPEC §5.3](../docs/SPEC.md#53-envelope-constraints-ultra-exceeds-up-est) and RFC 0009.
- **Lean.** Rebuild cost is about as today.
- **Prover time.** Expert work a token scales with top-k × hidden × latent: 22 × 5120 × 2048 against 22 × 2688 × 1024, so 3.8× Super's [est]. [RFC 0015](0015-performance-targets.md) measures it.

## Test and acceptance plan

1. **`tests/takes.py`, both sides**, on the bf16 text `tests/unseen/mixed.model` (shared `hidden = private <= 1152`, experts `<= 128`, expert hidden `<= 640`), in upstream's row form [up: `tests/takes.py:223-231`], against the `ULTRA_WIDE` shape:
   - `("mixed", "hidden = private <= 1152", "hidden = private <= 10240", "hidden = private <= 16512", "hidden")`: 10240 accepted, 16512 refused.
   - `("mixed", r"(?s)<= 128,(.*)<= 640", r"<= 512,\1<= 5120", r"<= 1024,\1<= 5120", "experts")`: 512 × 5120 = 2^21.32 accepted under 2^22, and 1024 × 5120 refused. This is upstream's row 226 moved up one power of two.
2. **Lean.** `example : Experts.ok ⟨512, 22, 2048, 5120, 10240⟩ := by decide`, with fields `(pool chosen latent picked shared)` [up: `MixExperts.lean:10-11`]. Also `example : ¬ Experts.ok ⟨512, 22, 2048, 5120, 16416⟩ := by decide`. `lean/tools/check.sh` passes.
3. **Kernel and frame references.** The hybrid reference tests (`tests/reference_hybrid.py`, `tests/hybrid_shapes.py` [up]) run at `pool 512, chosen 22, latent 2048, picked 5120, shared 10240`. Their outputs must match `reference/bf16_mixed.py` exactly.
4. **Toy at Ultra's MoE widths.** A made-up 2-layer `M E` checkpoint (d_model 8192, Ultra's MoE sizes) goes through `make toy`, is kept by Lean and verified by `klv`. A changed reply is refused.
5. **The B5 spike's finding is written down.** Either Plan A's structure is widened, with its test, or Plan B is implemented and test 4 passes under it.

**Done when** 1–5 pass on the fork, with logs in the M2 run record.

### Spike (B5, 1 week, run in parallel with RFC 0005's)

| Days | Work | Exit |
|---|---|---|
| 1–2 | Trace `takes.py:32` / `DslWalkFloats.lean:110` to their consumer: grep `2**18`, `2**21` and `<< 18` in `plan/`, `functions/hybrid/`, `prover/`; read `spec/MATRIX.md` for row and page limits | the named structure, with file:line |
| 3–4 | Run a planner dry run on `ULTRA_WIDE` sizes without GPUs, if the planner runs dry | its first refusal |
| 5 | Choose Plan A or B; estimate | decision recorded here |

## Alternatives considered

1. **Two shared experts of 5120.** The shape has one squared shared slot and one `lift` (`MixExperts.lean:33`). Rejected ([research/03 §4](../docs/research/03-limits-and-gaps.md#4-splitting-tricks-and-why-they-were-rejected)).
2. **Raise shared to 2^15 or more now.** The slack allows it, but no model we target needs it. Smaller bounds make smaller variable tops. Rejected for phase 1.
3. **16 cards (two hosts).** This halves the rows a card, but upstream fixes exactly 8 cards on one host [up: `prover/machine.h:30`]. Out of scope ([RFC 0017](0017-beyond-phase-one.md)).

## Risks and open questions

1. **R1. B5's structure is a protocol word.** Plan B costs constraint layout and one more sum-check a layer. *Action:* spike.
2. **R2. A table indexed by `fellow` or `band` has a fixed size** that 16383 or 511 exceeds. *Action:* grep `146` (their tag) across `lean/KL` and `functions/hybrid`, and build.
3. **R3. Latent 2048 shows a GPU-side bug** unseen at 1024. *Action:* test 3 at full widths before any full-size run.
4. **R4. Ultra's shared-expert activations** hit relu²'s clamp (2^15) more often than Super's. *Action:* [RFC 0008](0008-numerics-calibration.md) measures this.

## Implementation status

Written; built, not run. Series 5 is `[rfc0006 1/4]` to `[rfc0006 4/4]` in `fork/patches/`; `python3 tools/fork.py check` replays the queue on the pin: 23 commits on c0b9013294, 0 problem(s) [ours]. The B5 spike is in [docs/research/06-b5-spike.md](../docs/research/06-b5-spike.md).
- 1/4: `Experts.ok`'s shared bound to `2 ^ 14`, with two `decide +kernel` examples at Ultra's sizes. `total.size`'s closing goal keeps its shape (2^267 + 2^228 ≤ 2^272). It builds: the whole of `lean/` builds with series 4 and 5, with exit code 0 and no `sorry`; the axioms walk passes; `leanchecker` replays all 3,428 modules, `KL.MixExperts` and its examples among them [ours, 2026-12-21; a 4-core, 15 GB cloud container, not P2; no RFC 0016 manifest]. [RFC 0005](0005-mamba2-wide-heads.md)'s implementation status has the run; each step of `check.sh` passed by hand, and `check.sh` itself has not run (it needs 16 GB).
- 2/4, 3/4: Python's shared bound to 16384; B5 by Plan A, 2^19 rows a card (`takes.py` pool·max ≤ 2^22, the cards line ≤ 2^19). The spike read the planner and kernels and found no fixed-size structure behind 2^18; Plan A stays provisional until RFC 0007's planner dry run and test 4.
- 4/4: `ULTRA_WIDE` beside `WIDE`. It keeps `WIDE`'s gated half, which in 64 layers gives about 2.40e12 weights against `51*LAYER` = 1.33e12 [ours, arithmetic; `functions/exact/takes.py:45`]; RFC 0010 shrinks it.
- The soundness review also found prover thresholds exactly at 2^19: `prover/gram.cu:19`, `product.cu:30`, `sumcheck.cu:773`, `foldrows.cu:17` and `varying.cu:55` [up]. Each chooses a path, and none refuses. They are added to the spike note. Rows past 2^18 a card are untested ground until a toy steps past them.
- `tests/lean_sums.sh` fails from series 4 on, by design: `run/lean.sums` is a listed-key file and names upstream's Lean sum. `NEMOFLASH.md` lists this as an open item.
- Found while implementing: the 2^267 step is at `MixExpertsTotal.lean:111` (fixed above); upstream's edge row in `tests/takes.py` (1024×2176 refused) is taken under 2^22 and moves to 1024×4096 / 1024×4224.

## References

- [research/03-limits-and-gaps.md §3.4–3.5, §4](../docs/research/03-limits-and-gaps.md), [SPEC §5.2, §6.3](../docs/SPEC.md)
- upstream: `lean/KL/MixExperts.lean:12-48`, `MixExpertsTotal.lean:11,110-165`, `MixPart.lean:48-58`, `DslWalkFloats.lean:50,56-58,85,97,104-110`, `Walk.lean:33-38`, `EvalBoundsHybrid.lean:78`; `functions/hybrid/experts.py:27-60,166`, `experts_format.py:195-210`, `takes.py:8-35`, `rules.py:23-38`, `rank.cu:148`; `functions/exact/takes.py:19-47`; `plan/advice.py:16,270,287`; `spec/TAKEN.md:42`; `prover/machine.h:30`
