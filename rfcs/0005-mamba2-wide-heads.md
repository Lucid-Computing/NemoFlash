---
rfc: 0005
title: Mamba-2 at 256 heads and 32 heads a group
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0002, 0004]
supersedes: []
milestone: M2
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0005: Mamba-2 at 256 heads and 32 heads a group

## Summary

Ultra's Mamba-2 blocks have 256 heads of 64 channels (d_inner 16384) in 8 groups of 32 heads [hf; ours: `tools/nemotron_params.py`]. FlashProve's bf16 hybrid shape refuses all three sizes. This RFC lifts the bounds behind blockers B2 and B3 of [SPEC §5.2](../docs/SPEC.md#52-bounds-ultra-exceeds-on-the-bf16-hybrid-route-up-ours).

Reading upstream at the pin places the work as follows:

- **B2 is one bound**, d_inner = heads × 64 < 2^14, checked in Python (`takes.py:15`, `scan.py:43`) and in Lean (`Scan.ok`, `wide`) [up: `functions/hybrid/takes.py:15`, `functions/hybrid/scan.py:43`, `lean/KL/MixScanRules.lean:22`, `lean/KL/MixScanTop.lean:15`]. Lean's theorems need only d_inner ≤ 2^14 and members < 256. The proposed predicate is `heads ≤ 256 ∧ members < 256`. That is one definition plus the re-proof of two lemmas, and the rest of `MixScan*` should rebuild unchanged.
- **B3 (16 a group) is not a proof bound.** It is the tiling of one CUDA kernel (`addStates` in `scan_folds.cu`) and two acceptance checks. One check is Python. The other is a Lean predicate in `cards`, of which upstream says "No theorem reads it" [up: `functions/hybrid/scan.py:46`, `lean/KL/Walk.lean:34`].

A 2-week spike settles both before M2's estimate is committed.

## Motivation

From [research/03 §3.2–3.3](../docs/research/03-limits-and-gaps.md#32-b2-256-heads-d_inner-16384), all `[up]` at the pin:

| Bound | Where | Level |
|---|---|---|
| `def ok : Bool := 0 < K.groups ∧ 0 < K.members ∧ K.groups * K.members = K.heads ∧ K.heads < 256` | `lean/KL/MixScanRules.lean:22` | lean, read by theorems (via `Fitting.limits`, `DslWalkFloats.lean:96`) |
| `theorem wide : 0 < K.frame.width ∧ K.frame.width < 2 ^ 14 ∧ K.groups * K.frame.width < 2 ^ 14` | `lean/KL/MixScanTop.lean:15` | lean, derived from `ok` |
| `have mb : 0 < K.members ∧ K.members < 256` | `MixScanTop.lean:45` | lean, derived from `ok` |
| `S.heads ≤ 16 * S.groups ∧ S.groups ≤ 32` | `lean/KL/DslWalkFloats.lean:109`, in `cards` | lean, **no theorem reads it** (`lean/KL/Walk.lean:34`) |
| `c["scan_heads"] * CHANNELS < 2**14` | `functions/hybrid/scan.py:43` | python assert |
| `("Mamba2.heads", 8, 8, 248)`; `heads <= 16 * groups` | `functions/hybrid/takes.py:15,31` | python refusal |
| `OWN = 4, TEAMS = 4`; `REQUIRE(s.own <= OWN * TEAMS …)` | `functions/hybrid/scan_folds.cu:12,137` | kernel |

Ultra: heads 256, groups 8, members 32, d_inner 16384, group-norm width 2048 [ours: `tools/nemotron_params.py`].

## Goals / Non-goals

**Goals.**
1. The bf16 hybrid shape proves Mamba-2 blocks with heads ≤ 256, groups ≤ 32, members ≤ 32 and d_inner ≤ 2^14.
2. All Lean theorems are re-proved, with no `sorry` and no new axioms. `lean/tools/check.sh` passes.
3. The kernels are correct at 32 members, shown by upstream's reference tests at full size.

**Non-goals.**
- Heads > 256 or d_inner > 2^14. These break `total.size` and its 547-point budget [up: `lean/KL/MixScanTop.lean:89-92`] and need a different argument; see Alternatives.
- The int route's Mamba (`lean/KL/NemBase.lean` `head ⟨15⟩`; [RFC 0017](0017-beyond-phase-one.md)).
- Numerics of the scan at Ultra's dt/decay ranges ([RFC 0008](0008-numerics-calibration.md)).

## Design

### 1. Lean: B2 (re-proof)

**Change the predicate** (`MixScanRules.lean:22`):

```lean
def ok : Bool := 0 < K.groups ∧ 0 < K.members ∧ K.groups * K.members = K.heads ∧ K.heads ≤ 256 ∧ K.members < 256
```

**Re-prove `wide`** (`MixScanTop.lean:15-16`), with the third conjunct non-strict:

```lean
theorem wide : 0 < K.frame.width ∧ K.frame.width < 2 ^ 14 ∧ K.groups * K.frame.width ≤ 2 ^ 14
```

`frame.width = members * 64` (`MixScanF.lean:57`).
- `members < 256` gives width < 2^14.
- `heads ≤ 256` gives d_inner ≤ 2^14.
- The existing `omega` proof should close both after the `obtain` pattern gains one component.

**Consumers of `wide`** (the complete list in [research/03 §3.2](../docs/research/03-limits-and-gaps.md#32-b2-256-heads-d_inner-16384)):

| Consumer | Uses | Change |
|---|---|---|
| `total.small`, `MixScanTop.lean:90` | `(wide ok).2.1` | none |
| `total.size`, `MixScanTop.lean:97` | `(wide ok).2.2.le` | drop `.le` |
| `MemberBf16Bounds.lean:98` (`have wide := Scan.wide ok.2.1`) | width < 2^14 | none expected; re-check the projection path |
| `MemberBf16Facts.lean:46` | `(Scan.wide ok).2.1` | none |
| `forced`'s `mb`, `MixScanTop.lean:45` | members < 256 from `ok` by `omega` | take it directly from the new conjunct |

The decidable lemmas `y₁ y₂ : ∀ m < 256, … := by decide +kernel` (`MixScanTop.lean:47-48`) range over members and are unchanged.

**The `seat` variable** `⟨(K.heads + 63) / 64 * 128 - 1, 119⟩` (`MixScanRules.lean:21`) has top 511 at 256 heads, exactly 2 × heads − 1 [up: `lean/KL/MixScanRules.lean:21`; ours, arithmetic: (256 + 63) / 64 · 128 − 1]. `"scan/upper"` (`k / K.heads = 1`, `:32`) and `MixScanSums.lean:41` stay valid. The spike checks that no table or radix bound caps a variable's top below 512.

**Walk text** (`DslWalkFloats.lean:96`): the message becomes "heads up to 256, under 256 a group, a multiple of groups". The `limits` list holds `mix (·.scan.ok)` itself, so `Fitting` and `instantiates` follow `ok` with no edit.

### 2. Lean: B3 (no re-proof)

In `cards`, `DslWalkFloats.lean:109`:

```lean
(mix fun S => 8 ∣ S.heads ∧ 2 * S.groups ∣ S.heads ∧ S.heads ≤ 32 * S.groups ∧ S.groups ≤ 32, "Mamba2", "heads are a multiple of 8 and of twice groups, at most 32 a group, in up to 32 groups"),
```

`carded` runs `cards` and is documented as "What planner and cards take beyond that. No theorem reads it." (`Walk.lean:34-35`). It sets the GPU limit: this line must change **only together with** the kernel change in §4. Otherwise spec-check would accept keys the prover cannot run.

### 3. Python

| File:line [up] | Today | Proposed |
|---|---|---|
| `functions/hybrid/takes.py:15` | `("Mamba2.heads", 8, 8, 248)` | `(…, 8, 8, 256)` |
| `takes.py:31` | `heads <= 16 * groups`, "2 to 16 heads a group" | `heads <= 32 * groups`, "2 to 32 heads a group" |
| `functions/hybrid/scan.py:43` | `c["scan_heads"] * CHANNELS < 2**14` | `<= 2**14` (after R2 is cleared) |
| `functions/hybrid/rules.py` | `WIDE` `scan_heads 128, groups 8` | new `ULTRA_WIDE` with `scan_heads 256, groups 8` ([SPEC §6.3](../docs/SPEC.md#63-widening-the-bf16-hybrid-shape-rfcs-0005-0006-0007)) |
| int route [up] (`look.py:51`, `super/rules.py:67`, `DslWalkClass.lean:54`, `Walk.lean:36`) | 16 a group | **unchanged** in phase 1 |

`scan.py`'s axes `group=c["groups"], fellow=c["scan_heads"] // c["groups"] // 2, twin=2` give fellow = 16 at Ultra and need no change [up: `functions/hybrid/scan.py:46`; ours, 256 / 8 / 2]. `scan_frame.py:59-120` reads tensors by `mamba_num_heads * CHANNELS` and `n_groups * STATES` and asserts only `(head_dim, state, conv) == (64, 128, 4)`. It needs no change.

### 4. Kernel audit: 16-member assumptions

We read `functions/hybrid/scan.cuh`, `scan.cu`, `scan_folds.cu`, `scan_steps.cu(h)` and `scan_linear.cu` for any dependence on `own` (members a group).

| Site [up] | Assumption | At 32 members |
|---|---|---|
| `scan.cuh:23` `REQUIRE(positions % 32 == 0 && own % 2 == 0 && own * groups == heads)` | even members | ✓ |
| `scan_folds.cu:12` `OWN = 4, TEAMS = 4`; `:137` `s.own <= OWN * TEAMS` | ≤ 16 members a group in `addStates` | **breaks** |
| `scan_folds.cu:57-59`: `keys[OWN * TEAMS][32]` (Weighed, 48 B), `b[32][32]`, `partial[TEAMS][TEAMS][2][32]` (longlong2) | 45,056 B of static shared memory, under the 48 KiB static limit [est] | must grow |
| `scan_folds.cu:61` `i64 sums[OWN][WINDOWS][4]` (WINDOWS = 3, `scan.cuh:10`) | 24 i64 accumulators a thread | OWN = 8 doubles it |
| `scan_folds.cu:82` `all(k) = sums[0][0][k] + … + sums[3][0][k]` | spelled out for OWN = 4 | rewrite as a loop over OWN |
| `scan.cu:118,138,186,221,224,365-391` | loops and grids over `s.own`, `ceilDiv(s.own, 2)`, `s.own / 2`; `room(s.own * n * CHANNELS)` | generic; memory doubles a group (see Resource impact) |
| `scan_folds.cu:137` `s.heads % 4 == 0` | | ✓ |

The only kernel blocked is `addStates`. It sums, for each group, state and position, `key × b` over the group's members (`scan_folds.cu:56-95`). Three options:

- **(a) TEAMS = 8, OWN = 4.** This gives 256 threads. Shared memory grows to 32·32·48 + 4,096 + 8·8·2·32·16 = 118,784 B [est]. That needs dynamic shared memory and `cudaFuncSetAttribute(…, cudaFuncAttributeMaxDynamicSharedMemorySize, …)`. sm_90 allows up to 227 KiB a block [est: CUDA guide]. Occupancy halves.
- **(b) OWN = 8, TEAMS = 4.** This doubles `sums` to 96 i64 a thread, about 192 registers for sums alone, with a high risk of spills. Shared memory is 69,632 B, also dynamic.
- **(c) Two passes over member halves.** Keep the 16-member tile. Launch `addStates` with a member offset, and add the two outputs. `out` is a field element made by `joined(words)` from i64 limb sums. Adding two passes' outputs mod p equals one pass over 32 members, provided `joined` is additive mod p, which is to be checked. This leaves every i64 accumulator's range unchanged.

**Recommendation: (c) first.** It changes no accumulator width, so it adds no new overflow argument. Its cost is one extra pass over keys. (a) is the performance fallback if (c) costs more than 10 % of scan time. Option (a) also doubles the members summed into `words` (`:88-91`). The i64 headroom of `key × own × 32 positions × 32 members` must then be shown, and is not today.

### 5. Theorems to re-prove or rebuild

**Edited:**
- `Scan.ok`, `Scan.wide`;
- `MixScanTop.forced` (its `mb`);
- `MixScanTop.total` (`size`'s cast).

**Rebuilt, expected unchanged:**
- every `MixScan*` file, through `include ok`;
- `MemberBf16Bounds`, `MemberBf16Facts`;
- `DslWalkFloats`, `DslWalkFloatsOk`, `Walk`;
- everything above them up to `FinalSpecVariant`.

**Check:** `lean/tools/check.sh`, which takes 134 minutes and 38 GB [up: `lean/RUNS.md:222`] and fails on `sorry`. `lean/tools/Axioms.lean` lists the allowed axioms.

### 6. The fallback: 16 groups, B/C duplicated, norm width decoupled

[SPEC R1](../docs/SPEC.md#10-risks) names a fallback: give FlashProve 16 groups of 16 heads, with each group's B and C rows duplicated, and decouple the norm width from the group.

**Exactness.** Write the Mamba-2 in_proj as [z (d_inner), x (d_inner), B (G·N), C (G·N), dt (H)] with G = 8 and N = 128 [hf: `modeling_nemotron_h.py`; up: `scan_frame.py:59-120`]. Splitting each group g into g′ = 2g and 2g + 1, with B_{g′} = B_g and C_{g′} = C_g, gives every head the same B, C and x. So the SSM output y is **identical**. The conv1d runs over [x, B, C] channels. Its taps for the copied B/C channels are copies too, so that part is exact as well.

The gated output norm is not. transformers normalises over groups of `intermediate_size // n_groups` channels [hf: `modeling_nemotron_h.py:644`]: 2048 at 8 groups, 1024 at 16. In FlashProve the norm's frame **is** the scan group: `frame : Frame := ⟨0, K.members * 64, …⟩`, "A group's channels, for its norm" (`MixScanF.lean:56-57`). The norm's sums run over `[K.member, lane64]` (`MixScanSizes.lean:65-66`). A decoupled norm-width word means:
- a new `Scan` field;
- a norm frame over two scan groups;
- new index sets in `norm_fill` and `forced`.

Those are edits to theorems, not just to a definition.

**Verdict: rejected as the plan, kept as the record.**
- The fallback fixes only B3, which needs no Lean re-proof (§2).
- It does not fix B2: 16 × 16 is still 256 heads.
- It needs more Lean work than §1.
- It also commits altered weights: duplicated B/C rows, conv taps and in_proj rows 2,048 larger. That weakens the plain claim that "the committed weights are the release".

## Soundness, hiding and trust impact

**This changes a Lean predicate that theorems read** (`Scan.ok`), and therefore what the soundness theorem covers. Soundness in the ROM is kept by re-proving every dependent theorem with no new axioms. The ε terms are unchanged, because no protocol message, field or challenge changes.

- **Hiding.** Mamba's sizes are public in the shape. Wider shapes change only public sizes.
- **Trust.** Clients must build our fork's Lean, or trust our list, to keep keys ([RFC 0011](0011-lean-keep-listing-and-trust.md)).
- **The kernel change** is tested, not proved, the same status as all GPU code upstream [up: `README.md`].
- **Risk if the kernel and `cards` disagree:** completeness can fail (the prover cannot run a key that the spec admits). Soundness cannot, because `cards` is not in any theorem.

## Resource impact

All [est], from upstream's own sizing in `scan.cu`.

- **Per-group scan buffers.** `room(s.own * n * CHANNELS)` and the like (`scan.cu:367-368`) double at 32 members. Per layer, the total scales with heads: 2× Super's, at 256 against 128 [up: `functions/hybrid/scan.cu:367-368`; hf: both configs].
- **Batching.** `most = 1e9 / 16 * round / (MODULI * s.own * BAND * longest)` (`scan.cu:365`) halves the groups batched a pass.
- **Option (c)** adds one `addStates` launch a Mamba layer. That is 48 a token batch at Ultra (48 Mamba blocks [ours]). [RFC 0015](0015-performance-targets.md) measures the cost.
- **Lean.** Build and check cost about as today (134 min [up: `lean/RUNS.md:222`], 38 GB [up: `run/README.md:154`]) [est]. Only a few files change.
- **HBM.** Mamba weights a layer: in_proj 35,072 × 8,192 + out_proj 8,192 × 16,384 ≈ 421 M params, 0.84 GB in bf16 [ours: `tools/nemotron_params.py`]. [RFC 0009](0009-prover-memory-plan.md) owns the plan.

## Test and acceptance plan

1. **`tests/takes.py`, both sides.** Upstream tests the bf16 hybrid shape on the text `tests/unseen/mixed.model` (Mamba2 `heads = 24, … groups = 2`), in rows of the form `(name, old, good, bad, word)` [up: `tests/takes.py:223-231`]. Add, against the `ULTRA_WIDE` shape:
   - `("mixed", r"heads = 24, (.*), groups = 2", r"heads = 256, \1, groups = 8", r"heads = 288, \1, groups = 16", "heads")`: 256 accepted. 288 is refused for its count alone, at 18 a group.
   - `("mixed", r"heads = 24, (.*), groups = 2", r"heads = 256, \1, groups = 8", r"heads = 256, \1, groups = 4", "groups")`: 32 a group accepted, 64 refused.
2. **Lean walk.** `spec-check` accepts a text with `Mamba2(heads = 256, groups = 8)` under the `ULTRA_WIDE` shape, and refuses `heads = 264`. A Lean `example` evaluates `Scan.ok ⟨256, 8⟩ = true` and `Scan.ok ⟨256, 1⟩ = false` by `decide`.
3. **Kernel references.**
   - `tests/scan_calls.py time DIR` at full size runs today with `own = 16` and `G = (8, 9)` [up: `tests/scan_calls.py:30-34`].
   - Add `own = 32, G = (8,), D = (8192,)`.
   - `check` must match `functions/hybrid/scan_model.py` exactly, for `own ∈ {2, 4, 16, 18, 30, 32}`. The value 18 crosses the 16-member tile.
4. **Toys at 256 heads.**
   - A made-up checkpoint with 2 layers (`M E`), d_model 8192, Mamba 256 × 64 in 8 groups, run by `make toy`.
   - It is kept by Lean and verified by `klv`.
   - A changed reply is refused.
5. **`lean/tools/check.sh` passes:** no `sorry`, and the axiom list is unchanged.

**Done when** tests 1–5 pass on the fork and the M2 run record has the logs.

### Spike plan (2 weeks, before M2 is estimated)

| Days | Work | Exit criterion |
|---|---|---|
| 1–2 | Lean: edit `ok`, `wide`, `mb` and the `size` cast; `lake build KL.MixScanTop KL.MemberBf16Bounds KL.MemberBf16Facts KL.DslWalkFloatsOk` | builds, or a list of broken proofs with causes |
| 3 | Lean: the `seat`/`"scan/upper"` audit at top 511; the `cards` line 109 edit | written finding |
| 4 | Python: find why `scan.py:43` is strict (R2): grep channel-index packing, `WHOLE_BITS`, frame word layouts at 2^14 | written finding |
| 5–8 | Kernel option (c); `scan_calls.py` at `own ∈ {16, 18, 32}` against the reference | exact match |
| 9–11 | `ULTRA_WIDE` Mamba-only toy (2 layers) through `make toy` | proof verifies |
| 12–14 | Full `check.sh`; write-up; go/no-go and an estimate for M2's Mamba share | report filed |

## Alternatives considered

1. **heads ≤ 512.** At 512 heads d_inner is 2^15. That breaks `wide.2.2` and `total.size`'s `≤ 2^14` cast, so the 547-point size budget would need a new argument. It is more work than Ultra needs. Rejected for phase 1.
2. **The 16-group fallback** (§6). Rejected.
3. **Splitting a Mamba block across two FlashProve layers.** Both mixers of a layer read one normed input [up: `spec/MIXED.md:8`]. Rejected ([research/03 §4](../docs/research/03-limits-and-gaps.md#4-splitting-tricks-and-why-they-were-rejected)).

## Risks and open questions

1. **R1. A hidden use of `heads < 256`.** Some proof uses strictness through `omega` on `ok` in a way the audit missed. *Action:* spike days 1–2. A failing build pinpoints it.
2. **R2. Why `scan.py:43` is strict.** If a 14-bit channel index needs a sentinel, d_inner = 2^14 needs 15 bits there. *Action:* spike day 4. A new limb in a word layout is a protocol change and would make this RFC much larger.
3. **R3. `joined` is not additive mod p** for option (c). *Action:* read `scan_folds.cu`'s `joined`, then test. Option (a) remains.
4. **R4. Upstream lifts these bounds itself** (Giacomo: "the DSL should be flexible enough"). *Action:* `upstream-sync` before each patch. Share the spike's findings upstream.

## Implementation status

Written; built and compiled, not run. Series 4 is `[rfc0005 1/3]` to `[rfc0005 3/3]` in `fork/patches/`; `python3 tools/fork.py check` replays the queue on the pin: 23 commits on c0b9013294, 0 problem(s) [ours]. The spike's findings are in [docs/research/05-mamba-spike.md](../docs/research/05-mamba-spike.md).
- 1/3: `Scan.ok` becomes `heads ≤ 256 ∧ members < 256`, and the ten proofs that read its strict conjunct are edited. They close: the fork's whole Lean development builds with series 4 and 5. `lake build` ends "Build completed successfully (22731 jobs)." with exit code 0, and its log holds no `declaration uses 'sorry'` and no PANIC [ours, 2026-12-21; a 4-core, 15 GB cloud container, not P2; no RFC 0016 manifest]. The run used Lean 4.33.1, Mathlib from `lake exe cache get` and an unprivileged account, and built in `check.sh`'s order: its three heavy files alone, then the rest. `KL.KeysServe`, which the queue does not change, was killed for memory while built beside three others; it was rebuilt alone and the build resumed in place. `check.sh` itself refused to start ("check.sh: this needs 16 GB of free memory or swap, and 15 GB are free", exit code 2), so its other steps ran by hand [ours, same run]: the sum of the sources is the one the queue's `lean/README.md` tells (`eb30bd1d…`); the axioms walk from all 14 root modules passes, with 121,409 theorems, the 1,450 that `Check.lean` and `KL/FinalOlder.lean` print among them, each on `propext`, `Classical.choice` and `Quot.sound` only; and `leanchecker` replays all 3,428 modules the walk lists in Lean's kernel, each once, none killed for memory: `replay (by hand): passed: 3428 files`, exit code 0; begun 2026-12-21T11:47:12Z, stopped and resumed in place at 12:41:28Z with three at a time (1,038 already done), ended 14:20:26Z [ours, same container; no RFC 0016 manifest]. So every step of `check.sh` has passed when run by hand, but `check.sh` itself has not run, and a P2 run of it remains #45's gate. The walk counts 121,409 theorems where upstream's `check.sh` counted 121,410 at the pin [up: `lean/RUNS.md:222`]. The queue adds and removes no declaration by name, so the difference is most likely an auxiliary proof term of the ten edited proofs [est]; a walk at the pin, not run here, would settle it. The queue's Lean diff (12 files, 27 lines added, 21 removed) adds no `sorry`, `axiom`, `admit`, `native_decide`, `implemented_by`, `extern`, `unsafe` or `opaque` [ours: grep of `git diff` pin..queue]. No statement is weakened beyond §1's `wide`.
- 2/3: `addStates` runs in passes of 16 members, summed mod q, up to 32 a group (option c), with the cards line at `S.heads ≤ 32 * S.groups`. It compiles: `python3 tools/fork.py compile` builds the four C++ and CUDA files the queue changes (`scan_folds.cu`, `scan_steps.cu`, `prover/main.cpp`, `prover/program.cpp`) on the queue and on the pin with upstream's Makefile, and ends "fork compile: 4 changed source(s), 0 problem(s); ok (compiled only: not linked, not run)" with exit code 0 [ours, 2026-12-21; a 4-core, 15 GB cloud container, not P2; no RFC 0016 manifest; nvcc 13.4.92, g++ 13.3.0, sm_90a, CUTLASS from upstream's listed wheel]. `addStates` uses 132 registers, 1 barrier and 45,056 bytes of static shared memory, the same as at the pin and under the 48 KiB a block holds without opting in. The queue adds no compiler warning [ours, same run]. Not linked, not run on a GPU; past 16 a group is "not run".
- 3/3: the Python bounds, and both-sides rows in `tests/takes.py`. It also lets `scan_steps.cu` take 256 heads. That kernel refused them (`REQUIRE heads < 256`) and would have launched 288 threads against `__launch_bounds__(256)` [up: `functions/hybrid/scan_steps.cu:30,106,116`]. At 256 heads the seats are exactly 2 × heads, so one block of 256 threads suffices. `tests/scan_calls.py` takes `GROUPS`, so that `OWN=32 GROUPS=8,8` writes Ultra's shape.
- An independent soundness review (read-only, 2026-12-20) found the `scan_steps` refusal above and nothing else that blocks. Its findings:
  - soundness, binding and hiding are unchanged;
  - the Lean edits plausibly close, with the projections matching the new conjunct order;
  - the two-pass `addStates` is exact and race-free;
  - Python is equal to or stricter than Lean everywhere;
  - no file clients trust is touched.
  - It also notes that `MixScanTop.wide`'s third conjunct weakens from `<` to `≤`. That lemma is internal, and §1 states the change; every reader needs only `≤`.
- Found while implementing:
  - The strict bound is at `functions/hybrid/scan.py:43`, not :42 (fixed above) [up: `functions/hybrid/scan.py:43`, `scan_heads * CHANNELS < 2**14`].
  - `statement/members.py:112-113` also refuses more than 16 members a group, for every scheme [up: `statement/members.py:113`, "up to 16"]. 3/3 lifts it for bf16 only.
  - Seven more Lean readers of the strict conjunct than §2 lists: `MixScanFill:98`, `MixLine:71`, `SaysHoused:41`, `MemberBf16Forms:69`, `MemberBf16Lay:172`, `MemberBf16Seen:91`, `MemberBf16Bounds:104`.
  - The launch site is `scan_folds.cu:143`, not `scan.cu`.
  - §4's audit searched for `own`, not `heads`, and so missed `scan_steps.cu` (above).

## References

- [research/03-limits-and-gaps.md §3.2–3.3, §4](../docs/research/03-limits-and-gaps.md), [SPEC §5.2, §6.3, §10](../docs/SPEC.md)
- upstream: `tests/unseen/mixed.model`; `lean/KL/MixScanRules.lean:12-32`, `MixScanF.lean:51-57`, `MixScanTop.lean:12-100`, `MixScanSizes.lean:60-80`, `MixScanSums.lean:41`, `MemberBf16Bounds.lean:98`, `MemberBf16Facts.lean:46`, `DslWalkFloats.lean:83-110`, `DslWalkFloatsOk.lean:55-90`, `Walk.lean:33-38`, `DslMain.lean:26`; `functions/hybrid/takes.py:8-35`, `scan.py:36-46`, `scan.cuh:10-25`, `scan_folds.cu:12-140`, `scan.cu:80-395`; `tests/takes.py:140-231`, `tests/scan_calls.py:1-45`; `lean/RUNS.md:222`
- hf: `modeling_nemotron_h.py:57-73,644`
