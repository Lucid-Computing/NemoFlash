# 03 — Limits and gaps: every bound between Nemotron 3 Ultra and FlashProve

| | |
|---|---|
| Date | 2026-12-20 |
| Question | Which bounds does Ultra break? At what level does each one sit (a Python refusal, a GPU kernel, a Lean predicate that theorems read, or a Lean check that no theorem reads)? And what does lifting each one cost? |
| Answer | Five bounds (B1–B5) break on the bf16 hybrid route, each an independent change; the Mamba d_inner bound is the same bound as B2. Only two of them touch predicates that theorems read: `Scan.ok` (heads < 256) and `Experts.ok` (shared ≤ 2^13). Both look small. The "16 heads a group" limit is a GPU kernel's tiling plus a Lean check that no theorem reads. The int_hybrid route is Super-sized all the way down to Lean variable tops. |
| Upstream | FlashProve 0.20.0 at `c0b901329435f3060a9b98720529ef1d5575ae69` (read only; nothing was run) |
| Evidence tags | `[up]` upstream file and line at the pin; `[hf]` Hugging Face file of the pinned revision; `[ours]` a tool here; `[measured]` a measurement we made; `[est]` our estimate, with its assumptions |

This note is the evidence behind [SPEC §5](../SPEC.md#5-the-gap-ultra-against-flashprove) and RFCs [0005](../../rfcs/0005-mamba2-wide-heads.md), [0006](../../rfcs/0006-latent-moe-at-ultra-widths.md) and [0007](../../rfcs/0007-depth-beyond-48.md). Where this note and the spec differ, §8 lists the differences. The spec is not edited here.

## 1. Four levels of bound

Upstream has bounds at four levels. They cost very different amounts to move.

1. **python**: a refusal in `functions/*/takes.py`, `statement/` or an `assert` in a frame. Moving one is engineering. The cost is that sizes past it have never run.
2. **kernel**: a `REQUIRE` or a fixed tile in CUDA. Moving one is GPU engineering, and correctness is shown by tests against references. The GPU prover is tested, not proved [up: `README.md`].
3. **lean-checked**: a Lean predicate that the spec walk checks but **no theorem reads**. Upstream says so in its own words: `/-- What planner and cards take beyond that. No theorem reads it. -/` [up: `lean/KL/Walk.lean:34`]. That docstring sits on `carded`, which runs `model.gathered.cards` [up: `lean/KL/Walk.lean:35`]. `DslMain` calls it only for keys that are not toys [up: `lean/KL/DslMain.lean:26`]. Moving one is an edit to Lean source with no re-proof. It still changes the Lean tree that clients build.
4. **lean-proved**: a predicate in a hypothesis that theorems consume. For the bf16 walk these are the `limits` list, which `Fitting` carries as `limits : ∀ q ∈ F.limits, q.1 = true` [up: `lean/KL/DslWalkFloatsOk.lean:64`], and the `ok` predicates of the mixers. Moving one means editing definitions and re-proving the theorems that use them.

The spec's "lean" level ([SPEC §5.2](../SPEC.md#52-bounds-ultra-exceeds-on-the-bf16-hybrid-route-up-ours)) merges levels 3 and 4. This note keeps them apart, because only level 4 is on the proof critical path.

## 2. Verdicts, regenerated

`python3 tools/nemotron_params.py configs/nemotron-3-ultra.json` and the same command for Super, against `configs/flashprove-limits.json` [ours]. Columns: Ultra / Super / Maverick. Maverick's values come from upstream's own source text [up: `examples/maverick.model`]; see also [01-model-selection.md](01-model-selection.md). Maverick uses the exact route, so the Mamba and latent rows don't apply to it.

| Size | Ultra | Super | Maverick | Bound (route bf16 hybrid) | Level | Verdict for Ultra |
|---|---|---|---|---|---|---|
| FlashProve layers | 60 | 48 | 48 | ≤ 48 | python `functions/hybrid/takes.py:33` | **OVER (B1)** |
| | | | | ≤ 96 | lean-checked `DslWalkFloats.lean:101` | ok |
| d_model | 8192 | 4096 | 5120 | < 2^14 | lean-proved `DslWalkFloats.lean:85` | ok |
| attention heads | 64 | 32 | 40 | ≤ 248, % 8 | python `takes.py:9` | ok |
| Mamba heads | 256 | 128 | — | ≤ 248, % 8 | python `takes.py:15` | **OVER (B2)** |
| | | | | < 256 | lean-proved `MixScanRules.lean:22` | **OVER (B2)** |
| Mamba d_inner = heads × 64 | 16384 | 8192 | — | < 2^14 | python `scan.py:43`; lean-proved `MixScanTop.lean:15` | **OVER (B2)** |
| heads a group | 32 | 16 | — | ≤ 16 | python `takes.py:31`; kernel `scan_folds.cu:12,137`; lean-checked `DslWalkFloats.lean:109` | **OVER (B3)** |
| groups | 8 | 8 | — | ≤ 32 | lean-checked `DslWalkFloats.lean:109` | ok |
| experts | 512 | 512 | 128 | ≤ 1024 | lean-proved `MixExperts.lean:14` | ok |
| top-k | 22 | 22 | 1 | ≤ 32 | lean-proved `MixExperts.lean:14` | ok |
| latent | 2048 | 1024 | — | ≤ 2^11 | lean-proved `MixExperts.lean:14` | ok, **at the edge** |
| expert hidden | 5120 | 2688 | 8192 | ≤ 2^13 | lean-proved `MixExperts.lean:14` | ok |
| shared hidden | 10240 | 5376 | 8192 | ≤ 2^13 | lean-proved `MixExperts.lean:14`; python `experts.py:37` | **OVER (B4)** |
| pool × max(hidden, latent) | 2,621,440 | 1,376,256 | — | ≤ 2^21 | python `takes.py:32` | **OVER (B5)** |
| pool / 8 × hidden | 327,680 | 172,032 | — | ≤ 2^18 | lean-checked `DslWalkFloats.lean:110` | **OVER (B5)** |
| vocab | 131072 | 131072 | 202048 | 2^15..2^18 | lean-checked `DslWalkFloats.lean:101` | ok |
| weights a layer | 11.36 B | 2.98 B | — | ≤ 26,095,796,224 | python `spec/TAKEN.md:48` | ok |

This note corrected three rows of `configs/flashprove-limits.json`, which now matches the table:

- **d_inner.** The JSON had `"max": 16384` citing `MixScanSizes.lean:77`. That line bounds something else (§3.2). The true bound is strict (`max_exclusive`), and Ultra fails it.
- **pool / 8 × hidden.** This Lean row was missing; it is now `experts_over_8_x_expert_hidden`.
- **The level of the 96-layer and 16-a-group Lean rows.** Both sit in `cards`, which is lean-checked (`lean-check`), not lean-proved.

Super still passes every row. That is the table's self-check.

## 3. The five blockers in depth

### 3.1 B1: depth 60 against 48

```python
yield c["layers"] <= 48, offered("layers: a depth", c["layers"], "up to 48", "beside Mamba2 or latent")
```
[up: `functions/hybrid/takes.py:33`]

The documented form is "where either is named: depth to 48" [up: `spec/TAKEN.md:42`]. The only other 48 is the listed shape `WIDE = exact.WIDE | {"idle": True, "tenants": True, "layers": 48, …}` [up: `functions/hybrid/rules.py:23-38`]. Lean's own cap sits in `cards`: `(Z.layers ≤ if F.long then 51 else 96, "layers", "at most 96, and 51 with rounded_scores")` [up: `lean/KL/DslWalkFloats.lean:101`], and no theorem reads it.

So 48 is the deepest that has run with Mamba2 or latent experts, not a proved limit. Run evidence for bf16 at full security covers four `tests/unseen` texts, "all on made-up weights" [up: `spec/TAKEN.md:46`]. Hidden-bf16 is listed at `private depth <= 48` [up: `examples/hidden-bf16.model`].

Ultra's 108 blocks make 60 FlashProve layers: 12 `*E`, 12 `M` and 36 `ME` [ours: `tools/nemotron_params.py`].

[RFC 0007](../../rfcs/0007-depth-beyond-48.md) covers the depth envelope: tenant bits, frame words, files and proof size.

### 3.2 B2: 256 heads, d_inner 16384

The Lean predicate that theorems read:

```lean
@[simps] def seat : Var := ⟨(K.heads + 63) / 64 * 128 - 1, 119⟩
def ok : Bool := 0 < K.groups ∧ 0 < K.members ∧ K.groups * K.members = K.heads ∧ K.heads < 256
```
[up: `lean/KL/MixScanRules.lean:21-22`]

The walk checks it as `(mix (·.scan.ok), "Mamba2", "heads under 256, a multiple of groups")` [up: `lean/KL/DslWalkFloats.lean:96`], inside `limits`, so it is lean-proved. Python mirrors it as an assert in the scan:

```python
            and c["scan_heads"] * CHANNELS < 2**14
```
[up: `functions/hybrid/scan.py:43`, with `CHANNELS = 64`]

Python also refuses at 248, `("Mamba2.heads", 8, 8, 248)` [up: `functions/hybrid/takes.py:15`].

**`heads < 256` is a bound on d_inner.** The theorem that turns `ok` into sizes is:

```lean
theorem wide : 0 < K.frame.width ∧ K.frame.width < 2 ^ 14 ∧ K.groups * K.frame.width < 2 ^ 14 := by
  obtain ⟨g, m, h, l⟩ := of_decide_eq_true ok; have := Nat.le_mul_of_pos_left K.members g; simp only [frame, ← mul_assoc]; omega
```
[up: `lean/KL/MixScanTop.lean:15-16`]

Here `frame.width = members × 64`, "A group's channels, for its norm" [up: `lean/KL/MixScanF.lean:51-57`]. So `groups × frame.width = heads × 64 = d_inner`. The third conjunct is d_inner < 2^14. Ultra's d_inner is exactly 2^14, so **the d_inner bound fails**. It is part of B2, not a separate bound "at the edge".

**What `MixScanSizes.lean:77` really bounds.** Inside `norm_fill`, the words written for a group's norm factor include `(32, m l - 8192), (32, 16383 - m l)`, so the mantissa m ∈ [8192, 16383]. The lemma `have q (n : ℤ) (h : 0 ≤ n ∧ n ≤ 16384) : n * 2 ^ k ≤ 2 ^ 188 ∧ …` is applied to m and m + 1 [up: `lean/KL/MixScanSizes.lean:63-77`]. It is a 14-bit mantissa range, independent of model size. The spec and the limits JSON cite it as the d_inner bound; that is wrong (§8).

**Which uses of `ok` need strictness.** Every consumer we found [up]:

| Use | Needs | At Ultra (groups 8, members 32) |
|---|---|---|
| `wide.2.1`, the group norm's width < 2^14: `total.small` (`MixScanTop.lean:90`), `norm_fill`'s `ok` (`MixScanSizes.lean:63`), `MemberBf16Bounds.lean:98`, `MemberBf16Facts.lean:46` | members × 64 < 2^14 | 2048 ✓ |
| `wide.2.2`, d_inner, in `total.size`: `have : ((K.groups * K.frame.width : ℕ) : ℚ) ≤ 2 ^ 14 := by exact_mod_cast (wide ok).2.2.le` (`MixScanTop.lean:97`) | d_inner **≤** 2^14 (already non-strict) | 16384 ✓ if the predicate allows equality |
| `mb : 0 < K.members ∧ K.members < 256`, feeding `y₁ y₂ : ∀ m < 256, … := by decide +kernel` (`MixScanTop.lean:45-48`) | members < 256 | 32 ✓ |
| `seat` top `(heads + 63) / 64 * 128 - 1`, the table `"scan/upper"` `k / K.heads = 1` (`MixScanRules.lean:21,32`; `MixScanSums.lean:41`) | none from ok | 511 = 2 × 256 − 1 ✓ |

The theorems therefore need d_inner ≤ 2^14 and members < 256. They do not need heads < 256. Replacing the predicate by `heads ≤ 256 ∧ members < 256` keeps `wide.2.1` true: at heads = 256 with one group the norm would be 2^14 wide, and `members < 256` excludes exactly that case. The change looks mechanical. Its first test is the [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md) spike. Going past 256 heads would break `wide.2.2` and the 547-point size budget of `total`, a much larger change.

Python has the same strict form (`scan.py:43`). Why Python's bound is strict is not documented. One possible reason is a channel index that also needs a sentinel value. The spike must find it (RFC 0005, R2).

### 3.3 B3: 32 heads a group against 16

**Python.**
```python
yield heads % (2 * groups) == 0 and heads <= 16 * groups, offered("Mamba2.groups", groups, "2 to 16 heads a group, step 2", f"beside heads = {heads}")
```
[up: `functions/hybrid/takes.py:31`]

**Lean, in `cards`.**
```lean
(mix fun S => 8 ∣ S.heads ∧ 2 * S.groups ∣ S.heads ∧ S.heads ≤ 16 * S.groups ∧ S.groups ≤ 32, "Mamba2", "heads are a multiple of 8 and of twice groups, at most 16 a group, in up to 32 groups"),
```
[up: `lean/KL/DslWalkFloats.lean:109`]

This is lean-checked, read by no theorem (§1). The scan's own theorems allow up to 255 members (§3.2).

**Kernel: the actual origin.**
```cpp
constexpr int ODD = 1 << 13, OWN = 4, TEAMS = 4;
```
[up: `functions/hybrid/scan_folds.cu:12`]

```cpp
  REQUIRE(s.own <= OWN * TEAMS && s.positions <= 8192 && s.heads % 4 == 0 && …);
```
[up: `functions/hybrid/scan_folds.cu:137`]

`addStates` runs `32 * TEAMS` threads. Each team holds `OWN` members in registers as `i64 sums[OWN][WINDOWS][4]`. It stages keys in `__shared__ Weighed keys[OWN * TEAMS][32]` and reduces across teams through `__shared__ longlong2 partial[TEAMS][TEAMS][2][32]`. The member sum is spelled out for four members: `sums[0][0][k] + sums[1][0][k] + sums[2][0][k] + sums[3][0][k]` [up: `scan_folds.cu:56-82`].

With `Weighed = int4 at[WINDOWS]` and `WINDOWS = 3` [up: `scan_folds.cu:34-36`; `scan.cuh:10`], static shared memory is:

- keys 16 × 32 × 48 B = 24,576 B
- `b` 4,096 B
- partial 4 × 4 × 2 × 32 × 16 B = 16,384 B
- total **45,056 B**, just under the 48 KiB static limit [est: our arithmetic]

So 16 members is where this tiling fills the static shared-memory budget. It is not a proof bound. The shape check also demands `own % 2 == 0 && own * groups == heads` [up: `scan.cuh:23`], which 32 meets. [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md) gives the kernel options.

The int route has the same rule four times: `look.py:51`, `super/rules.py:67`, `DslWalkClass.lean:54`, and `Walk.lean:36` ("offered: 2, 4, 8 or 16 a group") [up: `functions/menu/look.py:51`, `functions/super/rules.py:67`, `lean/KL/DslWalkClass.lean:54`, `lean/KL/Walk.lean:36`]. Phase 1 doesn't use that route.

### 3.4 B4: shared hidden 10240 against 2^13

```lean
def ok : Prop := (0 < E.chosen ∧ E.chosen ≤ E.pool ∧ E.chosen ≤ 32 ∧ E.pool ≤ 1024) ∧ (0 < E.latent ∧ E.latent ≤ 2 ^ 11) ∧ (0 < E.picked ∧ E.picked ≤ 2 ^ 13) ∧ 0 < E.shared ∧ E.shared ≤ 2 ^ 13 ∧ E.shared % 32 = 0
```
[up: `lean/KL/MixExperts.lean:14`]

Python mirrors it in `assert (… and c["latent"] <= 2**11 and max(c["picked"], c["shared"]) <= 2**13)` [up: `functions/hybrid/experts.py:37`] and `("MoE.shared.hidden", 128, 128, 8192)` [up: `takes.py:14`].

**Where `shared ≤ 2^13` carries weight.** Searching `ok.2.2.2.2.1` and `E.shared` in `lean/KL/Mix*` finds one theorem use:

```lean
  size w X t d hw fit := (add_le (sum_le (fun _ _ => mul_le (nearest_short _).2 (hw.short ..).2) ok.2.1.2) (mul_le fit.2.2.2.1.2 (sum_le (fun _ _ => mul_le (square_le _) (hw.short ..).2) ok.2.2.2.2.1))).trans (by norm_num)
```
[up: `lean/KL/MixExpertsTotal.lean:163`]

The goal is `|P.update w X t d| ≤ 2 ^ 272` [up: `lean/KL/MixPart.lean:52`]. The terms are:

- **Latent sum:** latent × short × short ≤ 2^11 · 2^128 · 2^128 = 2^267.
- **Shared sum:** lift × shared × square × short ≤ 2^56 · 2^13 · 2^30 · 2^128 = 2^227. Here `|lift| ≤ 2^56` comes from `Fit` [up: `MixExperts.lean:35-36`], `|square y| ≤ 2^30` [up: `MixExpertsTotal.lean:11`], and short is |x| ≤ 2^128.

The shared term is 40 bits below the dominant term. At 2^14 it is 2^228, and `norm_num` still closes 2^267 + 2^228 ≤ 2^272 [est: our reading].

The other dependencies are the variable tops `fellow : Var := ⟨E.shared - 1, 146⟩` and `band : Var := ⟨E.shared / 32 - 1, 146⟩` [up: `MixExperts.lean:46-47`]. These are 10239 and 319 at Ultra, with no bound of their own that we found.

By contrast, `picked ≤ 2^13` looks **tight**. In `fits _ (n := 251)` its product is 2^5 · 2^75 · 2^13 · 2^30 · 2^128 = 2^251 [up: `MixExpertsTotal.lean:115`; est]. Ultra's 5120 < 2^13 is within it.

So 2^13 is load-bearing for shared only as slack arithmetic. The Python axis `S = axes(s1=c["shared"] // 128, s2=2, s3=2, s4=32)` takes 10240 (s1 = 80) [up: `experts.py:42`].

### 3.5 B5: 2,621,440 table entries against 2^21

Python:
```python
yield c["pool"] * n <= 2**21, offered("MoE.experts", c["pool"], f"up to {2**21 // n // 32 * 32}", f"beside hidden or latent = {n}")
```
[up: `takes.py:32`, with `n = max(picked, latent)`]

Lean `cards` (lean-checked):
```lean
(mix fun S => 32 ∣ S.pool ∧ [S.latent, S.picked, S.shared].all (128 ∣ ·) ∧ S.pool / 8 * S.picked ≤ 2 ^ 18, "MoE with latent", …)
```
[up: `lean/KL/DslWalkFloats.lean:110`]

With 8 cards, `pool / 8` is the experts on a card [up: `experts.py:40`, `keeper=c["cards"], member=c["pool"] // c["cards"]`]. So both checks say that one card's expert rows, 64 × 5120 = 327,680 for Ultra, must be at most 2^18 = 262,144. This matches the dense bound `2**18 // max(n, d) * 8` [up: `functions/exact/takes.py:47`] and the planner constant `SMALL = 2**21  # entries on a card` [up: `plan/advice.py:16`]. We have not confirmed which planner or kernel structure needs it. No theorem reads either check. [RFC 0006](../../rfcs/0006-latent-moe-at-ultra-widths.md) makes finding it the first spike task.

### 3.6 Summary of B1–B5

| # | Independent change | Highest level touched | Re-proof |
|---|---|---|---|
| B1 | depth cap 48 → 64 | python (and lean-checked 96, unchanged) | none |
| B2 | `Scan.ok` heads < 256 → heads ≤ 256 ∧ members < 256 | **lean-proved** | `wide`, `forced.mb`; rebuild `MixScan*`, `MemberBf16*` |
| B3 | 16 → 32 members | kernel + lean-checked | none |
| B4 | `Experts.ok` shared ≤ 2^13 → 2^14 | **lean-proved** | `total.size` (`norm_num`) |
| B5 | per-card rows 2^18 → 2^19 | python + lean-checked; planner unknown | none expected |

## 4. Splitting tricks, and why they were rejected

Each trick tries to make Ultra *look* like a model within the bounds without changing FlashProve.

1. **16 groups of 16 heads, with B and C duplicated.** The scan is exact under this change: each head reads its group's B and C, so copying a group's B/C rows into two half-groups gives every head the same inputs. But Mamba-2's output norm is a gated **group** RMSNorm, normalised over d_inner / n_groups channels. That is 2048 for Ultra, and would become 1024 [hf: `modeling_nemotron_h.py`; up: `MixScanF.lean:57`, where the norm's frame is "A group's channels"]. A different norm width is a different function.
   - The repair is a norm width decoupled from the scan group. That changes the Lean `frame` and the norm's sums over `[K.member, lane64]` [up: `MixScanSizes.lean:65-66`].
   - The trick also changes **nothing about B2**: 16 × 16 is still 256 heads.
   - So it buys only B3, the cheapest blocker (§3.3), at the price of a Lean change that theorems read. Rejected; RFC 0005 gives the details.
2. **Two shared experts of 5120.** relu² is applied per neuron, so splitting the shared MLP's hidden units is exact in real arithmetic. But the shape has exactly one squared shared slot: `shared = self.squared("shared", …)` with tensors `shared_up (S, D)` and `shared_down (D, S)` [up: `experts.py:42,55,166`]. Lean has one `shared` size and one `lift` gain applied to one `line E.shared …` sum [up: `MixExperts.lean:33`]. A second slot means a new term in Lean, which is more work than raising 2^13 (§3.4). Rejected.
3. **Two Mamba layers fused in one FlashProve layer, or one Mamba split across two.** Both mixers of a layer read the same normed input: `middle = RN(x + W_o o(n) + W_m g(n))` [up: `spec/MIXED.md:8`, §1]. Two Mamba blocks in sequence need different inputs, and a half-width split changes the RMSNorm. Rejected.

## 5. Envelope checks of the shape (not bounds Ultra breaks)

The walk also checks the **shape's** padded sizes. We give the arithmetic for an `UltraWide` shape (layers 64, width 8192), assuming it keeps `WIDE`'s gated sizes neurons 8192, experts 128, sources 8 [up: `rules.py:23-38`; est].

- **Gated experts.** `Z.experts / 8 * max Z.neurons Z.width ≤ 2 ^ 18` [up: `DslWalkFloats.lean:104`]: 16 × 8192 = 131,072 ✓.
- **Weights a layer.** `Z.width * (3 * Z.neurons * (Z.experts + 2) + 256 * (Z.heads + Z.sources)) ≤ 27000000000` [up: `DslWalkFloats.lean:105`]: 8192 × (3 · 8192 · 130 + 256 · 72) = 26,323,451,904. That passes with only 2.5 % to spare. Ultra has no gated half, so `UltraWide` should shrink neurons/experts (RFC 0010).
- **The model's own layer.** At the TAKEN.md:48 bounds, an Ultra `ME` layer weighs 11.36 B against 26.1 B ✓ [ours].

## 6. THIRD_PARTY.md: Ultra is already named

Upstream's third-party list has this row (quoted verbatim):

> | Nemotron 3 Ultra (NVIDIA; OpenMDW-1.1) | 17 constants of functions/super/format.h and of its twins in lean/KL and readable/Protocol, with proofs in readable/Direct, Mixed and Runs (also in spec/semantics/int_hybrid.md and .json, and in part in spec/TAKEN.md, statement/schemes.py, examples/nemotron-like*.constants and tests/full) may depend on it, and so may the bucket of 8 octaves in lean/KL, readable/Protocol, functions/hybrid, reference/bf16_mixed.py, spec/MIXED.md and semantics/bf16_mixed.md |

[up: `THIRD_PARTY.md:18`]

Two readings follow.

1. Upstream says that Ultra's weights or activations **may have informed** integer-route constants and the bf16 route's 8-octave scan bucket (`BUCKET = 8` [up: `scan.cuh:10`]). The bucket is the part that matters for phase 1. If Ultra informed it, it may already fit Ultra. If it was fitted on Super only, Ultra's dt and decay ranges may fall outside it. [RFC 0008](../../rfcs/0008-numerics-calibration.md) measures this rather than assuming either.
2. It is a licensing row. Any artifact we derive from Ultra carries OpenMDW-1.1 attribution ([SPEC §6.1](../SPEC.md#61-repository-and-upstream-rfc-0002)).

## 7. The int_hybrid route: Super all the way down

The int route (`functions/super` within `functions/menu`) is not a widened shape. Super's sizes are spelled into its Python asserts, its CUDA constants and its Lean variable tops. Every row below must change for Ultra [up: each row's file and line at the pin, checked 2026-12-21; hf: Ultra's sizes, `configs/nemotron-3-ultra.json`].

| Where | What is fixed | Ultra needs |
|---|---|---|
| `lean/KL/NemBase.lean:15` | `d : Var := ⟨4095, 6⟩` (d_model 4096) | 8192 |
| `NemBase.lean:17-32` | `group ⟨7, 8⟩`, `head ⟨15, 9⟩` (16 a group), `latent ⟨1023, 20⟩`, `expert ⟨63, 22⟩` (64 a card), `pick ⟨21, 23⟩` (top-22), `neuron ⟨2687, 24⟩`, `shared ⟨5375, 25⟩` | 32 a group, latent 2048, neuron 5120, shared 10240 |
| `lean/KL/SuperSizes.lean:28` | `last < 512 ∧ (∀ p < 22, c p < 512) ∧ …` | (matches by chance) |
| `functions/super/rules.py:35-54,69-72` | `SUPER` sizes, and `assert all(c[key] <= SUPER[key] for key in ("width", "groups", "latent", "experts", "chosen", "neurons", "shared"))` | every one of width, latent, neurons and shared is larger |
| `functions/super/rules.py:67` | `c["heads"] <= 16 * c["groups"]` | 32 a group |
| `functions/super/released.py:44,51` | `shape(config, latent=1024)`, `"latent": max(own["latent"], latent)` | latent 2048 |
| `functions/menu/look.py:51,57` | "up to 8 groups of an even number of heads up to 16"; "latent up to 1024" | 32; 2048 |
| `spec/TAKEN.md:17,31` | int_hybrid d_model to 5,120; latent 1,024; hidden step 256 to 8,192 | 8192; 2048 |
| `functions/super/format.h` | 17 of its constants, which THIRD_PARTY ties to Ultra (`THIRD_PARTY.md:18`) without naming them; the numerics constants start at `EMBEDDING` (`:29`), with `START`, `AFTER_WIDE`, `AFTER_NARROW`, … after it | re-fit, with re-proofs in `readable/` |
| `functions/super/released.py:37-38,144-149` | `LISTED`, Super's 88 per-block log-rms values. Other models take a random-token measurement instead | Ultra falls to the random-token path |

The bf16 route is the phase-1 choice ([SPEC §5.1](../SPEC.md#51-two-routes-one-choice)). This table is why: the int route's gap is formats and proofs, not sizes. [RFC 0017](../../rfcs/0017-beyond-phase-one.md) takes it up.

## 8. Corrections made to the spec

These findings were applied to [SPEC.md](../SPEC.md) and `configs/flashprove-limits.json`. They are kept here as the record of why the spec reads as it does.

1. **A sixth blocker, "B6", was dropped.**
   - An earlier SPEC listed d_inner "≤ 16384 in a range lemma, lean (at the edge), `MixScanSizes.lean:77`", with "Confirm 16384 is inclusive … if so no change".
   - The cited line bounds a 14-bit mantissa. The real bound is d_inner < 2^14 (strict), at `scan.py:43` and `MixScanTop.lean:15`. Ultra fails it, and it is the same bound as B2, which now covers it.
   - `configs/flashprove-limits.json` now reads `max_exclusive: 16384` at the python and lean levels, citing those two lines.
2. **`Scan.ok` "to heads ≤ 512" became `heads ≤ 256 ∧ members < 256`.** 512 heads would break `wide.2.2` (d_inner ≤ 2^14) and the `total` size budget; 256 is enough for Ultra.
3. **B3's level.** It was labelled "Lean re-proof". The 16 is a kernel tile plus a lean-checked line that no theorem reads (§3.3); SPEC now says kernel re-tiling.
4. **B5's level.** It was listed as python only. It is also lean-checked (`DslWalkFloats.lean:110`, `pool / 8 * picked ≤ 2^18`).
5. **B4's re-proof.** It named "squared sums' floor/clamp, `NORMED_TOP`". We found no dependence of those on `shared`. `Squared(NORMED_GRID, NORMED_TOP, 3)` [up: `experts_format.py:207`] is a value format, not a size. The only proof use is `total.size` (§3.4).
6. **R1's fallback**, "16 groups … a smaller Lean change", is not smaller and does not address B2 (§4.1). SPEC R1 now names two half-group passes as the fallback and records the 16-group rewrite as rejected.

## 9. Reproduce

```
python3 tools/nemotron_params.py configs/nemotron-3-ultra.json
python3 tools/nemotron_params.py configs/nemotron-3-super.json
```

To check an upstream citation, open the cited file and line at `c0b9013` in a read-only clone.
