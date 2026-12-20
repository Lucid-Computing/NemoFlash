# 06 — The B5 spike: what "an eighth of the experts times hidden ≤ 2^18" protects

| | |
|---|---|
| Date | 2026-12-20 |
| Question | What planner, frame or kernel structure do the two B5 checks protect: `c["pool"] * n <= 2**21` in Python and `S.pool / 8 * S.picked ≤ 2 ^ 18` in Lean's `cards`? Can they move to 2^22 and 2^19 (RFC 0006's Plan A), or must a card's experts be split into two tables (Plan B)? And does any table of a fixed size read the shared expert's variables `fellow` and `band` (RFC 0006's risk R2)? |
| Answer | Both checks count **one card's rows of the routed expert table**. A read of the code paths named below found **no structure of a fixed size** behind them: the kernels index a card's experts in 64-bit arithmetic, size their scratch by pool × outputs, and the planner's `SMALL` only picks a path, which Ultra takes as `WIDE` already does. So **Plan A** is chosen, provisionally: the two checks move to 2^22 and 2^19, and nothing else moves. The search was a reading, not a run. RFC 0006 test 4 and RFC 0007's planner dry run are what can still refute it. **R2:** no table of a fixed size reads `fellow` or `band`. |
| Upstream | FlashProve 0.20.0 at `c0b901329435f3060a9b98720529ef1d5575ae69`, read only. No upstream script, test, build or Lean ran. |
| Evidence tags | As in [AGENTS.md](../../AGENTS.md#evidence-standard-non-negotiable). `[up]` upstream file and line at the pin; `[ours]` a tool here; `[est]` our reading or arithmetic, with its assumptions beside it |

This note is the spike of [RFC 0006 §2](../../rfcs/0006-latent-moe-at-ultra-widths.md#2-b5-per-card-expert-rows), tracker issue #42. It follows [research/03 §3.5](03-limits-and-gaps.md#35-b5-2621440-table-entries-against-221). The fork series `[rfc0006 3/4]` implements its decision.

## 1. What the checks count

The two checks:

```python
yield c["pool"] * n <= 2**21, offered("MoE.experts", c["pool"], f"up to {2**21 // n // 32 * 32}", f"beside hidden or latent = {n}")
```
[up: `functions/hybrid/takes.py:32`, with `n = max(c["picked"], c["latent"])` at `:30`]

```lean
(mix fun S => 32 ∣ S.pool ∧ [S.latent, S.picked, S.shared].all (128 ∣ ·) ∧ S.pool / 8 * S.picked ≤ 2 ^ 18, "MoE with latent", …)
```
[up: `lean/KL/DslWalkFloats.lean:110`, in `cards`; "No theorem reads it" `lean/KL/Walk.lean:34`]

**A card's rows.** The frame lays the experts out as `axes(keeper=c["cards"], member=c["pool"] // c["cards"])` [up: `functions/hybrid/experts.py:40`], so one card holds pool / 8 experts. The routed weights are `picked_up: ((own, L[:3]), (L[3], self.A))` and `picked_down: ((own, self.A), L)` [up: `functions/hybrid/experts.py:56,58`], with `own = (self.owner, self.P[1])` [up: `:48`]. The frame writes each expert as a `(latent, picked)` and a `(picked, latent)` matrix [up: `functions/hybrid/experts_frame.py:117-119`]. So on one card, `picked_down` has pool / 8 × picked rows of latent columns. That is the quantity Lean bounds.

**The same bound in the dense route.** The exact bf16 route lays its routed experts out as `((self.owner, self.E[1], inputs), outputs)` [up: `functions/exact/rules.py:439`], with `self.E = axes(holder=c["cards"], expert=c["experts"] // c["cards"])` [up: `:140`]. Its bound is `2**18 // max(n, d) * 8` experts [up: `functions/exact/takes.py:47`], which is experts / 8 × max(hidden, d_model) ≤ 2^18 [up: `spec/TAKEN.md:33`]. The hybrid check is that same bound, with latent in d_model's place.

**latent is redundant in the Python form.** `pool ≤ 1024` [up: `functions/hybrid/takes.py:10`] and `latent ≤ 2^11` [up: `functions/hybrid/experts.py:36`] give pool / 8 × latent ≤ 128 × 2048 = 2^18 for any admitted text [est: arithmetic]. That is why Lean can check `picked` alone.

**At Ultra** [ours: `tools/nemotron_params.py`]: pool × max = 512 × 5120 = 2,621,440 (2^21.32) against 2^21; a card's rows are 64 × 5120 = 327,680 against 2^18 = 262,144. Under Plan A, 2^22 = 4,194,304 and 2^19 = 524,288, and the largest pool beside hidden 5120 is `2**22 // 5120 // 32 * 32` = 800 [est: arithmetic].

**History.** Both checks arrived with the hybrid route in one commit, `cb71ef06` "FlashProve 2 (0.20.0)", and no message or document gives the reason [up: `git log -S"2**21" -- functions/hybrid/takes.py`]. `spec/TAKEN.md:42` states the bound and nothing more.

## 2. What was searched

The RFC's plan named `plan/`, `functions/hybrid/`, `functions/exact/`, `prover/` and `spec/MATRIX.md`. We searched those for `2**18`, `2**21`, `1 << 18`, `1 << 21`, `<< 18`, `262144`, `2097152`, `SMALL` and per-card row counts, then read each structure that the routed expert tables pass through. Every hit:

| Candidate | What it is | Reads a card's expert rows? | Verdict |
|---|---|---|---|
| `SMALL = 2**21  # entries on a card` [up: `plan/advice.py:16`] | Used at `:270` (`32 * t.planes.size <= SMALL`) and `:287` (`matrix.size <= SMALL`): a lasting table or weight that small "rides" on the next reduce; a larger one takes the engine's own claim | A threshold between two paths, not a refusal | Not the structure. A card's `picked_down` is 64 × 1024 × 2688 ≈ 1.8 × 10^8 entries at `WIDE` and 6.7 × 10^8 at Ultra [est: arithmetic], both past 2^21, so Ultra takes the path `WIDE` takes |
| `MATRIX.md` | Distances of the check matrices | No row limit of tables | Not it |
| `page: int = 2**18  # places` [up: `plan/chain/__init__.py:28`] | The chain's page size | No | Not it |
| `n * v.size <= 2**18` [up: `plan/terms.py:835`], `size(joint) <= 2**18` [up: `plan/folds.py:424`] | Heuristics for merging variables in a sum-check | No; a no takes another branch | Not it |
| `MOST_LINES = 1 << 21` [up: `prover/foldrows.cu:259`] | A scratch buffer's length; the loop at `:313` takes `MOST_LINES / some` places at a time | No | Not it |
| `MOST_CODED = 4 * 65535  // rows in a launch` [up: `functions/exact/linear.cuh:135`] | Tokens × coded rows a token, in one launch; `roundOf` halves the round to fit [up: `functions/hybrid/experts.cu:141`] | No: it counts token rows | Not it |
| `findUnits`, `makeResidues` | Index a card's experts as `(blockIdx.y * a.inputs + k) * a.outputs + j` with `k` an `i64` [up: `functions/exact/product.cu:80-81`], and load with `(i64)` casts [up: `:92`] | Yes | 64-bit; no limit near 2^19 rows |
| `expertAt` | `e % a.experts * a.inputs * a.outputs`, `e` an `i64` [up: `functions/exact/product.cu:354`] | Yes | 64-bit |
| `Matrix(Card &, …)` | `REQUIRE(c.buffer(name).n == (i64)present * inputs * outputs)` [up: `functions/exact/product.cu:367`] | Yes | 64-bit, no size cap |
| `Product` | `REQUIRE(inputs <= 32768 && outputs <= 49152)` [up: `functions/exact/product.cu:403`] | Per expert: inputs latent 2048 or picked 5120 | Bounds one expert, not a card |
| `routeBy`, `route` | `allUnits = c.scratch<u16>(experts * outputs)` with experts = pool [up: `functions/exact/product.cu:458,463`]; `shareUnits` copies held × n / 8 `uint4` a card [up: `:469-472`] | pool × max(picked, latent): the Python form's very product | Sized at run time: 512 × 5120 × 2 bytes = 5 MiB at Ultra [est: arithmetic]. `Card::scratchBytes` has no cap [up: `prover/program.cpp:1059-1063`] |
| `Routing::LARGEST_VISIT = 2048` [up: `functions/shared/routing.cuh:42`] | Rows of tokens a visit to one expert takes | No | Not it |
| `layPicks` | `__shared__ u32 planes[1024]` over `rows = roundUp(pool, 4)` [up: `functions/hybrid/rank.cu:126`]; `REQUIRE(seats <= 1024 && picks <= 32 …)` [up: `:148`] | No: it bounds pool | Ultra's 512 is within |
| `Live`, `Runs` | `u32` row and column indices of a card's weight buffer [up: `prover/padding.h:9-26`] | Rows × columns of one buffer | 6.7 × 10^8 < 2^32 at Ultra [est: arithmetic] |
| `LongRows` | Lays a card's weights in long rows; `raise ValueError(f"{t} doesn't fit rows of {longest}")` when no row count divides a large tensor [up: `plan/commitments.py:114-118`] | The size of a tensor, not its rows | With `ENGINE`'s `weight_running = 5 << 28` [up: `functions/hybrid/rules.py:41`], `across` and `limbs = 4` [up: `functions/exact/rules.py:119`], a run is 5 × 2^25 a card and `longest = run // limbs` = 5 × 2^23 [up: `plan/commitments.py:106,109`]. Ultra's 671,088,640 entries a card are 16 such rows of 512-place multiples, so the tensor fits [est: our reading of `:114-118`; not planned] |

**Added after the soundness review: thresholds at 2^19**, the new per-card size, which the search above did not look for. Each one we opened chooses a path or a chunk size, and a no takes another branch; none refuses [est: our reading]:

| Candidate | What it is | Verdict |
|---|---|---|
| `MOST_ADDED = 1 << 19` [up: `prover/gram.cu:19`] | "rows of L that go through totals" | A path choice |
| `SMALL = 1 << 19` [up: `prover/product.cu:30`] | The prover's own, not `plan/advice.py`'s: "so few entries are left to the general rounds"; read at `:1417`, which also caps a product at 2^34 entries | A path choice; a card's routed table is at most 2^19 × 2^11 = 2^30 under the Lean bound [est: arithmetic] |
| `> 1 << 19` [up: `prover/sumcheck.cu:773`] | A size test that returns false | Another branch |
| `CHUNK = 1 << 19` [up: `prover/foldrows.cu:17`] | A chunk size | Not a limit |
| `outputs < (c.toy() ? 4 : 1 << 19)` [up: `prover/varying.cu:55`] | Below 2^19 outputs this path is not taken | Another branch |

Since several paths switch exactly at 2^19, a run past 2^18 rows a card is untested ground: RFC 0014 should step a toy past it (open with RFC 0006 test 4).

**Nothing at 2^18 rows, or 2^21 entries, reads the routed expert tables** in the code read [est: our reading]. The checks look like the tested envelope rather than a protocol limit. The dense route's own edge, 256 experts beside hidden 8192 (exactly 2^18), sits in upstream's tests [up: `tests/takes.py:207`], and the hybrid edge 1024 × 2048 = 2^21 [up: `tests/takes.py:226`]. Neither is a run at that size: `spec/TAKEN.md:46` lists "Mamba2, latent experts and both at 1K" in bf16 under test keys, and `WIDE` has 512 × 2688 ≈ 2^20.4 [up: `functions/hybrid/rules.py:23-38`].

**What the reading does not cover.** Upstream's planner was not run, so its first refusal at Ultra's sizes is unknown. RFC 0006's day 3–4 dry run was not done: this session may not run upstream code. RFC 0007's planner dry run (#24) is where a hidden limit would show. The prover's own memory plan for 2.68 GB of expert weights a card a layer is [RFC 0009](../../rfcs/0009-prover-memory-plan.md)'s.

## 3. Decision: Plan A, provisional

| Plan | Change | Evidence for | Evidence against |
|---|---|---|---|
| **A** (chosen) | `takes.py:32` to `2**22`; `DslWalkFloats.lean:110` to `2 ^ 19`, with its message | §2: no fixed-size structure found; no theorem reads `cards` [up: `lean/KL/Walk.lean:34`]; kernels are 64-bit | Not run past 2^18 rows a card; the planner's behaviour is read, not seen |
| B | Two tables a card, `axes(keeper=cards, half=2, member=pool // cards // 2)` | Keeps every check | New matrix names, a changed `gathered` and one more sum-check a layer, for a limit that §2 did not find |

Plan A is the smaller change, and §2 gives no reason for Plan B. It stays provisional until RFC 0006 test 4 (a toy at Ultra's MoE widths) and RFC 0007's planner dry run pass. If either refuses on a structure tied to a card's expert rows, Plan B is the fallback, and this note gets the structure's file and line.

The fork series `[rfc0006 3/4]` implements Plan A. It also moves upstream's edge pair in `tests/takes.py` (1024 × 2048 taken, 1024 × 2176 refused [up: `tests/takes.py:226`]): under 2^22 the refused side would be taken, so the pair becomes 1024 × 4096 taken and 1024 × 4224 refused. It also adds Ultra's own pair, 512 × 5120 taken and 1024 × 5120 refused [est: not run].

## 4. R2: tables indexed by `fellow` or `band` (tag 146)

`fellow : Var := ⟨E.shared - 1, 146⟩` and `band : Var := ⟨E.shared / 32 - 1, 146⟩` [up: `lean/KL/MixExperts.lean:46-47`]. At shared = 2^14 their tops are 16383 and 511; at Ultra's 10240 they are 10239 and 319 [est: arithmetic].

- In `lean/KL`, the number 146 marks a `Var` only there. Its other uses are an error exponent (`1 / 2 ^ 146`, e.g. `lean/KL/FinalSystem.lean:167`) and a site's `first` offset (`lean/KL/Bf16Rules.lean:112,133`, against `site`'s signature at `:56`) [up].
- `fellow` and `band` are read by `fellows = [.on [E.band, inch]]` and the shapes of `shared_up` and `shared_down` [up: `lean/KL/MixExperts.lean:49,52-53`], by `common`'s index `32 * e E.band + e inch` [up: `lean/KL/MixExpertsForced.lean:11`; `MixExpertsTotal.lean:99`], and by `blank_ok`'s simp set [up: `MixExpertsTotal.lean:139`]. Each sizes its axis from the top. None has a fixed size.
- Fixed bounds on a `Var`'s top elsewhere: `a.1.top < 2 ^ 16` in `formed` [up: `lean/KL/CcView.lean:29`]; `x.top < 2 ^ 126` for one-hot rules [up: `lean/KL/Rule.lean:624,629,633`]; and `v.top < 20000` in a search heuristic [up: `lean/KL/EvenGuide.lean:96`]. All three admit 16383.
- Python: `S = axes(s1=c["shared"] // 128, s2=2, s3=2, s4=32)` [up: `functions/hybrid/experts.py:42`] takes s1 = 80 at 10240 and 128 at 16384. `WIDE`'s 5376 already has s1 = 42, which is no power of two. The lift word reads `self.S[-1]`, which stays 32 [up: `:63`].
- Kernels: shared sums enter `Product` as inputs (`shared_down`) or outputs (`shared_up`) [up: `functions/hybrid/experts.cu:206-237`], within `inputs <= 32768 && outputs <= 49152` [up: `functions/exact/product.cu:403`]. At shared 16384 beside width 8192, `takeRows`' dynamic shared memory is about 84 KB against the 168 KiB that `:416` allows [est: our arithmetic of `:427-428`].

**Finding:** no table of a fixed size reads `fellow` or `band`, and nothing else found caps shared below 2^14 [est: our reading; not built].

## 5. Other findings for the series

- `Experts.ok`'s shared conjunct is read once, as `ok.2.2.2.2.1` in `MixExpertsTotal.total`'s `size` [up: `lean/KL/MixExpertsTotal.lean:163`]. `C.fine` and `ok` are elsewhere projected only to `.1`, `.2.1` and `.2.2.1` [up: `lean/KL/MixExpertsVals.lean:66,72,110,115`; `MixExpertsTotal.lean:20,111,115,140`]. Changing the literal 2^13 to 2^14 keeps the conjunct order, so no projection moves.
- `size`'s closing goal is `↑(2 ^ 11) * (2 ^ 128 * 2 ^ 128) + 2 ^ 56 * (↑(2 ^ 14) * (2 ^ 30 * 2 ^ 128)) ≤ 2 ^ 272`, after the `sum_le`, `mul_le` and `add_le` of `lean/KL/Bf16Sizes.lean:25-28` and `Short`'s 2^128 (`:13`) [up]. That is 2^267 + 2^228 ≤ 2^272, the same shape as before, and the file sets `exponentiation.threshold 1200` [up: `MixExpertsTotal.lean:5`] [est: our reading; not built].
- Every Lean edit changes the sum of the sources that `lean/README.md` states and that `lean/tools/check.sh` compares [up: `lean/tools/check.sh:15,32`]. The same sum is in `run/lean.sums` [up: `run/lean.sums:2`], a file of the listed keys that the fork may not change (RFC 0002 §3). `tests/lean_sums.sh` therefore refuses the fork's tree [up: `tests/lean_sums.sh:6`] until our own keep lists it ([RFC 0011](../../rfcs/0011-lean-keep-listing-and-trust.md)).
- An `ULTRA_WIDE` frame that keeps `WIDE`'s gated half in all 64 layers of all four kinds would hold about 3.75 × 10^10 weights a layer and 2.40 × 10^12 in all. That is past `51 * LAYER` = 1.33 × 10^12 [up: `functions/exact/takes.py:19,45`; est: our hand copy of `functions/exact/format.py:70-78`]. Without the gated half, as in Ultra's text (`examples/nemotron-ultra.model`, series 2), the total is about 7.35 × 10^11 [est]. Lean's per-layer check `Z.width * (3 * Z.neurons * (Z.experts + 2) + 256 * (Z.heads + Z.sources)) ≤ 27000000000` gives 26,289,897,472 at `WIDE`'s heads 48 and sources 8 [up: `lean/KL/DslWalkFloats.lean:105`; est: arithmetic]. Shrinking the gated half is [RFC 0010](../../rfcs/0010-ultra-specs-and-keys.md)'s.

## 6. Corrections to RFC 0006

- Test-plan item 1 says the `tests/takes.py` rows run "against the `ULTRA_WIDE` shape". They don't: `told` derives the frame from the edited text [up: `tests/takes.py:135-138`; `statement/floats.py:109-127`]. The rows test the bounds, not a named shape.
- Item 1 calls Ultra's pair "upstream's row 226 moved up one power of two". Row 226 itself must move too: its refused side, 1024 × 2176, is taken under 2^22 (§3).
- §3 cites the `_ < (2 : ℚ) ^ (267 : ℕ)` step at `MixExpertsTotal.lean:112`. It is at `:111` [up].
- RFC 0007's citation of `scan.py:42` for the 256-head refusal: the check `c["scan_heads"] * CHANNELS < 2**14` is at `functions/hybrid/scan.py:43` [up].
