# 05 — The Mamba spike: what `heads < 256`, `d_inner < 2^14` and "16 a group" protect

| | |
|---|---|
| Date | 2026-12-20 |
| Question | RFC 0005's three spike questions. **R2:** why is `functions/hybrid/scan.py`'s d_inner bound strict, and is `<= 2**14` safe? **R1:** does any proof use the strictness of `Scan.ok`'s `heads < 256`, and does any table or radix cap a variable's top below 512? **R3:** is the output of `addStates` additive modulo the field across two passes over member halves (option (c))? |
| Answer | **R2:** no 14-bit channel index, sentinel or word layout lies behind the strict bound. It restates Lean's old `heads < 256`, so `<= 2**14` is taken. **R1:** ten proofs read the predicate's fourth conjunct. Every one of them needs only `members < 256` or d_inner ≤ 2^14, and six of them sit in files that RFC 0005 did not list. No table or radix caps the seat below 512, and `Scan.ok` already admitted the seat's top of 511 from 193 heads. **R3:** yes. `joined` returns the residue modulo the drawn prime q of an exact integer, and the reference sums over members modulo q, so two passes added modulo q equal one. Option (c) is implemented. It also found a fourth Python check of 16 a group, in `statement/members.py`, that the RFC did not list. All of this is reading, not running: no Lean, CUDA or upstream test ran. |
| Upstream | FlashProve 0.20.0 at `c0b901329435f3060a9b98720529ef1d5575ae69`, read only. No upstream script, test, build or Lean ran. |
| Fork | The decisions are written as `[rfc0005 1/3]` to `[rfc0005 3/3]` on `ultra/0.20.0` (base: the queue's `[rfc0007 1/1]`). They are **written, not run**: no `lake build`, no `nvcc`, no `tests/takes.py`. |
| Evidence tags | As in [AGENTS.md](../../AGENTS.md#evidence-standard-non-negotiable). `[up]` upstream file and line at the pin; `[est]` our reading or arithmetic, with its assumptions beside it |

This note is the spike of [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md) (risks R1 to R3 and its spike plan), tracker issue #37. It follows [research/03 §3.2–3.3](03-limits-and-gaps.md#32-b2-256-heads-d_inner-16384). Where this note and the RFC differ, §5 lists the differences.

## 1. R2: the strict d_inner bound in Python

The bound:

```python
            and c["scan_heads"] * CHANNELS < 2**14
```
[up: `functions/hybrid/scan.py:43`, with `CHANNELS = 64` at `functions/hybrid/scan_format.py:10`]

The RFC and research/03 cite it as `scan.py:42`. Line 42 is the step `c["scan_heads"] % (2 * c["groups"]) == 0`, and the d_inner bound is the next line [up: `functions/hybrid/scan.py:42-43`].

**It is the same bound as Lean's old `heads < 256`.** heads × 64 < 2^14 holds exactly when heads < 256 [est: arithmetic]. Lean's `ok` had `K.heads < 256` [up: `lean/KL/MixScanRules.lean:22`], and the Python check holds for the same counts.

**What we looked for, and did not find** [up, each read at the pin]:

| Candidate | What it is | Bound by d_inner? |
|---|---|---|
| `WHOLE = 14` | "A row of B or C counts the least unit, from 2^GRID on, that leaves it under this power of two" (`scan_format.py:12`) | No: a magnitude of B and C rows, which have 128 states, not d_inner channels |
| `WHOLE_BITS = 14` | the same constant on the card (`scan.cuh:10`), checked against the config (`scan.cuh:25`) | No, as above |
| a channel index in a word | `grep` of `scan*.py`, `scan*.cu`, `scan*.cuh` for `2**14`, `1 << 14`, `16384`, `0x3fff`, `16383`, and 13 to 16-bit shifts. The hits besides `scan.py:43` are `0x7fff7fff`, which clears bf16 sign bits (`scan.cu:121`), and 16-bit halves of packed bf16 pairs and of the key list, whose upper half is an exponent (`scan.cu:122-130,251-275`; `CALLS.md:32`) | No |
| the conv's width | `REQUIRE(job.width == (floored ? 2 * STATES * job.s.groups : CHANNELS * job.s.heads) …)`, an `int` (`scan_linear.cu:144`) | No word cap |
| the seat table | `side1 = ceil(heads / 64), side2 = 4, side3 = 32` (`scan.py:144`); `range(2 * size(self.heads))` mapped onto it (`scan.py:162`); upper seats `// size(self.heads) == 1` (`scan.py:165`); margins padded by `-2 * heads % 128` (`scan_model.py:83`) | No: 512 seats hold 512 values at 256 heads, with no padding, the same exact fit as 128 heads (256 in 256) [est: arithmetic] |
| `exact_norm`'s width | the group norm's width is members × 64 (`scan_model.py:202`) | No: 2,048 at Ultra |

**Decision:** `scan.py:43` becomes `<= 2**14` (`[rfc0005 3/3]`).

**An adjacent limit, not R2.** Several scan kernels index a card's values in `u32`:
- `joinAndGate`: `i = (token * job.s.heads + head) * CHANNELS + 4 * lane` [up: `functions/hybrid/scan.cu:237`];
- the conv: `first = token * job.width + column` [up: `functions/hybrid/scan_linear.cu:40`].

These stay below 2^32 only while a call's tokens × heads × 64 < 2^32. That is under 2^18 tokens a card at 256 heads, against 2^19 at 128 [est: arithmetic, assuming one call covers `s.tokens()` = slots × positions of a card, `scan.cuh:27`]. Ultra's key plan must stay under it. It belongs to [RFC 0009](../../rfcs/0009-prover-memory-plan.md), and nothing here changes it.

## 2. R1: who reads `Scan.ok`, and the seat

`ok` before and after (`[rfc0005 1/3]`):

```lean
def ok : Bool := 0 < K.groups ∧ 0 < K.members ∧ K.groups * K.members = K.heads ∧ K.heads < 256
def ok : Bool := 0 < K.groups ∧ 0 < K.members ∧ K.groups * K.members = K.heads ∧ K.heads ≤ 256 ∧ K.members < 256
```
[up: `lean/KL/MixScanRules.lean:22`, the first line]

`members` is `K.heads / K.groups` [up: `lean/KL/MixScanF.lean:55`]. The search covered:
- every `of_decide_eq_true` on a `Scan.ok`, a `K.scan.ok`, `S.scan.ok` or `C.sized`;
- every projection `.2.2.2` from one;
- every use of `Scan.wide`.

It spanned all of `lean/KL` [est: a grep-based search; a missed use would show as a build error, which is why `lake build` remains test 1 of the series].

### 2.1 Every reader of the fourth conjunct

| Reader [up] | What it read | What it needs | Edit in `[rfc0005 1/3]` |
|---|---|---|---|
| `MixScanTop.lean:15-16` `wide` | `l : heads < 256`, through `omega` | width < 2^14 from members < 256; d_inner ≤ 2^14 from heads ≤ 256 | pattern gains a component; third conjunct `≤` |
| `MixScanTop.lean:45` `mb`, in `blank_fits` (`:42`) | heads < 256, to get members < 256 | members < 256 for `y₁ y₂ : ∀ m < 256` (`:47-48`) | taken from the fifth conjunct directly |
| `MixScanTop.lean:98` `total.size` | `(wide ok).2.2.le` | d_inner ≤ 2^14 | `.le` dropped |
| `MixScanFill.lean:98` `wd` | heads < 256, to get width < 2^14 | members < 256 | from the fifth conjunct |
| `MixLine.lean:71` `spares` | `(Nat.div_le_self ..).trans_lt (…).2.2.2` | members < 256 | `.2.2.2.2` |
| `MemberBf16Bounds.lean:104` `scan_in` | `a₄ : heads < 256` | none found strictly; `spans` and `omega` see the context | `a₅` added beside `a₄` |
| `SaysHoused.lean:41-47` `housed` | `a₄` with `Nat.div_le_self`, for width < 2^14 (`:47`) | members < 256 | `a₅` added |
| `MemberBf16Forms.lean:69` `blankM_ok` | `change S.heads < 256 at q` | members < 256: the epsilon's bf16 mantissa | `change S.heads / S.groups < 256` |
| `MemberBf16Lay.lean:172-174` `mixed` | the same `change` | members × 64 < 2^16 | the same |
| `MemberBf16Seen.lean:91-93` `Fits.mamba` | `few : S.heads < 256 := (…).2.2.2` | members × 64 < 2^16 | `few : S.heads / S.groups < 256 := (…).2.2.2.2` |

Readers that do **not** read it, and need no edit:
- `MixScanFill.lean:21`, `MixScanWalk.lean:28,73` destructure `⟨g0, m0, hm, -⟩`, which drops the bound;
- `MixScanForced.lean:32,140` read `.2.1` and `.1`;
- `CardsSays.lean:334` reads `.2.2.1`;
- the users of `wide.1` and `wide.2.1`: `MixScanTop.lean:26,30,53,90`, `MemberBf16Bounds.lean:98,103`, `MemberBf16Facts.lean:46`.

`MemberBf16Placed.lean:30` decides `ok` for the default sizes `⟨1, 1, …⟩` (`MemberBf16Text.lean:16`), which pass both forms.

None of these needs `heads < 256` beyond `members < 256` and d_inner ≤ 2^14 [est: reading of each proof]. `Mamba2.InBounds`, the bf16 spec's bound, has no bound on heads at all [up: `lean/KL/EvalBoundsBf16.lean:65-78`]. Where the edited `omega` and `change` steps could still fail is listed in the series' report, not here.

### 2.2 The seat and `"scan/upper"`

`seat`'s top is `(K.heads + 63) / 64 * 128 - 1` [up: `MixScanRules.lean:21`]. It is 511 for every count from 193 to 256 [est: arithmetic]. `ok` already admitted 193 to 255, so every theorem that holds for all `K` with `ok` already covers a top of 511.

Two places tie heads to the seat:
- **The radix.** `marginSum` ties `radix (which :: K.heads')` to `seat` [up: `MixScanRules.lean:71`], and `seat_val` sums over `range (2 * K.heads)` [up: `MixScanWalk.lean:27-29`]. At 256 heads that is exactly 0 to 511.
- **The table.** `"scan/upper"` is `k / K.heads = 1` over `[K.seat.top]` [up: `MixScanRules.lean:32`; `MixScanSums.lean:41`]. At 256 heads it marks 256 to 511, with no padding seat.

The walk's arithmetic over seats, `(by simp; interval_cases c <;> omega)` and `K.heads + … ≤ K.seat.top` [up: `MixScanWalk.lean:79-96`], runs after `⟨g0, m0, hm, -⟩` has dropped the heads bound (`:73`). So it never used it [est: reading]. No table or radix in the scan caps a top below 512 [est: reading of `MixScanRules.lean:12-32` and the Python seats of §1].

## 3. R3: `addStates` in two passes

**What it computes.** For each slot, group, state and position, `addStates` sums key × B over the group's members [up: `functions/hybrid/scan_folds.cu:56-95`]:
- A team holds `OWN = 4` members in `i64 sums[OWN][WINDOWS][4]` (`:12,61`).
- `all(k)` adds them (`:82`).
- The teams' partials add into `words[4]` (`:86-90`).
- The result `out[…] = joined(words)` (`:91`) is an `Fe` modulo the drawn prime q, since the file defines `MOD_Q` (`:5`).

The call documents the same: "on (token, group, state), the sum over members and keys of weight, window, 2^e, x and B" [up: `functions/hybrid/CALLS.md:38`].

**`joined` is a residue.** It forms `low = w0 + w1·2^32` and `high = w2 + w3·2^32 + (low >> 64)` in `i128`. It passes them to `reduceSigned` [up: `scan_folds.cu:50-53`], "(low + top · 2^128) mod q … for a top of either sign, under 2^58 in size" [up: `prover/prime.h:53,59-63`]. So `joined(w)` ≡ Σ_k w_k 2^(32k) (mod q). Its top, `high >> 64`, is under 2^32 in size for any i64 words [est: arithmetic], well inside 2^58.

**So two passes add.** Each member's sums depend only on its own keys and jumps and on the group's B [up: `scan_folds.cu:64-80`]. Split the members into two disjoint sets, and let w and w′ be their word sums. Then joined(w) + joined(w′) ≡ Σ_k (w_k + w′_k) 2^(32k) (mod q). That is the residue of the one-pass integer, and `Fe`'s `+` is addition mod q [up: `prover/prime.h:51`]. The reference takes the same sum modulo q: `by_group = (…).sum(2) % q` [up: `functions/hybrid/scan_model.py:225-232`]. So two passes match it exactly [est: reading].

**What changes in the kernel** (`[rfc0005 2/3]`) [ours: `fork/patches/0010`, the queue's `scan_folds.cu:12,57,94,140,146-147`; the launch is at the pin's `scan_folds.cu:143`, up]:
- `addStates` takes a `base`. A pass loads the members from `base` and zeroes those past `s.own`, as the old kernel zeroed those past 16. A pass with `base > 0` adds `joined(words)` to the `out` that the earlier pass wrote.
- The launch, which is in `scan_folds.cu:143` and not in `scan.cu`, loops `base` over 0 and 16.
- `REQUIRE` takes `s.own <= PASSES * OWN * TEAMS`, which is 32.
- Each pass sums at most 16 members into the same i64 words as before. So no accumulator's range changes, and no new overflow argument is needed. Option (a)'s would be needed [up: `scan_folds.cu:86-90`; RFC 0005 §4].
- At 16 members or fewer there is one pass, and `out` is written as before.

**The rest of the scan at 32 members.** RFC 0005 §4's audit of `scan.cu` holds at the pin: its loops and grids over `s.own` are generic [up: `functions/hybrid/scan.cu:118,138,186,224,236,365-391`]. `scan_steps.cu` and `scan_linear.cu` do not read `own` [est: grep].

**A fourth check of 16 a group.** `statement/members.py` refuses a member of a class with `get(x, "heads") <= 16 * get(x, "groups")`, "Mamba2's heads / groups is even, up to 16", for every scheme [up: `statement/members.py:112-113`]. `fits_family` applies it [up: `:140`], and it is reached when a source is lowered like a class [up: `statement/sources.py:411-412`]. Lowering Ultra's source like a bf16 class would be refused there. `[rfc0005 3/3]` raises it to 32 for bf16 and keeps 16 for `int_hybrid`, whose route RFC 0005 leaves alone [up: `lean/KL/Walk.lean:36`].

## 4. What the series changes, by bound

| Bound | Before [up] | After (`[rfc0005 k/3]`) | Level |
|---|---|---|---|
| `Scan.ok` | `heads < 256` (`MixScanRules.lean:22`) | `heads ≤ 256 ∧ members < 256` (1/3) | lean-proved |
| `wide` | `groups × width < 2^14` (`MixScanTop.lean:15`) | `≤ 2^14` (1/3) | lean-proved |
| walk message | "heads under 256, a multiple of groups" (`DslWalkFloats.lean:96`) | "heads up to 256, under 256 a group, a multiple of groups" (1/3) | lean-proved list, text only |
| `cards` | `S.heads ≤ 16 * S.groups` (`DslWalkFloats.lean:109`) | `32 *` (2/3, with the kernel) | lean-checked |
| `addStates` | `s.own <= OWN * TEAMS` (`scan_folds.cu:137`) | `<= PASSES * OWN * TEAMS`, two passes (2/3) | kernel |
| `takes.py` heads | `("Mamba2.heads", 8, 8, 248)` (`takes.py:15`) | `…, 256` (3/3) | python |
| `takes.py` a group | `heads <= 16 * groups` (`takes.py:31`) | `32 *` (3/3) | python |
| `scan.py` d_inner | `< 2**14` (`scan.py:43`) | `<= 2**14` (3/3) | python |
| member rule | 16 a group (`statement/members.py:113`) | 32 in bf16, 16 in `int_hybrid` (3/3) | python |

`tests/takes.py` gains RFC 0005's two rows on `tests/unseen/mixed.model`, whose Mamba line reads `heads = 24, head_dim = 64, state = 128, conv = 4, groups = 2` [up: `tests/unseen/mixed.model:22`], so the RFC's regex matches it. The row `("mixed", "groups = 2", "groups = 12", "groups = 1", "groups")` [up: `tests/takes.py:224`] would now take 24 heads in one group. Its refused side becomes `groups = 5` (24 is not a multiple of 10). `tests/scan_calls.py` takes `OWN` from the environment, for RFC 0005 test 3's cases.

## 5. Where RFC 0005 differs from the pin

- The d_inner assert is `scan.py:43`, not `:42`.
- `mb` is in `blank_fits` (`MixScanTop.lean:42-45`), not in `forced`. `total.size`'s cast is at `:98`.
- The consumers of `ok`'s fourth conjunct are ten, not five. RFC 0005 §1 did not list `MixScanFill.lean:98`, `MixLine.lean:71`, `SaysHoused.lean:41`, `MemberBf16Forms.lean:69`, `MemberBf16Lay.lean:172`, `MemberBf16Seen.lean:91` or `MemberBf16Bounds.lean:104`. All take the new conjunct with an edit of one line (§2.1).
- `addStates` is launched in `scan_folds.cu:143` (`CALL(scan_states)`), not in `scan.cu`.
- RFC 0005 §3's list of Python checks lacks `statement/members.py:113` (§3).
- RFC 0005's test-plan rows need no `ULTRA_WIDE` shape: `tests/takes.py` derives texts, not shapes [up: `tests/takes.py:135-139`]. The existing 24-heads-in-one-group row must change with them (§4).

## 6. What is still open

All of it is unrun. These would refute it:
1. `lake build KL.MixScanTop KL.MemberBf16Bounds KL.MemberBf16Facts KL.DslWalkFloatsOk KL.MixLine KL.SaysHoused KL.MemberBf16Seen KL.MemberBf16Lay KL.MemberBf16Forms`, then `bash lean/tools/check.sh` (134 min, 38 GB [up: `lean/RUNS.md:222`]).
2. `tests/scan_calls.py` write and check with `OWN` ∈ {2, 4, 16, 18, 30, 32}, against `scan_model.py`.
3. `python3 tests/takes.py`.
4. The u32 index limit of §1, checked against RFC 0009's batch plan.
5. RFC 0005 tests 4 and 5 (toys at 256 heads; the full check).
