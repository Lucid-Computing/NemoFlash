---
name: lean-bound-change
description: Use when a size bound that FlashProve's Lean development enforces must be widened or changed, such as the Mamba heads, heads per group or shared-expert bounds of RFCs 0005 and 0006, or any lean/KL `ok` predicate or DslWalk* text bound. Also use to judge how much work such a change is before committing to it.
---

# Changing a bound in FlashProve's Lean

The work happens in the FlashProve fork (RFC 0002), at `third_party/flashprove` once RFC 0002 lands; until then, in a clone of the fork. Lean's verifier is what makes keys sound. A bound changed in Python but not in Lean gives keys that Lean refuses, and a bound changed in Lean without re-proof does not build. Both sides move together, or neither does.

## 1. Locate every use

Find the predicate, e.g. `lean/KL/MixExperts.lean:14` (`Experts.ok`), `lean/KL/MixScanRules.lean:22` (`Scan.ok`) or `lean/KL/DslWalkFloats.lean:84-113` (the text walk's bounds). Then find everything that depends on it:

```
cd <fork>/lean
grep -rn "Experts.ok\|\.ok\b" KL/Mix*.lean | head -50          # who unfolds or uses the predicate
grep -rn "2 \^ 13\|8192\|< 256\|≤ 16\b\|16 \*" KL/Mix*.lean KL/DslWalk*.lean
grep -rln "MixScan\|MixExperts" KL readable lean-spec 2>/dev/null
```

Also grep the twins: `readable/Protocol` (listed keys' text), `lean-spec/`, and `reference/bf16_mixed.py`. `THIRD_PARTY.md:18` names where the hybrid constants live.

Then build a table of every use, with its file and line, and a guess at its kind:
- **(a)** the bound is only checked;
- **(b)** it feeds a range lemma (e.g. `MixScanSizes.lean:77`, `n ≤ 16384` → `2^188`);
- **(c)** it fixes a representation: a seat or one-hot width, bits of a word, a `Var` size like `seat : ⟨(K.heads + 63) / 64 * 128 - 1, 119⟩`.

Kind (c) is the costly one: it changes tables and constraints, and therefore the planner and the kernels too.

## 2. Change and re-prove

1. Change the predicate to the new bound. Prefer the **smallest** bound that serves the target (state why in the RFC).
2. Rebuild:
   ```
   lake build
   ```
   This takes about 68 min on 46 threads, plus 24 GB of disk and 13 GB for Mathlib [up: `lean/README.md:46`]. Run it in the background with a log (`full-size-run` skill, section 3).
3. Fix every broken proof by proving it. **Forbidden:**
   - `sorry`, `admit` or new `axiom`;
   - `native_decide` where the file didn't already allow it;
   - weakening a theorem's statement;
   - adding hypotheses to a top-level soundness theorem.

   If a proof can't be repaired, stop and report the obstruction with the goal state.
4. Run the full check:
   ```
   bash tools/check.sh
   ```
   That is 134 min, 38 GB, 3,428 files and 121,410 theorems [up: `lean/README.md:46`; `lean/RUNS.md:222`]. It also checks the axiom list.

## 3. Move the Python side in step

- `functions/hybrid/takes.py` `SIZES` and `refusals()`.
- `spec/TAKEN.md:42`.
- Any planner sizing (`functions/hybrid/rules.py` shapes) and kernel layout constants found in step 1.
- `tests/takes.py`, which checks both sides of each TAKEN limit: add cases at the new edge and one past it.
- Raise the rules version in `functions/versions.py` [up: `ARCHITECTURE.md:61-65`].

## 4. Show it works on a toy

1. Draw a made-up member at the new edge: `./fp draw` plus `index --unkept` plus `commit --drawn`, on CPUs (`upstream:guide/your-model.md:69`).
2. Run `run/lean.py keep PK --own` on its key. Lean must keep it.
3. Run one past the edge. Both Python and Lean must refuse it.

## 5. Update this repo

- `configs/flashprove-limits.json`: move the entry's bound, and set `where` to the fork commit and the RFC.
- `tests/test_tools.py`: the expected `OVER` set for Ultra shrinks. The test must change in the same commit.
- The RFC's acceptance section: link the logs of `lake build`, `check.sh` and the toy keep.

## Checklist

- [ ] Every use of the bound found and classified (a/b/c)
- [ ] Predicate changed; smallest sufficient bound; reason in the RFC
- [ ] `lake build` green; no sorry, axioms or weakened statements
- [ ] `lean/tools/check.sh` green (log linked)
- [ ] readable/, lean-spec/ and reference/ twins updated or proven unaffected
- [ ] Python `takes.py`, `TAKEN.md`, shapes and kernels in step; `tests/takes.py` covers both sides
- [ ] `functions/versions.py` raised
- [ ] Toy at the edge kept by Lean; toy past the edge refused
- [ ] `configs/flashprove-limits.json` and `tests/test_tools.py` updated
- [ ] `soundness-reviewer` agent run on the diff and the RFC
