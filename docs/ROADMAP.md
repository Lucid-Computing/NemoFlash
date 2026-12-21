# Roadmap

This is the mirror of the GitHub issue tracker: the epic [#3](https://github.com/AbdelStark/NemoFlash/issues/3), one epic for each SPEC §9 milestone, and the tasks under them, each with the tasks it waits on. The issues are the live state; this file is the plan as it was filed (2026-12-20). When the two disagree, the issues win and this file is fixed.

Kinds:

- **paper**: can be written and unit-tested without GPUs, a Lean build or weights.
- **run**: needs P1, P2 or P3, a Lean build or the checkpoint. It is a real run with an RFC 0016 manifest, and `tools/pipeline.py` lists its command.
- **decision**: a maintainer's decision or action.

Milestones M1 and M2 run in parallel (SPEC §9), so a task can wait on one in the other.

## Milestones

| Milestone | Epic | Gate (SPEC §9) |
|---|---|---|
| M0 Foundations | [#4](https://github.com/AbdelStark/NemoFlash/issues/4) | Repo, CI, fork and submodule pinned. Upstream routes 1-4 reproduced; route 5 on Super hidden-bf16 at 1K on P1, within 15% of upstream's 627 tok/s/H100 scaled to H200. |
| M1 Ultra on paper | [#5](https://github.com/AbdelStark/NemoFlash/issues/5) | Ultra source text lowers; ./fp check passes with Python bounds lifted; start.py member reads Ultra; HBM and disk plan accepted; mini-Ultra toys at 2-7 layers CPU = GPU. |
| M2 Proofs widened | [#6](https://github.com/AbdelStark/NemoFlash/issues/6) | Lean predicates B2 and B4 widened and re-proved; B3 kernel re-tiled; B5 capacity raised; lean/tools/check.sh green; toys at bound edges kept by Lean. |
| M3 First light (1K) | [#7](https://github.com/AbdelStark/NemoFlash/issues/7) | S1, S2 at 1K; calibration (RFC 0008) done. |
| M4 Measure | [#8](https://github.com/AbdelStark/NemoFlash/issues/8) | S3, S4, S5. |
| M5 8K | [#9](https://github.com/AbdelStark/NemoFlash/issues/9) | S6: ultra-bf16-8K passes S1 and S2. |
| M6 Release | [#10](https://github.com/AbdelStark/NemoFlash/issues/10) | Fork tagged; listed keys; client builds reproducible; docs complete; S7. |

## M0 Foundations

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#11](https://github.com/AbdelStark/NemoFlash/issues/11) | Create the fork repository and move the patch queue into it | decision | 0002 | - | - |
| [#12](https://github.com/AbdelStark/NemoFlash/issues/12) | Mount the fork at third_party/flashprove and check its merge base in CI | paper | 0002 | #11 | check written (`fork.py submodule`); the fork does not exist yet |
| [#13](https://github.com/AbdelStark/NemoFlash/issues/13) | Fork CI: lint, quick, sums, lean, slow and gpu jobs | paper | 0002, 0014 | #11 | written, not run: series 1, `[rfc0002 2/2]` |
| [#14](https://github.com/AbdelStark/NemoFlash/issues/14) | OpenMDW-1.1 licence text in the fork and a licence review of published artefacts | decision | 0002 | #11 | - |
| [#15](https://github.com/AbdelStark/NemoFlash/issues/15) | Provision P1, P2 and P3 and pass RFC 0003's acceptance checks | run | 0003 | - | - |
| [#16](https://github.com/AbdelStark/NemoFlash/issues/16) | R0 machine check and R1 build on P1 and P2, with manifests | run | 0016 | #15, #11, #19 | - |
| [#17](https://github.com/AbdelStark/NemoFlash/issues/17) | Rung 2: upstream quick.sh and slow.sh green on the unmodified fork | run | 0014 | #16 | - |
| [#18](https://github.com/AbdelStark/NemoFlash/issues/18) | M0 gate: upstream route 5 on Super hidden-bf16 at 1K on P1 | run | 0003, 0014, 0016 | #16 | - |
| [#19](https://github.com/AbdelStark/NemoFlash/issues/19) | Pipeline driver: runbooks R0-R8 as one ordered, resumable plan over manifests | paper | 0016 | - | written: `tools/pipeline.py`, `ops/RUNBOOKS.md` |

## M1 Ultra on paper

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#20](https://github.com/AbdelStark/NemoFlash/issues/20) | RFC 0004: run/setup.py --pinned FILE refuses a checkpoint that fails its SHA-256 list | paper | 0004 | - | written; CPU test ends ok: `tests/ultra_config.py` checks the pin rule (`unpinned`) on stub files (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20); `run/setup.py --pinned` itself not run: `[rfc0004 4/5]` |
| [#21](https://github.com/AbdelStark/NemoFlash/issues/21) | RFC 0004 tests 5-7: dtypes, MTP aside and frame names on stub safetensors headers | paper | 0004 | - | written; CPU tests end ok: `tests/ultra_config.py` tests 5-7 on stub safetensors heads (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20): `[rfc0004 5/5]` |
| [#22](https://github.com/AbdelStark/NemoFlash/issues/22) | RFC 0004 test 8: check the pin on the real download on P1 | run | 0004 | #15, #20 | - |
| [#23](https://github.com/AbdelStark/NemoFlash/issues/23) | RFC 0010: ./fp lower Ultra's source and ./fp check it; upstream refuses on B1-B5 alone | run | 0010, 0004 | #11, #17 | run on CPU, not P1: `tools/m1.py all` passes (lowered digest equal; pin refuses B1-B5 and memory alone); to repeat on the fork repository |
| [#24](https://github.com/AbdelStark/NemoFlash/issues/24) | RFC 0007: planner dry run of a 60-layer ULTRA_WIDE key | run | 0007 | #39, #44 | - |
| [#25](https://github.com/AbdelStark/NemoFlash/issues/25) | RFC 0007: 60-layer toy mu-60 from text to verdict, kept by Lean | run | 0007, 0014 | #24, #45 | - |
| [#26](https://github.com/AbdelStark/NemoFlash/issues/26) | RFC 0008: calibration statistics, decision rules, verdict and gain file, with tests | paper | 0008 | - | written: `tools/calibrate/` |
| [#27](https://github.com/AbdelStark/NemoFlash/issues/27) | RFC 0008: float32 layer-major reference forward with hooks | paper | 0008 | #26 | written; run on CPU at toy size: `tools/calibrate/parity.py` matches transformers 5.19's NemotronH (each block within 2.1e-6, argmax all equal); Nano on P3 not run |
| [#28](https://github.com/AbdelStark/NemoFlash/issues/28) | RFC 0008: the 2,000-text calibration corpus and its manifest | run | 0008, 0012 | #50, #15, #22 | - |
| [#29](https://github.com/AbdelStark/NemoFlash/issues/29) | RFC 0008: calibration run on Ultra and on Super (control); verdict.md and gains | run | 0008 | #27, #28 | - |
| [#30](https://github.com/AbdelStark/NemoFlash/issues/30) | RFC 0008: the converter takes reviewed gain_bits_by_layer.json | paper | 0008, 0004 | #26 | written; CPU test ends ok: `tests/ultra_gains.py` (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20); no conversion has met a gains file: series 7, `[rfc0008 1/1]` |
| [#31](https://github.com/AbdelStark/NemoFlash/issues/31) | RFC 0009: card-aware memory constants (NEMOFLASH_CARD_BYTES) | paper | 0009 | - | written; CPU tests end ok: `tests/ultra_card.py`, and `tests/host.py` with `NEMOFLASH_CARD_BYTES=150.2e9` (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20); its `prover/main.cpp` and `program.cpp` compile with upstream's Makefile (`tools/fork.py compile`, 2026-12-21; not linked, not run); the PK-digest test not run: series 6 |
| [#32](https://github.com/AbdelStark/NemoFlash/issues/32) | RFC 0009: additive room rule in hbm_estimate.py and the slot regression test | paper | 0009, 0010 | - | written: `hbm_estimate.py --room-rule additive` |
| [#33](https://github.com/AbdelStark/NemoFlash/issues/33) | RFC 0009: memory measurements M-1 to M-7 on toys at full width | run | 0009 | #31, #15, #39, #44 | - |
| [#34](https://github.com/AbdelStark/NemoFlash/issues/34) | RFC 0012 V1: Ultra's config resolves natively in the writer venv | paper | 0012 | - | run on CPU, passes: `tools/writer_v1.py` in upstream's hash-pinned writer venv (transformers 5.19.0, vLLM 0.32.0) gives 108 blocks in order, no remote code; no `hf_overrides` needed |
| [#35](https://github.com/AbdelStark/NemoFlash/issues/35) | Rung 4 items 1-2 on mu-2, mu-3 and mu-7 (check, draw, CPU = GPU) | run | 0014 | #39, #44, #40, #15 | `./fp check` of item 1 passes on CPU for every member (`tools/m1.py`); draws and CPU = GPU not run |
| [#36](https://github.com/AbdelStark/NemoFlash/issues/36) | RFC 0010 G3: index --hiding on a mini-Ultra toy | run | 0010 | #35 | - |
| [#37](https://github.com/AbdelStark/NemoFlash/issues/37) | RFC 0005 spike: why scan.py:42 is strict, the seat audit and joined's additivity | paper | 0005 | - | written: `docs/research/05-mamba-spike.md` |
| [#39](https://github.com/AbdelStark/NemoFlash/issues/39) | RFC 0005: Python bounds, the ULTRA_WIDE shape and tests/takes.py rows | paper | 0005, 0007 | #37 | written; CPU test ends ok: `tests/takes.py` (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20); bounds met by `./fp check` (`tools/m1.py`, 2026-12-21): `[rfc0005 3/3]` |
| [#42](https://github.com/AbdelStark/NemoFlash/issues/42) | RFC 0006 B5 spike: the per-card expert-row bound's consumer; plan A or B | paper | 0006 | - | written: `docs/research/06-b5-spike.md` (Plan A) |
| [#44](https://github.com/AbdelStark/NemoFlash/issues/44) | RFC 0006: Python bounds, the cards line and tests/takes.py rows | paper | 0006 | #42 | written; CPU test ends ok: `tests/takes.py` (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20); bounds met by `./fp check` (`tools/m1.py`, 2026-12-21): `[rfc0006 2/4..4/4]` |

## M2 Proofs widened

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#38](https://github.com/AbdelStark/NemoFlash/issues/38) | RFC 0005 B2: Scan.ok to heads <= 256 and members < 256; re-prove wide, forced and total | paper | 0005 | #37 | written and built, not run: `[rfc0005 1/3]`; all of `lean/` builds, the axioms walk passes and all 3,428 modules replay on a CPU container (RFC 0005's status); `check.sh` itself not run (#45) |
| [#40](https://github.com/AbdelStark/NemoFlash/issues/40) | RFC 0005 B3: addStates over member halves (option c) and the cards line | paper | 0005 | #37 | written and compiled, not run: `[rfc0005 2/3]`; `tools/fork.py compile` ok for sm_90a, `addStates` at 45,056 B static shared memory as at the pin; not linked, no GPU |
| [#41](https://github.com/AbdelStark/NemoFlash/issues/41) | RFC 0005: scan_calls.py at 32 members against scan_model.py on P3 | run | 0005, 0014 | #40, #15 | - |
| [#43](https://github.com/AbdelStark/NemoFlash/issues/43) | RFC 0006 B4: Experts.ok shared <= 2^14 and MixExpertsTotal.total.size | paper | 0006 | - | written and built, not run: `[rfc0006 1/4]`; `KL.MixExperts` builds and replays with the other 3,427 modules (RFC 0005's status has the run) |
| [#45](https://github.com/AbdelStark/NemoFlash/issues/45) | lean/tools/check.sh on the fork with series 4-5 | run | 0005, 0006 | #38, #43, #40, #15 | by hand, off P2: on a 15 GB container `check.sh` refused to start (16 GB); its sum, build, axioms and replay steps all pass by hand (3,428 modules replayed, exit code 0, 2026-12-21); `check.sh` itself on P2 still to run |
| [#46](https://github.com/AbdelStark/NemoFlash/issues/46) | RFC 0006: hybrid reference tests at Ultra's MoE widths (latent 2048) | run | 0006 | #44, #15 | - |
| [#47](https://github.com/AbdelStark/NemoFlash/issues/47) | Rung 4: every mini-Ultra member passes items 1-6; toys kept by Lean | run | 0014, 0011 | #35, #45 | - |

## M3 First light (1K)

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#48](https://github.com/AbdelStark/NemoFlash/issues/48) | RFC 0010: ultra-bf16 model, constraints and parameter texts in the fork | paper | 0010 | #39, #44 | written; `./fp lower` gives `ultra-bf16.model`'s digest and `./fp check` takes both texts on an H200's card, on CPU (`tools/m1.py`, 2026-12-21); no plan has met them: series 9 |
| [#49](https://github.com/AbdelStark/NemoFlash/issues/49) | Rung 5: tests/unseen/ultra text to verdict at full security | paper | 0014, 0010 | #48 | written, not run: `[rfc0010 2/2]` |
| [#50](https://github.com/AbdelStark/NemoFlash/issues/50) | RFC 0012: writer-ultra patch (KV cache cap, seats) | paper | 0012 | - | written; CPU test ends ok: `tests/ultra_writer.py` (upstream's `PYTHONPATH=.:tests`, an unprivileged account, 2026-12-20); vLLM has not served: series 8 |
| [#51](https://github.com/AbdelStark/NemoFlash/issues/51) | RFC 0012 V2-V6 on P1 | run | 0012 | #50, #15, #22 | - |
| [#52](https://github.com/AbdelStark/NemoFlash/issues/52) | Convert, plan and commit ultra-bf16 (runbooks R2-R5) | run | 0010, 0016 | #48, #45, #29, #33, #22 | - |
| [#53](https://github.com/AbdelStark/NemoFlash/issues/53) | RFC 0011: keep, seals, klq and make for ultra-bf16 | run | 0011 | #52 | - |
| [#54](https://github.com/AbdelStark/NemoFlash/issues/54) | RFC 0011: RELEASE.json builder, list lines, signing and test_lists.py | paper | 0011, 0016 | - | written: `tools/release.py`; signing not run |
| [#55](https://github.com/AbdelStark/NemoFlash/issues/55) | M3 gate S1/S2: 30 replies PASSED with Lean; a flipped byte gives NO | run | 0014, 0011 | #53, #51, #49 | - |

## M4 Measure

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#56](https://github.com/AbdelStark/NemoFlash/issues/56) | RFC 0013: offline rule, estimators, AUC, rule D8 and report generator | paper | 0013 | - | written: `eval/`; the decision interval settled, RFC 0013 §4.1's U-statistic bound, coverage ≥ 0.976 at 1,000 simulations |
| [#57](https://github.com/AbdelStark/NemoFlash/issues/57) | RFC 0013: PREREG.md template, pools and test_prereg.py | paper | 0013 | #56 | template written: `eval/PREREG.md`, with §4's sample sizes (1,800 a gated cell) |
| [#58](https://github.com/AbdelStark/NemoFlash/issues/58) | RFC 0013: honest and adversarial runs (H, A1-A9) and REPORT.md | run | 0013 | #55, #57 | - |
| [#59](https://github.com/AbdelStark/NemoFlash/issues/59) | RFC 0015: perf tooling (results.jsonl, rate from batch logs, RESULTS.md) | paper | 0015 | - | written: `tools/perf.py` |
| [#60](https://github.com/AbdelStark/NemoFlash/issues/60) | RFC 0015: timed runs, baselines and profiles; S3 and S4 | run | 0015 | #55, #59 | - |

## M5 8K

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#61](https://github.com/AbdelStark/NemoFlash/issues/61) | 8K: plan, commit and keep ultra-bf16-8K (four length keys, klr) | run | 0010, 0011 | #55 | - |
| [#62](https://github.com/AbdelStark/NemoFlash/issues/62) | Rule D8 and the edges.txt line for 8K | decision | 0013, 0011 | #58, #61 | - |

## M6 Release

| Issue | Task | Kind | RFCs | Waits on | Status |
|---|---|---|---|---|---|
| [#63](https://github.com/AbdelStark/NemoFlash/issues/63) | Release: signed RELEASE.json, listed keys, spec-check and readable/check.sh | run | 0011, 0016 | #54, #53, #61, #14 | - |
| [#64](https://github.com/AbdelStark/NemoFlash/issues/64) | S7: every number cites a run, a file or a tool; docs complete | paper | 0016 | - | - |

## Longest chain to first light

This is the longest chain by count of tasks, not by time. Time estimates are in the RFCs and stay `[est]`.

#15 → #22 → #28 → #29 → #52 → #53 → #55

## Status words

A status says what exists, in upstream's words. "Written" means the code or text exists and its tests in this repository pass. "Not run" means no run on a machine, no Lean build and no upstream test exists for it. The issues carry the label `status:written` for these. No issue is closed until its acceptance items pass.
