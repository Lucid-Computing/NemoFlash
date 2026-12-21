---
rfc: 0014
title: Test strategy and the test ladder
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0002]
supersedes: []
milestone: M0
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---
# RFC 0014: Test strategy and the test ladder

## Summary

Every change to the FlashProve fork climbs a ladder of six rungs. Each rung is cheaper than the one above it, and each one gates the next:
1. Our repository's unit tests and doc checks.
2. Upstream's quick tests on the fork (`python3 start.py test`).
3. `tests/takes.py`, on both sides of every bound we widen.
4. The **mini-Ultra** toy family: made-up weights with Ultra's exact block kinds and bound edges. Each toy is proved CPU = GPU byte-equal, kept by Lean, and run through `tests/suite/run.sh short|cards`.
5. A `tests/unseen.sh`-style run, from text to verdict at full security, on made-up full-width weights.
6. The full-size runbook on P1 (RFC 0016).

The ladder reuses upstream's tests and commands as they stand. It adds an Ultra toy family and an Ultra unseen spec, and says which rung gates which milestone, what counts as a flake, and what CI runs.

## Motivation

- **Full-size runs are expensive and slow.** Planning one key is estimated at 1.5–2.5 h and 150–300 GB, a commit at ~50 min (`docs/SPEC.md` §8), and a batch at 80–150 s [est: SPEC §8's assumptions]. A fault found at rung 6 costs P1-days. The same fault found on a toy costs minutes.
- **Upstream's tests stop below Ultra's sizes.**
  - "No test compares a whole full-size proof with Lean's prover" [up: `tests/suite/README.md:27`].
  - Cheating provers were "Not run: … classes of 48 layers" [up: `tests/suite/README.md:30`].
  - Kernels launch larger than checked (`docs/SPEC.md` §7).
- **Our widened bounds exist only in our fork** (RFCs 0005–0007). Their tests must be ours, built in upstream's style so that they can be offered upstream.

## Goals / Non-goals

**Goals**
1. One ordered list of tests, with exact commands, costs, machines, and the milestone each one gates.
2. A definition of the mini-Ultra toy family that hits each bound Ultra exceeds (B1–B5, `docs/SPEC.md` §5.2), on CPUs and one GPU.
3. Equality tests: CPU = GPU bytes, Lean eval = reference, our toys = their float32 logits.
4. Our CI, and a flake policy.

**Non-goals**
- Testing upstream's other routes beyond M0's reproduction (`docs/SPEC.md` §9).
- Performance measurement (RFC 0015) and score calibration (RFC 0013).
- Cheating-prover campaigns. Upstream's ran against V's klv [up: `tests/suite/README.md:30`]; widening them to 60 layers is RFC 0017 work.

## Design

### 0. Conventions from upstream

- Exit words and codes [up: `tests/README.md:12-17`]:
  - `ok`/`passed` → 0;
  - `FAIL` → 1;
  - `MISSING`/`skip` → 3;
  - `FALSE` → 4, "A verifier said yes to what it must refuse".
- **A FALSE is a soundness incident, never a flake** (§5).
- A single test needs `python3 start.py build client verifier cpu` first, runs from the tree's top with `PYTHONPATH=.:tests`, and takes a folder [up: `tests/README.md:10`]. `PICK` and `JOBS` select and parallelise jobs [up: `tests/README.md:10`, `tests/suite/README.md:14`].
- Every heavy rung runs under the long-command pattern with a manifest (RFC 0016). Its report quotes the call, the exit code and the full last line [up: `AGENTS.md:38-42`].

### Rung 1: our repository (CI, every push)

`.github/workflows/docs.yml` runs [ours]:
- `python3 -m unittest discover -s tests -v`;
- `python3 tools/check_docs.py`;
- `python3 tools/nemotron_params.py configs/nemotron-3-ultra.json --check docs/research/ultra-params.expected.json`.

The unit tests pin:
- Ultra's and Super's parameter totals against Hugging Face;
- the layer patterns and the 60 FlashProve layers [ours: `tools/nemotron_params.py`];
- "Super fits, Ultra does not" against `configs/flashprove-limits.json`;
- upstream's listed slots 13/6/2/1;
- Ultra's H100 and H200 slots [ours: `tests/test_tools.py`].

**Additions** (this RFC):

| Test | Checks | When |
|---|---|---|
| `test_lists.py` | Every NemoFlash line in the eight list files of RFC 0011 matches `RELEASE.json`, and each listed digest has a manifest under `runs/` | M3 |
| `test_manifest.py` | Every `MANIFEST.json` validates against RFC 0016's schema | M0 |
| `test_toys.py` | The mini-Ultra sources parse with our parser and sit at the intended bound edges | M1 |
| `test_prereg.py` | `eval/PREREG.md` pool hashes match `eval/corpora/` | M4 |

All of these run without the fork, GPUs or network, in under 2 minutes.

### Rung 2: upstream quick tests on the fork (P2, every fork PR)

`python3 start.py test` runs `tests/quick.sh` [up: `start.py:15,77,284-286`]: "up to 30 minutes on 12 cores, with the first build, and 8 GB" [up: `tests/README.md:5`].
- On every fork PR it runs whole.
- `tests/long/quick.sh` (about 45 minutes, 20 GB [up: `tests/README.md:7`]) runs at M5, when 8K keys start.
- `tests/slow.sh` ("about 16 hours, and 64 GB" [up: `tests/README.md:6`]) runs nightly on P2 while the fork changes, and always before a milestone gate.

Slow jobs that matter most to us:

| Job | What it shows | Line |
|---|---|---|
| `lean_eval.py`, `lean_rules.py`, `lean_tables.py`, `lean_ranges_bf16.py` | Lean's eval, scores, bits, tables and costs equal the reference's | [up: `tests/README.md:61`] |
| `hybrid_shapes.py` | Made-up checkpoints of other shapes convert, keep their bounds and lie near float32 | [up: `tests/README.md:62`] |
| `own_bf16.sh`, `hidden_bf16.sh` | Keys for own specs in bf16; a model of each kind under one linked key | [up: `tests/README.md:65`] |
| `whole.sh`, `hybrid_kinds.py`, `hybrid_entries.py`, `scan_words.py`, `hybrid_float.py` | The mixed shape in bf16 has one program; kinds keep their rules; cells stay near floats | [up: `tests/README.md:70`] |
| `once.py`, `first.py`, `fixes.py`, `strict.py`, `pins.py` | Commit proofs fail once a width, router, head group or public value leaves its format | [up: `tests/README.md:76`] |
| `masks.py` | The audit refuses shared masks, early challenges, secrets in bare sum-checks… | [up: `tests/README.md:79`] |
| `forced.py`, `exact_codes.py`, `exact_entries.py` | Constraints leave each table one setting (z3, OR-Tools) | [up: `tests/README.md:80`] |
| `hostile.py` | Odd weights, requests and kept files end in refusal, never a crash | [up: `tests/README.md:83`] |
| `drawn.py` | Made-up weights give the source's text again and lie near float logits | [up: `tests/README.md:85`] |

**Gate.** Rung 2 is green when quick.sh exits 0. Before a milestone, slow.sh must exit 0 as well. A `MISSING` or `skip` is allowed only with its reason written into the PR.

### Rung 3: both sides of each widened limit

`tests/takes.py` (with `unnamed.py`) checks "Texts on both sides of each limit of spec/TAKEN.md" [up: `tests/README.md:40`]. It sits in quick.sh's table, so rung 2 already runs it. We make it a rung of its own because each widening RFC (0005–0007) must add its own pair of cases:

| Bound | Below (accepted) | Above (refused by name) | RFC |
|---|---|---|---|
| B1 depth | 60 layers | 61 | 0007 |
| B2 Mamba heads, d_inner = 64 × heads | 256 heads (d_inner 16384) | 257 heads (d_inner 16448) | 0005 |
| B3 heads per group | 32 | 33 | 0005 |
| B4 shared hidden | 10240 | the new cap + 1 | 0006 |
| B5 expert table (pool × max(hidden, latent); pool/8 × picked) | Ultra's values | the new caps + 1 | 0006 |

The caps are those the widening RFCs choose. `./fp check` must refuse each "above" text by name [up: `guide/your-model.md:57`]. Rung 3 gates the merge of each widening patch.

### Rung 4: the mini-Ultra toy family

**Definition.** Each member is a source (`numerics = real`) in this repository, `texts/mini-ultra/mu-*.model`, in the form of upstream's `examples/nemotron.model`. The fork lowers it to bf16 with `./fp lower`, as SPEC §6.5 does for Ultra, so that its numerics words are the lowering's, not retyped. It has Ultra's kinds only, at Ultra's sizes [hf: `configs/nemotron-3-ultra.json`; ours: `tests/test_toys.py`]:
- `Mamba2(heads = 256, head_dim = 64, state = 128, conv = 4, groups = 8, …)` with Ultra's numerics words (RFC 0004);
- latent MoE with `latent = 2048`, relu² experts, `sigmoid_lut` router with selection bias, shared expert hidden **10240**;
- attention with 2 KV heads and head_dim 128, no position;
- the Ultra layer line.

Only the free sizes shrink [ours: `texts/mini-ultra/`, pinned by `tests/test_toys.py`]:

| Member | d_model | Layers | Experts / top-k | Expert hidden | Purpose | Machine |
|---|---|---|---|---|---|---|
| `mu-2` | 256 | 2 | 32 / 4 | 640 | Each kind once, smallest | laptop / P2 |
| `mu-3` | 512 | 3 (M-E, M-E, A-E) | 32 / 6 | 1280 | One full Ultra period | P2 |
| `mu-7` | 1024 | 7 | 64 / 22 | 1280 | Top-22 routing; group of 32 heads under load | P2 + P3 |
| `mu-60` | 256 | 60 | 32 / 4 | 640 | Depth past 48; planner, audit and indices at 60 | P2 + P3 |
| `mu-wide` | 8192 | 2 | 32 / 4 | 5120 | Full-width lines (d_model, d_inner, latent) | P3 (one H200) |

The Mamba widths (256 heads × 64, so d_inner 16384) and the shared hidden of 10240 stay at Ultra's values in **every** member [hf; ours: `tests/test_toys.py`]. These are the bounds under test (B2–B4), and they do not depend on d_model.

Corrections from writing the members (2026-12-20):
- **Experts.** An earlier draft gave `mu-2`, `mu-60` and `mu-wide` 16 experts. Upstream refuses fewer than 32 beside latent experts: `pool=("MoE.experts", 32, 32, 1024)`, i.e. a step of 32 from 32 [up: `functions/hybrid/takes.py:10`, `functions/exact/takes.py:23-25`]. They have 32.
- **B5 is not covered.** No member reaches the expert-table bound, which needs Ultra's 512 experts of hidden 5120 [hf]. Only rung 5's full-width spec meets it. `test_toys.py` pins this gap.
- **Layers** [ours: `texts/mini-ultra/`, `tests/test_toys.py`]. `mu-2` is `[m, e, a, e]` (layers M-E and A-E). `mu-7` is Ultra's first seven layers (M-E ×3, M, A-E, M-E ×2), which have all three of Ultra's layer kinds. `mu-60` is Ultra's layer line.

`tests/test_toys.py` [ours] checks that each member parses with `tools/nemotron_source.py`, and that its sizes are the table's. It checks that Ultra's widths are in every member, and that upstream's bounds (`configs/flashprove-limits.json`) refuse each member on exactly B2, B3 and B4, plus B1 for `mu-60`, and on nothing else. Under the proposed UltraWide bounds (`fork/ultrawide-limits.json`) each member passes.

**Weights.** `./fp draw MODEL CONSTRAINTS PAR WEIGHTS` makes up a member that commit takes with `--drawn` [up: `run/README.md:82`]. For the hybrid shape, `functions/hybrid/drawn.py`'s `further()` builds the scan with `made_up_scan(d, c["scan_heads"], c["groups"])` and the experts with `made_up_experts` [up: `functions/hybrid/drawn.py:12-20`]. We add no weight generator of our own.

**Tests on each member:**
1. `./fp check` passes. `drawn.py`-style: the made-up weights give the text again, convert, and lie near float32 logits [up: `tests/README.md:85`].
2. **CPU = GPU.** `ops.py`, `binary.py`, `places.sh`, `limbs.sh` ("The GPU prover writes the CPU's bytes" [up: `tests/README.md:93`]) and `padding.py`, `packed.py` [up: `tests/README.md:94`] on P3. Then `hybrid_linear.py` and `scan_calls.py`, single passes against plain arithmetic [up: `tests/README.md:95`], at Ultra's head counts.
3. **Lean equals the reference.** `lean_eval.py`, `lean_rules.py` and `lean_ranges_bf16.py` on the member [up: `tests/README.md:61`]. `kernel.py` and `rehearse.py`: the kernel accepts the schedules and its prover sends the same messages [up: `tests/README.md:98`].
4. **Keep.** `run/lean.py keep PK --own --hiding`, then `klq` (RFC 0011 §2) on `mu-3`, `mu-7` and `mu-60`.
5. **Suite.** `tests/suite/run.sh short` (45–60 min, 12 cores, 30 GB) and `tests/suite/run.sh cards` (55 min on eight cards after 6 h of CPU; `AHEAD=1` for the CPU part alone) [up: `tests/suite/README.md:7-12`].
   - Its parts tie the provers to Lean's plans: plans, bytes, tie, replay, verifier [up: `tests/suite/README.md:18-25`].
   - `long` (6–8 h, 260 GB [up: `tests/suite/README.md:10`]) runs before M3.
   - The chain it gives is "plans = CPU prover on toys, CPU prover = GPU prover on toys and single lines, and at full size the tie, the replay and the verifier's yes" [up: `tests/suite/README.md:27`].
6. **Hostile inputs.** `hostile.py` and `masks.py` on `mu-3` [up: `tests/README.md:79,83`].

**Gates.**
- M1: `mu-2`, `mu-3` and `mu-7` pass 1 and 2.
- M2: all members pass 1–6.
- `mu-60` passing 4 and 5 is the M2 evidence for RFC 0007 (depth) and for `docs/SPEC.md` §10 R4.

### Rung 5: unseen-style text to verdict at full security

We add `tests/unseen/ultra.{model,constraints,par}`: the `ultra-bf16` text with private sizes capped at a two-layer, full-width member, at full security (`security 128`, as RFC 0010). It runs through upstream's `tests/unseen.sh` sequence unchanged [up: `tests/unseen.sh:13-40`]:

```
./fp check → ./fp draw → ./fp index --prover → ./fp index --cards
→ ./fp commit --drawn --mark → ./fp verify-commitment
→ ./fp request ask (--limit 40) → ./fp run → ./fp request take → ./fp prove
→ ./fp verify … --exact (with Lean) → ./fp eval + tests/reference_road.py told
→ ./fp verify on altered requests must fail (exit 1)
```

It needs eight GPUs [up: `tests/README.md:100`]. For a small model, upstream's site took 12–18 min on eight cards and 300 GB [up: `run/README.md:82`]. We budget ≤ 1 h on P1 [est].

The last step is the negative control: a changed token must give `NO`. That is the toy form of S1's one-byte flip.

**Gate.** Rung 5 green gates M3's first full-size commit.

### Rung 6: full size on P1

These are RFC 0016's runbooks: convert, commit, plan, keep, serve, prove, verify. S1 is checked by:
- `check.py … --show` ending `PASSED` on ≥ 30 replies;
- the same proof with one byte flipped (by `run/tests/` style tooling, on a copy, never on the run folder) ending `NO`.

Two more checks:
- **Size check.** `tests/suite/run.sh size` with `PK` and `CLIENT` from `start.py all --lean` (20 min, 16 cores, 60 GB) [up: `tests/suite/README.md:12`].
- **Batch lines.** `cards` with `PK` adds lines cut from a real batch [up: `tests/suite/README.md:16`]. Its `SITE` "must be a site to throw away" [up: `tests/suite/README.md:16`], so it never runs on a site that will serve.

### Cross-cutting equality tests

| Equality | Test | Rung |
|---|---|---|
| CPU prover = GPU prover bytes | `ops.py`, `binary.py`, `places.sh`, `limbs.sh`, `padding.py`, `packed.py`, suite `bytes` | 4 |
| Plans = CPU prover | suite `plans` (`rehearse.py`) | 4 |
| Lean eval = reference eval | `lean_eval.py`, `lean_ranges_bf16.py` | 2, 4 |
| Verdicts agree across verifiers | `agree.py` ("verifier/ on both programs, Lean's verifier, check.py and the page give the same verdicts" [up: `tests/README.md:103`]) | before M6 |
| Proof scores = writer-side scores | RFC 0013 offline-scorer check | M4 |

### Flake policy

1. `FALSE` (exit 4) is never retried. It is a soundness incident: stop, keep every file, and follow RFC 0016's incident procedure.
2. `FAIL` (exit 1): read the job's log first, since it "may show a false yes too" [up: `tests/README.md:15`]. One retry is allowed only when the log shows an environmental cause: OOM-kill, ECC event, disk full, or network during build. Both attempts are recorded in the manifest.
3. A test that fails, passes on retry, and has no environmental cause is **not** a flake. It is a nondeterminism bug, and it blocks the gate. Byte-equality tests are deterministic by construction.
4. Upstream's own notes record memory-caused kills ("first killed for memory … give them a larger machine" [up: `tests/suite/README.md:35`]). On P2 we set `GB` to the machine's limit and run one suite at a time.
5. A quarantine needs an RFC-tracked issue and a maintainer's sign-off. It never applies to equality, Lean or verifier jobs.

### Milestone gates

| Milestone | Required green |
|---|---|
| M0 | Rung 1; rung 2 (quick + slow) on the unmodified fork; upstream's route 5 on Super hidden-bf16 (`docs/SPEC.md` §9) |
| M1 | Rungs 1–3 for B1; rung 4 items 1–2 on `mu-2`, `mu-3`, `mu-7` |
| M2 | Rungs 1–4 for all members; `lean/tools/check.sh` green |
| M3 | Rung 5; rung 6 at 1K (S1, S2) |
| M4 | RFC 0013 and RFC 0015 runs; `tests/suite/run.sh long` |
| M5 | `tests/long/quick.sh`; rung 6 at 8K |
| M6 | Everything again on the release commit; `agree.py`; RFC 0011 list checks |

## Soundness, hiding and trust impact

This RFC tests soundness and hiding claims. It changes neither. The suite "certifies nothing" [up: `tests/suite/README.md:3`]; soundness rests on Lean's keep (RFC 0011). The tests exist to find refusals and nondeterminism before full size. Sites made for tests are thrown away and never serve [up: `tests/suite/README.md:16`].

## Resource impact

Estimates [est], from upstream's stated times (slow.sh about 16 h [up: `tests/README.md:6`]; the suite's levels [up: `tests/suite/README.md:9-11`]) and the rungs above:
- P2: ≈ 20 h per milestone gate (slow.sh 16 h, suite short or long 1–8 h).
- P3: ≈ 2–4 h per toy member for CPU = GPU.
- P1: ≈ 1 h for rung 5, and ≈ 7 h for `cards` (6 h of it CPU).
- CI: < 5 min per push.

## Test and acceptance plan

This RFC is accepted when:
- rung 1's additions exist;
- rung 2 runs green on the unmodified fork on P2;
- `mu-2` exists and passes rung 4 items 1–2 on P3.

It is implemented when the M2 gate is met.

## Alternatives considered

- **Skip toys and go straight to full size.** One run would cost more than the whole toy family, and faults would show up as a NO at full size, with no localisation.
- **Toys that shrink the Mamba widths too.** That is cheaper, but it would never exercise B2–B4, the bounds that drive the project.
- **A test framework of our own.** Upstream's shell runners, words and exit codes are what upstream reviewers read, so we use them.

## Risks and open questions

- **Q1.** Is `mu-wide`'s two-layer full-width member within one H200's memory for the CPU = GPU tests? RFC 0009's model sizes it. The fallback is single lines via `cards`.
- **Q2.** slow.sh's 16 h on P2 may grow with our added cases. If so, we split nightly runs by `PICK`.
- **Q3.** `agree.py` needs node and takes hours [up: `tests/README.md:103`]. It runs only at M6.

## Implementation status

Rung 5 (`tests/unseen/ultra.*`) is written in series 9 and not run; it needs P1.

Rung 3 at the text level, and rung 4 item 1's `./fp check`, have run on CPU [ours, 2026-12-21: `tools/m1.py all`, 26 checks, last line `m1: passed: 26 checks (lower, fork, edges, pin peel, toys)`, exit code 0; as an unprivileged account with numpy 2.3.5 on a 4-core cloud container, not P1]:
- On the queue, each widened bound takes its edge and refuses the next step, by name: depth 64/65, heads 256/264, 32/34 heads a group, shared hidden 16384/16512, experts 768/896. Rung 3's "below" texts at the pin's own bounds pass on the pin (the peel below ends in a yes).
- Each mini-Ultra member, lowered by the queue, passes `./fp check` there. Lowered by the pin and brought in one bound at a time, each is refused for exactly B2, B3 and B4, plus B1 for `mu-60`, and nothing else. That is upstream's own verdict for what `tests/test_toys.py` predicts from the limits table.
- The rest of rung 4 (draws, CPU = GPU, Lean on the reference, keep, the suite) has not run.

M2's `check.sh` gate is partly met, off P2. All of the fork's `lean/` builds with series 4 and 5, its axioms walk passes, and the changed modules replay, but `check.sh` itself refused to start on a 15 GB container [ours, 2026-12-21; RFC 0005's implementation status]. The queue's C++ and CUDA changes compile for sm_90a; none is linked or run [ours, same day].

Of rung 2, only the CPU-only Python tests that the queue touches have run (`takes`, `spec`, `members`, `host`, the `ultra_*` tests), and they pass; `tests/keys.py` needs the built client [ours, 2026-12-20]. The repo's own suite is `python3 -m unittest discover -s tests` [ours]. The fork's `quick`, `slow`, `lean` and `gpu` workflows are written (series 1) and have not run.

## References

- [docs/SPEC.md](../docs/SPEC.md) §5.2, §6.10, §9
- [RFC 0002](0002-upstream-fork-and-patch-queue.md), [RFC 0005](0005-mamba2-wide-heads.md), [RFC 0006](0006-latent-moe-at-ultra-widths.md), [RFC 0007](0007-depth-beyond-48.md), [RFC 0011](0011-lean-keep-listing-and-trust.md), [RFC 0016](0016-operations-and-provenance.md)
- upstream: `tests/README.md`, `tests/suite/README.md`, `tests/unseen.sh`, `tests/unseen/mixed.model`, `functions/hybrid/drawn.py`, `run/README.md:82`
