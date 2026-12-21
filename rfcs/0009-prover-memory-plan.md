---
rfc: 0009
title: Prover memory plan on H200
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0003, 0007]
supersedes: []
milestone: M1
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0009: Prover memory plan on H200

## Summary

This RFC fixes how Ultra's proofs fit in memory:
- HBM on each of eight H200 cards;
- host RAM on P1;
- disk.

It does three things:

1. **Lists the H100 assumptions** that upstream hard-codes, and replaces them with values that come from the card.
2. **Sets slots per card for each key length**, using upstream's own memory formula. The plan is **14 slots per card at 1K (112 requests a batch)**, with 15 (120) as a stretch goal that a fit must confirm. At 2K, 4K and 8K it is 7, 3 and 1.
3. **Defines an M1 measurement plan** that turns these estimates into numbers before any Ultra key is planned.

Every Ultra key at its planned slot count estimates past 70 × 10^9 bytes a card. All Ultra keys therefore take upstream's fitted route (`run/long/fit.py`), which upstream has not run for unlisted bf16 keys [up: `spec/TAKEN.md:46`].

## Motivation

Upstream sizes everything for an 80 GB H100, in five places:

| Constant | Where | Value | What it decides |
|---|---|---|---|
| Default buffer room | `prover/program.cpp:884` [up]; `prover/main.cpp:59` [up] | `83.5e9 − matrixBytes − hollowBytes − max(pinnerBytes, 0.6e9·pin) − beside` | Bytes a card gives the prover's buffers when `--room` is absent |
| Setup's fits | `run/setup.py:87-91` [up] | `hybrid: --padding skip --room 78.2 --binary-runs 3` (exact 79.6, ten 81) | The prover's words that setup writes into `site.json` [up: `run/setup.py:1351`] |
| Planner thresholds | `functions/exact/takes.py:20` [up] | `ROOMY, ROOM = 70e9, 88e9`, commented "past the first a key is fitted, and buffers may wait on the host (run/long/fit.py)" | When a key is fitted, and the room the estimates are held to |
| Fit allowances and card size | `run/long/fit.py:30-35,57-63` [up] | `SPARE 2 GB, CONTEXT 0.55, UNSEEN 0.35, H100 84.9 GB`. `card_bytes()` reads `memory.total − memory.reserved` from `nvidia-smi`, and falls back to `H100` | What a fit takes as the card |
| Besides | `PROVE_BESIDE` env [up: `prover/program.cpp:883`]; fit's `--beside`, "vLLM in sleep (5.5)" [up: `run/long/fit.py` docstring] | 5.5 GB a card for sleeping vLLM | HBM that other programs keep |

Of these, only `card_bytes()` adapts to an H200. Left as they are, the others either waste ~60 GB a card or estimate against the wrong room.

The size of the problem comes from upstream's memory formula for the bf16 hybrid shape [up: `functions/hybrid/takes.py:20-24`, `functions/exact/takes.py:56-68`, `spec/TAKEN.md:50`], evaluated for Ultra by `tools/hbm_estimate.py` [est]:

| Length | Need at one slot a card | Slots a card at 80 GB | at 141 GB | at 192 GB |
|---|---|---|---|---|
| 1K | 38.9 GB | 7 | 15 | 21 |
| 2K | 42.3 GB | 3 | 7 | 10 |
| 4K | 61.1 GB | 1 | 3 | 4 |
| 8K | 119.1 GB | **0** | 1 | 1 |

**The tool is validated against upstream.** Run at upstream's hidden-bf16 class bounds and 80 GB (`--class-bounds`), it gives 13/6/2/1 slots a card. That is exactly upstream's 104/48/16/8 requests a batch for `hidden-bf16-8K` [up: `examples/hidden-bf16-8K.par`]. This confirms the transcription of the formula, not the formula's accuracy on real loads: "These are fits to loads, so cards may still fill" [up: `spec/TAKEN.md:50`].

## Goals / Non-goals

**Goals**
1. Card-aware memory constants, in one patch, with H100 behaviour byte-for-byte unchanged.
2. A slot plan for `ultra-bf16` and `ultra-bf16-8K` (RFC 0010), with margins.
3. A host RAM budget and page-cache policy for P1.
4. Disk budgets that `setup.py` checks correctly for Ultra.
5. An M1 plan that measures all of the above on toys at full width, without Ultra's weights.

**Non-goals**
- Changing the prover's buffer placement or its search (`--order`, `--tries`).
- Resident weights (`--resident` [up: `prover/main.cpp:51`]). Ultra's 1.099 TB of backbone [ours] cannot sit in 8 × 141 GB beside any buffers.
- Keys past 8K.

## Design

### 1. Card-aware constants (fork patch `0009-card-room`, RFC 0002)

Let `CARD` be the bytes a card offers: `memory.total − memory.reserved`, as `run/long/fit.py:57-63` already reads it. Let `H100 = 84.9e9`, upstream's own constant [up: `run/long/fit.py:30-35`], and `Δ = CARD − H100`.

| Constant | Upstream | NemoFlash | H200 value [est] |
|---|---|---|---|
| prover default room | `83.5e9` | `83.5e9 + Δ` | ≈ 148.8e9 |
| setup `FIT["hybrid"]` | `--room 78.2` | `--room (78.2e9 + Δ)/1e9` | ≈ 143.5 |
| `ROOM` (planner) | `88e9` | `88e9 + Δ` | ≈ 153.3e9 |
| `ROOMY` (fit threshold) | `70e9` | `70e9 + Δ` | ≈ 135.3e9 |
| fit fallback | `H100` | `H100`, or `H200` by name from `nvidia-smi -L` | 150.2e9 |

The H200 figures assume `CARD ≈ 150.2e9`: 143,771 MiB total less ~500 MiB reserved [est]. **A1 in RFC 0003 measures it.** The table is recomputed from the measured value before any key is planned.

**Why additive and not proportional.** The fixed costs are the CUDA context, kernels (`EAGER` 0.45 GB [up: `run/long/fit.py:36`]), matrices, hollow buffers and pinner buffers. They do not grow with the card. Only the buffer room does. Scaling 88e9 by 141/80 (155.1e9, as `tools/hbm_estimate.py` assumes by default) is 1.8 GB more generous than the additive rule. That gap is the difference between 15 and 14 slots at 1K (§2).

**How the room reaches the prover.** The planner's room is a build-time input: `functions/exact/takes.py` is read by the planner, not by the prover. The fork reads `CARD` from an environment variable `NEMOFLASH_CARD_BYTES` that the site sets once, never from `nvidia-smi` at plan time. Plans then do not depend on which machine planned them (P2 has no GPU). The value is part of the site record (RFC 0016).

With `CARD = H100` every constant equals upstream's. The patch's test is that Super's and Maverick's planned PK digests are unchanged with the variable unset and with it set to 84.9e9 (RFC 0014).

### 2. Slot plan

Needs at 1K, from upstream's formula, against the two room rules [est]:

| Slots a card | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|
| Need, GB | 127.4 | 136.3 | 145.1 | **154.0** | 162.8 |
| Fits additive room 153.3? | yes | yes | yes | **no (−0.7)** | no |
| Fits proportional room 155.1? | yes | yes | yes | yes (+1.1) | no |

At other lengths [est]:

| Length | Slots a card | Need | Next slot | Requests a batch |
|---|---|---|---|---|
| 2K | 7 | 145.1 GB | 8 → 162.8 | 56 |
| 4K | 3 | 140.8 GB | 4 → 180.7 | 24 |
| 8K | 1 | 119.1 GB | 2 → 220.8 | 8 |

The estimate and the card are not on one scale. Upstream holds estimates to `ROOM = 88e9` on a card that offers 84.9e9 [up: `functions/exact/takes.py:20`, `run/long/fit.py:30-35`]: the formula is a conservative fit to loads, and the fit (§3) decides. What the card must hold is the fit's measured peak, plus `SPARE` (2 GB), plus what sleeping vLLM keeps. Upstream's allowance for that is 5.5 GB [up: `run/long/fit.py` docstring]; RFC 0012 measures 2.5–4 GB [up: `run/README.md:237`]. Every Ultra fit passes `--beside` with RFC 0012's measured value, and the prover gets the same in `PROVE_BESIDE` [up: `prover/program.cpp:883`].

**Decision.**
- `ultra-bf16`: `Key(length = 1024, slots = 112)`, i.e. 14 a card.
- `ultra-bf16-8K`: keys of 112/56/24/8 at 1K/2K/4K/8K (RFC 0010).
- The 15-slot key (120 requests) is the stretch goal. It is adopted only if the M1 fit (§7) shows a peak under `CARD − SPARE − beside` with ≥ 3 GB to spare on the full-width toy.

SPEC §8 records this as "112, perhaps 120" requests per 1K batch.

**Why the margin matters.** A batch that does not fit is not lost: "buffers move if they fit no other way" [up: `prover/main.cpp:59`], and with `--rest` buffers wait on the host, at `--link` 10 GB/s by default [up: `prover/main.cpp:64-65`]. But "a spill that stalls" shows late, and the cards give up waiting on each other after about 2 minutes [up: `spec/LIMITS.md:131`]. An over-full key costs throughput first and liveness second. Both are worse than 7% fewer requests.

### 3. All Ultra keys are fitted keys

Every key in §2 estimates past `ROOMY`, upstream's 70e9 or the H200's ≈ 135.3e9: 145.1, 145.1, 140.8 and 119.1 GB. The last is not past 135.3e9, but it is past the unadjusted 70e9. So each key takes upstream's fitted route: "Past 70 x 10^9 setup fits the key to the cards (run/long/fit.py), and buffers may wait on the host" [up: `spec/TAKEN.md:50`].

`run/long/fit.py` "needs build/prove and the weights, but no card" [up: `run/long/fit.py` docstring]. It runs the prover dry with `--memory`, which shows "what is live at the peak" [up: `prover/main.cpp:58`]. It then writes `PROGRAM.fit` with the prover's words. So a fit is cheap to run on P2, without HBM.

The risk is upstream's own: "Not run are … keys past 70 x 10^9 bytes" for unlisted specs [up: `spec/TAKEN.md:46`]. M1 runs the route on toys at full width (§6). M3 runs it on Ultra.

### 4. Host RAM on P1

The prover streams weights from the operating system's file cache. "The weights stay in the operating system's file cache, which outlives the prover and costs nothing at its start. A few threads for each card pass them through small pinned buffers… With --pin the cards read the cache's pages themselves" [up: `prover/fetch.cu:3-7`]. Setup's prover words include `--pin` [up: `run/setup.py:1351`]. So the converted weights must stay resident in the page cache, pinned.

| Item | Size [est] | Basis |
|---|---|---|
| Converted weights, pinned in the page cache | ~1.10–1.12 TB | Backbone bf16 1.099 TB [ours]. Maverick "pins 0.8 TB… and wants 1.0" [up: `run/ROOMS.md:72`] |
| Prover's other host memory (heaps, rests, staging) | 0.20–0.25 TB | Maverick: "a first program takes 1.0 TB…, 0.8 of it for the weights" [up: `run/ROOMS.md:160`]. `--host-heap` 8 GB a card [up: `prover/main.cpp:53`] |
| vLLM asleep (FP8 experts, BF16 rest; RFC 0012) | 0.59–0.75 TB | Maverick's asleep vLLM pins 570 GB [up: `run/README.md:237`]. Ultra's FP8 form ~585 GB [est] |
| OS, services, slack | ~0.1–0.2 TB | — |
| **Steady state** | **≈ 2.1–2.3 TB** | |
| Slow route, when taken | +0.5 TB | "its slow route 1.5" against 1.0 [up: `run/ROOMS.md:160`] |

P1's 4 TB holds the steady state with ~1.7 TB to spare, and the slow route on top. That leaves room for the checkpoint (1.121 TB [hf]) in cache during convert and commit.

**Page-cache policy.**
1. **Never run with swap** [up: `start.py:128-129`, `prover/main.cpp:830-832`].
2. **Drop the checkpoint from the file cache** once the converted weights exist. Setup already does this behind the score on Maverick [up: `run/ROOMS.md:72`]. The fork extends it to every phase that follows a convert.
3. **Pin before the first batch on a cold start** (`--pin-first` [up: `prover/main.cpp:66`]). Otherwise the first batches race the pinner on 1.1 TB.
4. **One prover program at a time on P1.** Total programs "take 0.2 to 0.7 TB, and read the weights from disk" [up: `run/ROOMS.md:160`]. They run only after the batch prover yields.

### 5. Disk budgets

`run/setup.py` refuses to start if free disk is below a sum of per-kind budgets in GiB [up: `run/setup.py:92-97,1361-1370`]:

| Budget | Upstream `hybrid` | What it holds | Ultra [est] | Patch |
|---|---|---|---|---|
| `converted` | 225 | Converted weights | ~1,030 (1.10 TB) | `ultra: 1100` |
| `served` | 730 | vLLM's copy | ~1,045 if the BF16 checkpoint is served with online FP8 (RFC 0012) | `ultra: 1100` |
| `keep` | 1230, through `kept_gib` | Kept commitment trees | See below | Measure in M1 |
| `index` | 210 | Indexes | "about 70 GB of disk, once (one for each key, each total program and both commit programs)" [up: `guide/performance.md:55`]; 210 holds one key's and the two commit programs' | Unchanged at 1K; the 8K set's four keys need ~420 [est] |

**`kept_gib`'s cap.** `kept_gib` scales the kind's budget by the largest commitment's `n`: `20 + usual·min(n, 2^34)/2^34` [up: `run/setup.py:345-348`]. The budget therefore stops growing at `n = 2^34`. If Ultra's largest `n` passes 2^34, setup under-asks for disk and fails mid-commit instead of at its start.

**Action (M1).** Read `n` from Ultra's PK (`setup` lines `{"op":"commit"…}`). If it is over 2^34, raise the cap for the `ultra` kind to the next power of two. Either way, the kept tree's real size is recorded after the first commit (RFC 0016).

**Totals** ([research/04-resource-model.md](../docs/research/04-resource-model.md) §7): ~4.3–5.0 TB at 1K, ~6–7 TB with the 8K set and links, against P1's ≥ 16 TB (RFC 0003).

### 6. Streaming bandwidth

Weights are fetched per batch through the cards' links. Each card streams roughly its eighth of the backbone, ~137 GB a batch [est], plus late opens. At a sustained ~40–50 GB/s host-to-device per card, that is ~3–3.5 s a pass, against a batch of ~90–150 s at 1K [est; research note §5].
- Even three passes take under 10% of a batch.
- The prover overlaps fetches with work: "a batch's first weights come at the end of the batch before" [up: `prover/program.cpp:650`].

Streaming is not the bottleneck **if** RFC 0003's A10 holds (≥ 40 GB/s a card with all eight busy). On an HGX board that puts two GPUs behind one PCIe switch, it halves. Then 1K batches take ~5–10% longer [est]: tolerable, and measured in M4 (RFC 0015).

### 7. Measurement plan (M1, before Ultra planning)

All on made-up weights at Ultra's full widths, with few layers (the "mini-Ultra" toys of RFC 0014).

| # | Measurement | Machine | Method | Output |
|---|---|---|---|---|
| M-1 | `CARD` on H200 | P1 | `nvidia-smi --query-gpu=memory.total,memory.reserved` | site record |
| M-2 | Peak HBM a card, at 14 and 15 slots × 1K, 7 × 2K, 3 × 4K, 1 × 8K | P2 (dry) | `run/long/fit.py` on mini-Ultra (2, 4, 7 layers; one of each block kind), with `--card $CARD` | `PROGRAM.fit` per point; peaks against §2 |
| M-3 | Peak against depth | P2 | M-2 at 2/4/7 layers; extrapolate to 60 | Per-layer growth; whether depth adds buffers past one layer's |
| M-4 | One real batch on cards | P3 or P1 | Prove one batch of mini-Ultra at 14 × 1K and 1 × 8K | Measured peak, time; `--memory` lives |
| M-5 | Host RAM | P1 | M-4 with Ultra-sized drawn weights (`./fp draw`), `--pin`, RSS and `Mlocked` sampled every 10 s | Peak host bytes against §4 |
| M-6 | Host→device bandwidth under load | P1 | RFC 0003 A10, then fetch timing from M-4's log | GB/s a card, 8 at once |
| M-7 | `kept_gib`'s `n` | P2 | Plan Ultra's commit only; read `n` | §5 action |

Decision rules:
- If M-2 at 15 slots shows ≥ 3 GB under `CARD − SPARE − beside`, the 1K keys take 120 requests; otherwise 112.
- If any length's planned slots exceed the fit's, the fit wins. RFC 0010's `.par` drafts change, not the fit.
- If the M-2/M-4 peaks exceed §2's estimates by more than 10%, file a finding in `docs/research/` and recompute every key before M3.

## Soundness, hiding and trust impact

- **Soundness: none.** Room, slots and fits decide where buffers live, never what is proved. "For speed and memory, without changing the proof" heads the prover's options for pinning, packing, heaps and room [up: `prover/main.cpp:48`].
- **Hiding.**
  - Slots a batch appear in the key, and `shown` lists what a proof reveals [up: `examples/hidden-bf16.par`]. Fewer slots reveal nothing new.
  - Swap stays forbidden.
  - Pinned weights in host RAM are the provider's secret: the machine's tenancy rules apply [up: `guide/provider.md:10`].
- **Trust.** The planner's room becomes a site input (`NEMOFLASH_CARD_BYTES`). A wrong value makes plans that do not fit, never wrong proofs.

## Resource impact

| Resource | Value |
|---|---|
| HBM | ≤ `CARD − SPARE` a card at every key, by fit |
| Host | ≈ 2.1–2.3 TB steady, +0.5 TB on the slow route |
| Disk | ≈ 4.3–5.0 TB at 1K; 6–7 TB with 8K |
| P2 time for M-2/M-3 | ~1–2 days of fits [est] |
| P1 time for M-4/M-5 | ~1 day |

## Test and acceptance plan

1. **Patch test.** With `NEMOFLASH_CARD_BYTES` unset, Super's `hidden-bf16`-style PK digests are bit-identical to upstream's. Set to 84.9e9, identical again (RFC 0014).
2. **Estimate test.** `tools/hbm_estimate.py --class-bounds --hbm 80` reproduces 13/6/2/1 (upstream's 104/48/16/8). This is in `tests/test_tools.py`.
3. **M1 acceptance.**
   - M-1 to M-7 recorded.
   - Every Ultra key in RFC 0010 has a `PROGRAM.fit` with ≥ 2 GB spare (`SPARE`) a card.
   - The host peak from M-5 is ≤ 2.5 TB.
   - `setup.py`'s disk check matches the measured use within 15%.
4. **M3 acceptance.** On P1, 100 consecutive Ultra 1K batches with no spill to host (`--rest` unused or idle), no timeout, and no out-of-memory.

## Alternatives considered

| Option | Why not |
|---|---|
| Proportional room (`88e9 × CARD/84.9e9`) | Scales fixed costs that do not grow; 1.8 GB more optimistic at the margin that decides 15 against 14 slots |
| Hard-code H200 constants | Breaks H100 reproduction (M0) and P3 runs; one more fork patch per card |
| `--resident` weights | 1.099 TB of weights > 8 × 141 GB less buffers |
| Rely on `--park`/`--rest` to absorb over-full keys | "slow" [up: `prover/main.cpp:63`]; risks the ~2-minute card wait [up: `spec/LIMITS.md:131`] |
| 8K at 2 slots a card | 220.8 GB > 141 GB |

## Risks and open questions

1. **The fitted route for unlisted bf16 keys has not run upstream** [up: `spec/TAKEN.md:46`]. Mitigation: M-2 to M-4 on toys first. Owner: GPU.
2. **The formula's fit to loads at Ultra's widths.** It was fitted on smaller members; Ultra's latent 2048 × 512 experts is at the shape's bound. Mitigation: M-2. Owner: GPU.
3. **H200 `memory.reserved`.** Unknown until delivery; each 1 GB moves the 1K margin by about a ninth of a slot. Owner: infra.
4. **Page-cache eviction under pressure.** If vLLM wakes while the prover pins, the kernel may evict unpinned pages. Mitigation: `--pin`, and RFC 0012's turn order (vLLM sleeps before the prover's batch). Owner: serving.
5. **Open.** Does depth 60 add live buffers past one layer's (M-3)? Upstream's formula has no depth term beyond weights.

## Implementation status

Written; tested on CPU and compiled, not run on a card.
- Series 6 is `[rfc0009 1/4]` to `[rfc0009 4/4]` in `fork/patches/`: `NEMOFLASH_CARD_BYTES` grows the planner's `ROOMY` and `ROOM`, setup's `--room` values and the prover's default room by `CARD − 84.9e9`. Unset or 84.9e9, each is upstream's to the byte [ours: `tests/ultra_card.py` in isolation; a standalone g++ copy of the C++ expression]. On 2026-12-20 `tests/ultra_card.py`, and upstream's `tests/host.py` with `NEMOFLASH_CARD_BYTES=150.2e9`, ended ok on the whole queue, on CPU as an unprivileged account [ours: the queue's `NEMOFLASH.md`, open items; no RFC 0016 manifest]. On 2026-12-21 `python3 tools/fork.py compile` built 2/4's `prover/main.cpp` and `prover/program.cpp` with upstream's Makefile on the queue and on the pin, exit code 0, with no warning the pin lacks [ours; a 4-core, 15 GB cloud container; nvcc 13.4.92, g++ 13.3.0; no RFC 0016 manifest]. Compiled only: not linked, not run. `start.py` takes H200s; `fit.py` falls back to the site's card; `kept_gib` grows past 2^34 in bf16.
- `tools/hbm_estimate.py --room-rule additive` gives 14/7/3/1 slots a card at 141 GB [ours: `tests/test_hbm.py`]; CARD stays [est] until RFC 0003's A1 measures it.
- The PK-digest test (Super's keys unchanged with the variable unset) has not run.
- Found while implementing:
  - Two `--room` sites missing from §1's table: `run/long/setup.py:357` and the class line `run/setup.py:1305` [up].
  - §5's "raise the cap to the next power of two" would halve the ask, since `most` is both cap and divisor [up: `run/setup.py:348`]; 4/4 drops the cap and keeps upstream's slope.
  - Setup has no model-keyed disk kind for §5's `ultra: 1100` [up: `run/setup.py:1297,1299`]; none is added.

## References

- [docs/SPEC.md](../docs/SPEC.md) §5.3, §6.6, §8
- [docs/research/04-resource-model.md](../docs/research/04-resource-model.md)
- [RFC 0003](0003-hardware-platform.md), [RFC 0007](0007-depth-beyond-48.md), [RFC 0010](0010-ultra-specs-and-keys.md), [RFC 0012](0012-serving-with-vllm.md), [RFC 0014](0014-test-strategy.md), [RFC 0016](0016-operations-and-provenance.md)
- `tools/hbm_estimate.py`, `configs/nemotron-3-ultra.json`
- `upstream:prover/program.cpp:650,883-884`, `upstream:prover/main.cpp:47-66,830-832`, `upstream:prover/fetch.cu:3-7`, `upstream:functions/exact/takes.py:19-20,56-68`, `upstream:functions/hybrid/takes.py:20-24`, `upstream:run/long/fit.py:1-63`, `upstream:run/setup.py:87-97,345-348,1351-1370`, `upstream:spec/TAKEN.md:46,50`, `upstream:run/ROOMS.md:72,160`, `upstream:run/README.md:237`
