---
rfc: 0015
title: Performance targets and measurement protocol
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-28
depends-on: [0010]
supersedes: []
milestone: M4
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---
# RFC 0015: Performance targets and measurement protocol

## Summary

We measure Ultra under `ultra-bf16` and `ultra-bf16-8K` on P1 with upstream's definitions, so that every number sits beside upstream's Maverick and Super rows in `guide/performance.md`:
- the prover-alone rate in tokens per second per GPU, over batches 1 to 9 of a run of 15;
- overheads A and B against vLLM prefill;
- proof and fetch sizes;
- check time on one core;
- setup, commit and copy-change times;
- served rates.

This RFC fixes the targets (floor and goal), the protocol, a profiling plan with Nsight Systems, the known bottlenecks, an optimisation backlog, and the reporting format. S3 (≥ 80 tok/s per GPU at 1K, goal 150) and S4 (proof ≤ 64 MiB; check ≤ 10 s on one core) are judged by this protocol alone.

## Motivation

- **Comparable numbers.** Upstream's figures are "best cases: full batches, requests of full length, and a prover that stays loaded" [up: `guide/performance.md:3`]. Numbers taken any other way cannot be compared with them. Upstream also warns that small conditions matter: "beside a large download batches once took twice as long" [up: `guide/performance.md:24`].
- **Estimates need checking.** `docs/SPEC.md` §8 estimates 100–170 tok/s per H200 at 1K. Planning, serving capacity and the evaluation budget (RFC 0013) all rest on that estimate until it is measured.

## Goals / Non-goals

**Goals**
1. Metric definitions identical to upstream's, with sources.
2. Floor and goal targets for each metric, labelled as estimates.
3. A repeatable measurement and profiling protocol.
4. A ranked backlog of optimisations, each tagged with whether it changes keys.

**Non-goals**
- Beating upstream's per-GPU rates. Ultra is ≈ 4.5× Super in active parameters (`docs/SPEC.md` §8).
- Optimisations that change the proof system or Lean predicates.
- Throughput of untrusted serving. vLLM-only numbers serve as baselines.

## Design

### 1. Metrics

| ID | Metric | Definition | Source |
|---|---|---|---|
| P1 | Prover rate | "the machine's tokens of prompt and reply a second, divided by eight". To time a site: "the tokens of batches 1 to 9 (of longer keys 13) over their printed seconds" | [up: `guide/performance.md:16`, `RESULTS.md:19`] |
| P2 | Batch time | Printed seconds per batch, batches 1–9 | [up: `guide/performance.md:16,24`] |
| P3 | Overhead A | Prover time ÷ vLLM prefill time of the same model on the same GPUs, with 1,024-token prompts (or the length key's), in the **writer's layout** (RFC 0012: vLLM 0.32, FP8 experts). Upstream's A was vLLM 0.29 with FP8 experts, 9,090 tok/s per H100 on Nemotron | [up: `guide/performance.md:18-19`] |
| P4 | Overhead B | The same, against "the fastest layout that we found at that precision" (Nemotron 27,600) | [up: `guide/performance.md:20`] |
| P5 | Requests per proof | Slots per batch; 1K: 112 planned, 120 if the 15th slot fits (RFC 0010) | [up: `guide/performance.md:7`] |
| P6 | Proof size | Bytes of one batch proof (1 MB = 10^6 B) | [up: `guide/performance.md:7,16`] |
| P7 | Fetched once | Commit proofs, packed VK and verifier programs. hidden-bf16: 13.1 MB | [up: `guide/performance.md:14,16`] |
| P8 | Check time | One greedy reply, one core, the verifier's fastest build, without commit proofs. hidden-bf16 on Super: 0.6 s (one token) | [up: `guide/performance.md:14,16`] |
| P9 | Client first check | Key, programs, commit proofs and one batch: bf16 39 MB fetched | [up: `guide/performance.md:48`] |
| P10 | Setup | Minutes from converted files to a verdict with Lean (hidden: 62, Nemotron 64); committing alone (bf16: 36) | [up: `guide/performance.md:59-61`] |
| P11 | Copy change | Minutes all replies wait while a used-up copy gives way to a linked one: bf16 42; batches per copy (hidden-bf16 17,000) | [up: `guide/performance.md:37`] |
| P12 | Served rate | Tokens per second per GPU over whole calls, prover and writer taking turns; plus proving time ÷ writing time (upstream fastest: 5–8×) | [up: `guide/performance.md:40`] |
| P13 | Peaks | HBM per card, host RSS, disk per key | [ours: RFC 0016 manifest] |

**What is on the clock:** "the model's pass, the proof, fresh secret PRF keys, the second draw of secrets, the wipe, the sampling noise and the placeholder safeguard". **Off the clock:** "loading, trials, committing and writing the replies" [up: `guide/performance.md:25-26`]. Padding is skipped, so time follows the model's true shape [up: `guide/performance.md:28`].

### 2. Targets

All targets are [est] unless measured, and are revised when M3 measures them. The floor is the acceptance bar; the goal is what the backlog aims for.

| Metric | Upstream reference (Super, H100, hidden-bf16) | Ultra estimate | Floor | Goal |
|---|---|---|---|---|
| P1 rate at 1K | 627 tok/s [up: `guide/performance.md:14`] | 100–170 (`docs/SPEC.md` §8) | **80** (S3) | **150** (S3) |
| P1 rate at 8K | 367 without room for a sleeping vLLM; 214 with it (8K) [up: `guide/performance.md:16`] | 35–100 | 30 | 60 |
| P2 batch time at 1K | 20.6 s [up: `guide/performance.md:16`] | 88–150 s (below) | ≤ 190 s | ≤ 100 s |
| P3 overhead A at 1K | 14.5 [up: `guide/performance.md:14`] | measured | report | report |
| P5 requests at 1K / 8K | 104 / 8 | 112 / 8 (RFC 0010) | as planned | as planned |
| P6 proof size | 24.7 MB [up: `guide/performance.md:14`] | 25–35 MB | ≤ 64 MiB (S4) | ≤ 35 MB |
| P7 fetched once | 13.1 MB | 15–25 MB | ≤ 64 MB | ≤ 25 MB |
| P8 check, one core | 0.6 s (one token) | 0.6–2 s | ≤ 10 s (S4) | ≤ 2 s |
| P10 commit alone | 36 min (bf16, Maverick, format III) [up: `guide/performance.md:61`] | ~50 min | ≤ 120 min | ≤ 60 min |
| P11 copy change | 42 min (bf16) [up: `guide/performance.md:37`] | ≈ 60 min | ≤ 120 min | ≤ 60 min |
| P12 proving ÷ writing | 5–8× (fastest) [up: `guide/performance.md:40`] | 5–10× | report | report |

**Batch time from rate.** A 1K batch holds 112 requests of up to 996 tokens (120 if the 15th slot a card fits, RFC 0009). That is ≈ 111,600–119,500 tokens, or ≈ 80–150 s at 100–170 tok/s per card across eight cards, as `docs/SPEC.md` §8 states. The same arithmetic on Super reproduces upstream's figure: 104 × 996 / (8 × 627) ≈ 20.6 s [up: `guide/performance.md:16`].

**First-order scaling** (cross-check, [est]):
- The prover's work per token grows with active weights: Ultra/Super = 54.99/12.23 ≈ 4.5 (`docs/SPEC.md` §8).
- Its per-batch weight reads grow with total weights: 1.10/0.24 TB ≈ 4.5.
- 627/4.5 ≈ 139 tok/s per H100. H200's HBM bandwidth (4.8 against 3.35 TB/s) can raise the memory-bound share by up to 1.43×.
- That gives an envelope of ≈ 140–200 on the memory-bound parts, before larger kernels and fits. The SPEC's 100–170 is the conservative reading.

### 3. Measurement protocol

**Preconditions.**
- P1 is quiet: no download, build, or second heavy run [up: `AGENTS.md:16-25`].
- ECC is on and there is no swap (`docs/SPEC.md` §7).
- `nvidia-smi -q` and the clocks are recorded in the manifest.

**Prover alone (P1, P2, P5–P8).**
1. Use a test site of the key under fresh secret PRF keys. The site is thrown away afterwards [up: `tests/suite/README.md:16`].
2. Load: full batches of requests of full length (996 tokens in hidden-style keys, else 1,001 [up: `guide/performance.md:27`]), with replies that are not the model's own, mostly greedy and short, exactly as upstream [up: `guide/performance.md:27`].
3. One start, **15 batches**. Read batches 1–9 (13 for length keys) [up: `guide/performance.md:24`, `RESULTS.md:19`].
4. Repeat for **3 starts**. Upstream reports one; we report the median and range, to bound noise.
5. Run it twice: once with the fit that leaves room for a sleeping vLLM (the service configuration), and once without, labelled as such. Upstream shows the two differ widely at 8K [up: `guide/performance.md:16`].
6. Proof size: the byte count of each batch file. Fetched once: the bytes the client fetches at `open`.
7. Check time: `taskset -c 0` on the verifier's fastest build, for one greedy reply, without commit proofs [up: `guide/performance.md:16`]. Then the client's first check with Lean on 8 cores.

**Baselines (P3, P4).**
- vLLM 0.32 prefill of 1,024-token prompts (and 8,192 at 8K) on the same 8 cards.
  - Layout A: the RFC 0012 writer settings with `max_num_batched_tokens` large enough to prefill full batches.
  - Layout B: the fastest layout found within a 1-day search (TP vs TP + EP, FP8 everywhere, tuned MoE tiles), with its settings recorded.
- These run on separate occasions from the proofs, as upstream's did [up: `guide/performance.md:18,29`].

**Served (P12).**
- Full turns from `run/loads.py turn PROMPTS SITE/text COUNT CLIENTS OUT` and honest sets from `run/loads.py sets` [up: `run/loads.py:5-6`, `run/README.md:185-208`].
- The service runs with `--pace`, and ends with `--drain` [up: `run/README.md:185-208`].
- Measured: tokens per second per GPU over the whole call, turn length, writer time, changeover time, and vLLM sleep and wake times.

**Setup (P10, P11).** Times come from the manifests of the RFC 0016 runbooks: `kit.py plan`, `setup.py` steps, the commit, Lean keep, and a forced copy change on a test site.

### 4. Profiling plan

These runs are separate from timed runs. Profilers perturb timing, so their numbers never enter the results tables.

```
nsys profile -t cuda,nvtx,osrt,cublas --cuda-memory-usage=true \
  --gpu-metrics-devices=all --delay <secs to batch 5> --duration <one batch> \
  -o out/prof/<run-id> <prove command>
nvidia-smi dmon -s pucvmet -d 1 > out/prof/<run-id>.dmon      # beside, whole run
pidstat -r -u -h 1 -p <prover pid> > out/prof/<run-id>.pidstat
```

From each profile we extract:
- time by kernel family: field matmuls, NTT/Reed–Solomon encoding, hashing (BLAKE2b), sum-check rounds, scan and expert lines;
- H2D and D2H bytes per batch, NCCL time, and idle gaps;
- HBM throughput on the top 10 kernels by `ncu --set full` on one launch each.

The output is a one-page breakdown per key in `perf/PROFILE-<key>.md`.

### 5. Known bottlenecks

1. **Weight term.** Every batch "still reads all weights" [up: `guide/performance.md:35`]. That is ≈ 137 GB per card per pass for Ultra's 1.10 TB BF16 (`docs/SPEC.md` §8).
   - If the fit cannot keep the weights resident beside the prover's buffers, `run/long/fit.py` places buffers on the host (`docs/SPEC.md` §10 R3). Each pass then streams over PCIe Gen5, ~50 GB/s per card [est], against 4.8 TB/s from HBM.
   - Profile signal: H2D bytes per batch, and kernel stalls on memory.
   - Lever: slots per card (more requests per pass) and RFC 0009's room.
2. **Scan-heads term.** Mamba-2 work per token is proportional to heads × head_dim × state × Mamba layers: Ultra 256 × 64 × 128 × 48 against Super 128 × 64 × 128 × 40, **2.4×** [ours: configs]. At 32 heads per group (B3), kernels written for ≤ 16 members may serialise (`docs/SPEC.md` §11 Q2).
   - Profile signal: the scan kernels' share of time.
3. **Expert term.** Active routed work per token is 22 × 2 × latent × hidden × MoE layers: Ultra 22 × 2 × 2048 × 5120 × 48 ≈ 22.1 G against Super 22 × 2 × 1024 × 2688 × 40 ≈ 4.8 G, **4.6×** [ours: configs]. With top-22 of 512 experts and 120 requests per batch, nearly every expert is touched in every MoE layer, so the expert term is also a weight-read term.
4. **Attention at 8K.** There are 12 attention layers; the cost grows with length. Upstream's bf16 rate falls 840 → 374 tok/s from 1K to 8K [up: `guide/performance.md:73`].
5. **Turn changeover.** Without room for a sleeping vLLM, vLLM restarts each turn [up: `run/README.md:237`]. That is 4–8 min per start [up: `guide/performance.md:40`], which dominates short turns.

### 6. Optimisation backlog

Each item names whether it changes the key, which means a new VK, a re-keep, and re-listing (RFC 0011).

| # | Candidate | Expected gain [est] | Key change | Gate |
|---|---|---|---|---|
| O1 | Room and fit tuning on H200 (`--room`, `ROOM`/`ROOMY`, `fit.py` thresholds; RFC 0009) | 1.2–2× if it keeps weights resident | Re-plan (new PK); VK may change | RFC 0014 rungs 4–6 |
| O2 | 4 TB host so vLLM sleeps (no restart per turn) | Removes 4–8 min per turn | none | RFC 0012 V3 |
| O3 | `--packed` / shared slots for short traffic; upstream chats ran 7% under the full rate [up: `guide/performance.md:33`] | Served rate on real loads | Packed keys | RFC 0013 rerun on packed |
| O4 | Tuned Triton MoE tiles for the writer (RFC 0012 §2) | Writer only | none | RFC 0013 shows unchanged honest scores |
| O5 | GPU kernels for 32-member scan groups | Up to the scan term's share | none if bytes are equal | CPU = GPU byte equality (RFC 0014), a fork patch with review |
| O6 | NUMA pinning and hugepages for host-resident weights | 5–15% on the weight term if streamed | none | Rate measurement |
| O7 | Slots per card raised beyond the HBM model's 15 where the fit allows | Amortises the weight term | New key | Planner plus RFC 0014 |

The rule: no optimisation ships unless rung 4 (CPU = GPU) and rung 6 pass after it. An item that changes a key goes through RFC 0011 again.

### 7. Reporting format

`perf/RESULTS.md` has one row per (key, configuration, start). `perf/results.jsonl` holds the same data as JSON lines, with fields:

```
run_id, manifest, fork_commit, upstream_pin, key, key_pin, machine, room_for_vllm (bool),
batches_timed, seconds_per_batch[], tokens_per_batch, rate_tok_s_gpu, requests_per_proof,
proof_bytes[], fetched_once_bytes, check_s_one_core, first_check_s_8_cores,
baseline_A_tok_s_gpu, baseline_B_tok_s_gpu, overhead_A, overhead_B, peak_hbm_gb[], peak_rss_gb
```

Rules for every reported figure:
- It names its run IDs, and is [measured] only if a manifest backs it.
- Single-run figures are marked "one run", in upstream's manner.
- The summary table in `docs/SPEC.md` §8 is updated in the same change that accepts the measurement.

## Soundness, hiding and trust impact

None from measurement. Optimisations O1, O3 and O7 produce new keys. Each must be kept and listed again (RFC 0011), and O5 must hold byte equality. Timing is visible to clients and "time tells them apart" across keys [up: `guide/performance.md:65`]; a common pace hides it in part [up: `guide/performance.md:28`]. We claim no hiding of the model kind (`docs/SPEC.md` §7).

## Resource impact

[est]
- Timed prover-alone runs: 3 starts × 15 batches × ≈ 2 min ≈ 1.5 h per key and configuration; ≈ 1 P1-day across 1K, 8K and both fits.
- Baselines: ≈ 1 P1-day.
- Profiling: ≈ 0.5 day.
- Served runs are shared with RFC 0013.

## Test and acceptance plan

- **M3.** A first rate at 1K is measured; the floor of S3 is not yet required.
- **M4.**
  - P1 at 1K ≥ 80 tok/s per GPU (median of 3 starts);
  - P6 ≤ 64 MiB;
  - P8 ≤ 10 s;
  - P3, P4 and P12 reported;
  - profile breakdown published.
- **M5.** The 8K rows are reported.
- A target missed at the floor blocks the milestone, and opens a backlog item with a profile attached.

## Alternatives considered

- **Our own throughput definition (e.g. reply tokens only).** Not comparable with upstream; rejected.
- **One start per measurement, as upstream reports.** Cheaper, but there is no noise estimate on a new machine class. We use three.

## Risks and open questions

- **Q1.** H200's clock and power behaviour differs from H100's. We record clocks and do not lock them, since upstream did not.
- **Q2.** Layout B needs a search with no definite end ("A faster one may exist" [up: `guide/performance.md:20`]). We time-box it to 1 day.
- **R1.** If the weight term forces host streaming, the 1K rate may land under the floor. The fallback is O1 and O7 first, then a degraded-target decision recorded in `docs/SPEC.md`.

## Implementation status

### Ultra on eight H200s, 27 December 2026

[ours] Run `python3 tools/overhead/report.py` to reproduce this table from [the five inputs](../perf/overhead/).
Each 1K key had **one start** of 15 full batches. The times are the mean and range for batches 1–9.
The factor divides vLLM's reading rate by the prover's rate before rounding.

| Log | Requests per proof | Seconds per proof | Tokens/s | Tokens/s per H200 | Factor | Largest proof (MB) |
|---|---:|---:|---:|---:|---:|---:|
| [m8-1227T1508](../perf/overhead/m8-1227T1508.log) | 8 | 22.1 (21.9–22.3) | 363 | 45 | **48.9×** | 18.4 |
| [m112-1227T1517](../perf/overhead/m112-1227T1517.log) | 112 | 207.2 (206.6–207.8) | 541 | 68 | **32.8×** | 28.7 |

[ours] **S3 remains open.** Both rates fall below the floor of 80 tokens/s per H200.
S3 requires the median of three starts per key and configuration. There was only one fit per key.
The runs lack RFC 0016 manifests and `nvidia-smi` clock records. They do not qualify for §7.
[est] The 100–170 tokens/s per H200 in [SPEC §8](../docs/SPEC.md#8-resource-budget-summary) remains an estimate for a hidden-style key.

[ours] vLLM 0.35.0 read 1,024-token prompts at **17,725 tokens/s** across the eight cards.
Three of eleven attempts ran out of memory.
Each successful attempt had one warm-up and three timed rounds of 128 prompts. We took the best median.
It used 8,192 tokens per step with vLLM's own shared memory between cards off.
vLLM ran in eager mode, without `torch.compile` and CUDA graphs, with one layout across the cards. We timed no other, so how much faster it could be isn't known.
We used NVIDIA's BF16 files. Section 3 calls for vLLM 0.32 with FP8 experts and a separate layout search.
These factors are outside P3 and P4. Anthropic's FP8 comparison in §1 used a different model on H100s.

[ours] We disabled NVLS after runs with it failed. Faster reading with NVLS would raise the factor at the same proving speed.
[est] Subtracting all the time in the [traffic replay](../perf/overhead/traffic-1227T0352.json) gives about
21,314 tokens/s **(1.20×)**. This assumes every call took as long as on idle cards and none overlapped work.
It gives neither a bound nor a measured NVLS speedup, and it leaves eager mode as it was.
The factors would then be about 39 and 59.

[ours] The prover used the [rescaled BF16 weights](0018-reversible-ultra-ingest.md).
The run used the published-key patch, a separate change. It lets `--ultra-files` take `--published`.
Only the weight commitment used the published PRF key. It leaves the weights visible.
Section 3 calls for fresh secret PRF keys.
[up] The safeguard, copies and batches still use secret keys (`upstream:run/setup.py:794-806`,
`upstream:spec/MACHINE.md:47,155`). FlashProve has no hiding theorem for this combination
(`upstream:guide/weight-hiding.md:60`).

[ours] Each request had 501 prompt tokens and 500 given reply tokens. That makes 1,001 tokens as §3 allows for this key.
The stand-in safeguard used the other 23 positions. The hidden-style example in §2 uses 996 request tokens.
Batch work overlaps. The times describe sustained throughput and exclude setup, loading, writing replies and client checks.

[ours] Only the prover's own unproved tool checked the 30 timed proofs. No client verifier checked a proof of 112.
The [request generator](../tools/overhead/texts.py) also cuts off eight sample texts.
The run notes report that one separate proof of eight real next tokens, one per text, passed the full client check with Lean.
The verifier key was unlisted. We built the proved verifier (`fv`, without `fast/`) and Lean's programs ourselves.
Neither build was on FlashProve's lists. The client returned this verdict.

> PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)

[ours] The client's log is public: `records/eight-replies/ask-write-prove-verify.log` in the archive in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71). It contains the requests.

[ours] The logs retain the program digest, load, batch lines, pinning, releases, closing trial, verifier warning and start and end lines.
We replaced local paths with `proofs/` and `trial/start0/`. The two prefill files and traffic JSON are unchanged.
[The report](../tools/overhead/report.py) uses `perf.parse` and `perf.rate`. [The tests](../tests/test_overhead.py) check both factors and reject incomplete runs.

### Performance records

- `tools/perf.py` reads the prover's batch line with one regex, writes §7's records from a done manifest, tabulates `perf/RESULTS.md` and checks §2's floors without rounding [ours: `tests/test_perf.py`, synthetic logs including upstream's Super arithmetic].
- Found while implementing:
  - The prover prints milliseconds, not seconds [up: `prover/main.cpp:624-625`].
  - [ours] Both logs start at batch 0. The report counts printed batch numbers 1 to 9.
  - Upstream's 20.6 s comes from requests of 995 tokens [up: `guide/performance.md:16`], while 996 is the hidden maximum [up: `guide/performance.md:27`].
  - The prover refuses to start with `LD_PRELOAD`, `NSYS_`, `CUPTI` and most `CUDA_*` variables [up: `prover/main.cpp:795-801,829`], so §4's Nsight plan will likely be refused; `--profile` may be the route. Unverified.

## References

- [docs/SPEC.md](../docs/SPEC.md) §3.3, §8, §10
- [RFC 0009](0009-prover-memory-plan.md), [RFC 0010](0010-ultra-specs-and-keys.md), [RFC 0012](0012-serving-with-vllm.md), [RFC 0013](0013-score-calibration-and-adversarial-evaluation.md), [RFC 0014](0014-test-strategy.md), [RFC 0016](0016-operations-and-provenance.md)
- upstream: `guide/performance.md`, `RESULTS.md:19`, `run/README.md` (full-size trials)
