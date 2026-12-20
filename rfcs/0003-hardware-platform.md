---
rfc: 0003
title: Hardware platform and capacity plan
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-20
depends-on: [0001]
supersedes: []
milestone: M0
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0003: Hardware platform and capacity plan

## Summary

NemoFlash needs three machines:

- **P1**, the prover and serving node: 8×H200 SXM 141 GB, 4 TB DDR5, no swap, ECC on, ≥ 16 TB NVMe.
- **P2**, the CPU node: ≥ 96 cores, ≥ 1.5 TB RAM. It runs planning and every Lean step.
- **P3**, a small development GPU box: 1–2 Hopper cards.

The H200 is chosen because it is the only card that does three things at once:
- runs upstream's Hopper-only prover unchanged;
- gives Ultra an 8K slot and a full 1K batch;
- lets the vLLM writer hold Ultra in FP8 on the same eight cards.

This RFC fixes the machine specs, the software pins, acceptance tests on delivery (including the upstream checks that must be patched), and a GPU-hour budget per milestone.

## Motivation

Upstream's full-size route requires "eight H100s of 80 GB with ECC on, … 2 TB RAM, no swap, up to 3.5 TB disk (3.9 with keys up to 8K; … in bf16 6.4)" [up: `README.md:71`]. Ultra breaks that envelope in four independent ways. The arithmetic is in [research/04-resource-model.md](../docs/research/04-resource-model.md):

1. **HBM per card.**
   - On an 80 GB H100 an Ultra key fits 7 slots per card at 1K and **none at 8K**; one 8K slot needs ~119 GB [est: `tools/hbm_estimate.py`, upstream's formula from `functions/hybrid/takes.py:20-24`].
   - On an H200 the tool's proportional room fits 15/7/3/1 slots at 1K/2K/4K/8K; the plan is 14/7/3/1 (112 requests at 1K), with the 15th slot only if a fit allows (RFC 0009) [est].
2. **The writer.**
   - Upstream serves Nemotron with online FP8 per-channel MoE at `gpu_memory_utilization=0.85` [up: `run/write.py:196-200`].
   - Ultra in that form is ~585 GB [est]: 515.4B routed-expert parameters at 1 byte, plus ~34B others at 2 bytes [ours: `tools/nemotron_params.py`].
   - Eight H100s offer 8 × 80 × 0.85 = 544 GB. Eight H200s offer 959 GB.
3. **Host RAM.**
   - Prover ~1.1 TB of pinned weights + ~0.25 TB overhead, plus vLLM asleep ~0.65 TB with its KV cache capped at 8 GiB a card (RFC 0012; ~0.9 TB uncapped), plus OS ≈ **2.2 TB** [est; basis: `run/ROOMS.md:72,160`, `run/README.md:237`; SPEC §6.6].
   - On Maverick, hosts of 1.9 TB passed only when the checkpoint was dropped from the file cache; without that, "one call was ended for want of host memory" [up: `run/ROOMS.md:72`].
4. **Disk.** ~4.3–5.0 TB at 1K and ~6–7 TB with 8K keys and links [est], against upstream's 3.5–6.4 TB.

## Goals / Non-goals

**Goals**
- A procurement-ready spec for P1, P2, P3.
- Acceptance tests on delivery.
- The upstream checks that encode H100 or 2 TB, and how they are patched.
- A GPU-hour budget per milestone.

**Non-goals**
- Blackwell, more than 8 GPUs, or multi-node (RFC 0017).
- Cloud-vendor selection and pricing. We give the shape, not the supplier.

## Design

### 1. P1: prover and serving node

| Component | Requirement | Why |
|---|---|---|
| GPUs | **8× NVIDIA H200 SXM 141 GB**, NVLink/NVSwitch (HGX H200), ECC **on** | Same `sm_90a` as the build [up: `Makefile:38`]. More HBM gives slots (§Motivation 1). The prover reads peer cards' memory directly [up: `prover/cards.cu:15-20`]. ECC is a provider duty that hiding rests on [up: `guide/provider.md:10`], and `start.py` refuses without it [up: `start.py:130-131`] |
| CPU | 2 sockets, x86-64-v3 (AVX2) or newer, ≥ 96 cores in total | The host build uses `-march=x86-64-v3` [up: `Makefile:36`]. The prover runs one host thread a card plus pinner and fetch threads [up: `prover/fetch.cu:5-7`] |
| Host RAM | **4 TB DDR5** (e.g. 32 × 128 GB), all channels populated | ~2.2 TB working set [est] with ~1.8× headroom; the slow route takes +0.5 TB [up: `run/ROOMS.md:160`] |
| Swap | **none** (no swap partition, no swapfile, no zram) | `start.py` refuses swap, "where secrets would stay" [up: `start.py:128-129`]; the prover refuses it unless given `--swap`, which must be encrypted [up: `prover/main.cpp:47,830-832`]. We do not use `--swap` |
| Local disk | **≥ 16 TB NVMe** data volume (e.g. 4 × 3.84 TB or 2 × 7.68 TB, RAID-0) plus a separate OS disk | ~5–7 TB working set [est]; two upstream versions' keys side by side during a rebase (RFC 0002) |
| Filesystem | XFS or ext4 on the data volume, `noatime`, mounted at `/data` | Large sequential files; the page cache holds the weights [up: `prover/fetch.cu:5`] |
| Network | ≥ 10 Gb/s egress to Hugging Face; 25 Gb/s preferred | §4 |
| OS | Linux ≥ 6.2 (Ubuntu 24.04 LTS recommended) | "The tests need Linux 6.2 or newer" [up: `README.md:73`]. Upstream's install lines are written for Ubuntu 24.04 [up: `README.md:75-82`] |
| CUDA | **13.4–13.9** with nvcc, and a driver that supports it | Makefile refuses others [up: `Makefile:17-18`]; `start.py` too [up: `start.py:118-119`] |
| Host compiler | **g++ 13** | [up: `Makefile:6,17-18`] |
| CUTLASS | 4.5.0, taken from the pinned flashinfer wheel by hash | [up: `README.md:73-82`] |
| Accounts | One unprivileged account runs everything; root only for system packages | [up: `README.md:61`] |

### 2. P2: CPU node (planning and Lean)

| Component | Requirement | Why |
|---|---|---|
| CPU | ≥ 96 cores, x86-64-v3 | Lean build takes "three hours on 46 cores" [up: `run/README.md:154`]; planning runs steps side by side [up: `plan/common.py:7`] |
| RAM | **≥ 1.5 TB** | The check of `readable/` needs "over a day, 1 TB" [up: `run/README.md:156`]. Ultra's lean-spec spec-check at 8K may reach ~600 GiB [est; hidden-bf16-8K 293 GiB: `lean/RUNS.md:164`]. Planning takes 150–300 GB [est] |
| Disk | ≥ 4 TB NVMe | Lean build 45 GB [up: `run/README.md:154`]; `lake build` 24 GB + Mathlib 13 GB [up: `lean/README.md:46`]; PKs, schedules and emit outputs [est] |
| GPU | none | Planning and Lean need no card [up: `run/README.md`, "Lean"] |

P2 is separate from P1 because their heavy jobs would contend for memory: of the Lean build upstream says to "run nothing beside it" [up: `run/README.md:154`], and the prover holds ~2.1 TB of P1's host while serving [est]. P1 can do P2's work in a pinch, but not while it serves.

### 3. P3: development GPU

- 1–2 Hopper cards (H100 or H200), 256–512 GB RAM, 2 TB NVMe.
- Used for routes 1–4 [up: `README.md:67-70`], kernel tests, CPU = GPU byte equality on toys (`tests/suite/run.sh short|cards` [up: `tests/suite/README.md`]), and full-width, few-layer toys (RFC 0014).

### 4. Data movement

| Download | Size | At 10 Gb/s | At 25 Gb/s |
|---|---|---|---|
| Ultra BF16 checkpoint (pinned revision) | 1.121 TB [hf] | ~15 min theoretical, ~30–60 min practical | ~6 min theoretical |
| Ultra NVFP4 checkpoint (adversary, RFC 0013) | 352 GB [hf] | ~5 min | ~2 min |
| Super BF16 checkpoint (M0 reproduction; impostor) | ~0.247 TB [hf] | ~3 min | ~1.3 min |
| uv / pip / elan / Mathlib / CUDA | ~60 GB | — | — |

After each download, every shard's SHA-256 is checked against the list pinned in the fork (RFC 0004).

### 5. Upstream checks that encode the H100 or 2 TB, and their patches

| Check | Where | Today | Patch (in the fork, RFC 0002 patch series `0003-h200`) |
|---|---|---|---|
| GPU name | `start.py:141` [up] | `said("nvidia-smi", "-L").count("H100") >= count` | Accept `H100` or `H200` (exact model strings from `nvidia-smi -L`), and report which |
| Host memory | `start.py:132-136` [up] | MemTotal ≥ 1.7 TiB, "about 2 TB" | Keep as the floor. Add an Ultra-specific warning below 3.5 TiB that names the degraded mode (§6) |
| Card memory fallback | `run/long/fit.py:30-35,55-59` [up] | `H100 = 84.9 GB` when `nvidia-smi` is absent; otherwise read from `nvidia-smi` | Keep reading `nvidia-smi`. Add `H200` as a named fallback |
| Prover room | `prover/program.cpp:884` [up] | `83.5e9 − matrix − hollow − pinned` when `--room` is absent | Set by RFC 0009; setup passes `--room` explicitly |
| Setup fits | `run/setup.py:87-91` [up] | `hybrid: --room 78.2` | RFC 0009 |
| Planner thresholds | `functions/exact/takes.py:20` [up] | `ROOMY, ROOM = 70e9, 88e9` | RFC 0009: a card-dependent room |

No patch weakens a refusal of swap or of ECC being off.

### 6. Degraded mode on a 2 TB host

A P1 with 2 TB can still serve and prove Ultra. vLLM then **does not sleep**: it is stopped after each writing turn and starts anew, reading its files from disk. This is the pattern upstream already uses for long keys: "vLLM's own files leave the file cache behind each of its starts, and each turn reads them from disk again" [up: `run/ROOMS.md:160`]. It costs one vLLM start per turn [est: minutes for ~1.1 TB from NVMe]. It also leaves no room for the slow route's +0.5 TB [up: `run/ROOMS.md:160`]; a batch that needs that route then fails, and the service halts.

Degraded mode is **documented, not supported**. Acceptance tests (S1–S6 of the spec) run on 4 TB. A 3 TB host is supported for proving and for serving with vLLM asleep, but without the slow route's headroom: R6 in the spec.

### 7. Cloud fallback (spec R6)

If P1 cannot be bought or leased as specified, rent instead. Pick from public 8×H200 instance families, judged by the criteria below, not by name. Each figure must be confirmed with the vendor on the day of the order [ours]:

| Criterion | Need | If short |
|---|---|---|
| GPU | 8× H200 SXM on one host, NVLink | Reject: H100 hosts give no 8K slot (§Motivation 1) |
| Host RAM | 4 TB; 3 TB accepted | At ~2 TB (the common size of rented 8-GPU hosts [est]) run degraded mode (§6) |
| ECC on, no swap | Must be settable by us | Reject the host |
| Local NVMe | ≥ 16 TB | Network block storage is too slow for the page-cache reloads [est]. Reject if local NVMe is under 8 TB |
| Tenancy | Whole machine, nobody else on it while it proves | Reject shared or fractional hosts [up: `guide/provider.md:10`] |

### 8. Acceptance checks on delivery

Run as the unprivileged account. Each check prints a line that is pasted into `docs/runs/hardware-<host>.md` (RFC 0016).

| # | Check | Pass |
|---|---|---|
| A1 | `nvidia-smi -L` | 8 lines naming H200 |
| A2 | `nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader` | all `Enabled` |
| A3 | `nvidia-smi topo -m` | NV18 (NVLink) between all pairs |
| A4 | `cat /proc/swaps` | header only |
| A5 | `grep MemTotal /proc/meminfo` | ≥ 3.9 × 2^30 kB |
| A6 | `nvcc --version`; `g++ --version` | 13.4–13.9; 13.x |
| A7 | `grep -o 'avx2' /proc/cpuinfo \| head -1` | `avx2` |
| A8 | `uname -r` | ≥ 6.2 |
| A9 | `df -h /data`; `fio` sequential read, 1 MiB blocks, QD 32 | ≥ 16 TB; ≥ 10 GB/s |
| A10 | Host→device bandwidth, all 8 cards at once (`nvbandwidth` or CUDA samples `bandwidthTest`) | ≥ 40 GB/s per card |
| A11 | Upstream `python3 start.py` with no arguments, on the fork after patch `0003-h200` | lists routes 1–5 as ready |
| A12 | Upstream `prove --test-cards --gpus 8` [up: `prover/main.cpp:28,855`] | passes |
| A13 | Upstream route 4, `python3 start.py demo out/gpu --gpus 2` [up: `README.md:95`] | last line `AS EXPECTED` |

A12 and A13 run only after the fork builds (M0). A1–A10 run on the day of delivery.

### 9. GPU-hour budget

1 P1-week = 8 GPUs × 168 h = 1,344 GPU-hours. The budget follows the spec's milestone plan (SPEC §9) [est]:

| Milestone | P1 (8×H200) | P3 (1–2 GPUs) | P2 (CPU) | What runs on P1 |
|---|---|---|---|---|
| M0 Foundations | 1 week = 1,344 GPU-h | continuous | Lean build; Super plan | Super hidden-bf16 route 5 reproduction |
| M1 Ultra on paper | 0.5 week = 672 | continuous | planning on toys | Calibration forward pass (RFC 0008); memory measurements (RFC 0009) |
| M2 Proofs widened | 0 | continuous | Lean re-proofs, `check.sh` | — |
| M3 First light (1K) | 2–3 weeks = 2,688–4,032 | — | Ultra planning, keep | Convert, commit, serve, prove |
| M4 Measure | 2 weeks = 2,688 | — | — | Evaluation matrix (RFC 0013); performance (RFC 0015) |
| M5 8K | 1 week = 1,344 | — | 8K planning, keep | 8K keys |
| M6 Release | 0.5 week = 672 | — | `readable/` check (≥ 1 day, 1 TB) | Release rehearsal |
| **Total** | **~7–8.5 P1-weeks ≈ 9,400–11,400 GPU-h** | ~3,600–7,200 GPU-h | | |

A 25% contingency for reruns is not included in the table. Budget for it.

SPEC §9's milestone table gives M1 to P3 alone and M6 no GPU time. This RFC adds half a P1-week to each: M1 for the reference forward pass of RFC 0008, which needs Ultra's 1.1 TB of weights on eight large cards, and M6 for a release rehearsal on the tagged fork. SPEC §9's budget line quotes the resulting total.

### 10. The writer's precision on P1

vLLM cannot serve Ultra in BF16 on 8×H200 at upstream's settings. The weights alone are 1.099 TB of backbone [ours: `tools/nemotron_params.py`], and 8 × 141 GB × 0.85 = 959 GB. Even at a utilization of 1.0 (1,128 GB) no KV or Mamba state would fit. The writer on P1 is therefore FP8 per-channel for the routed experts, as upstream already does for Nemotron [up: `run/write.py:197-200`]. That form is ~585 GB and leaves ~370 GB across the cards for cache [est]. RFC 0012 owns this choice; this RFC only sizes the machine for it.

## Soundness, hiding and trust impact

- **Soundness: none.** No protocol parameter changes. `cards = 8` stays the only offered value [up: `spec/PARAMETERS.md:23`], and the field, code and hash are untouched.
- **Hiding.** The provider's duties are kept: ECC on, no swap, a machine nobody else uses while it proves [up: `guide/provider.md:10`]. The `start.py` patch only widens the accepted GPU name.
- **Trust.** The H200 rounds BF16 products as the H100 does: same architecture, same CUTLASS paths. That matters only for long bf16, which rests "on how an H100 cuts BF16 products" [up: `spec/LIMITS.md:132`], and long bf16 is out of scope. A card that cuts otherwise "stops, says so and proves none of them" [up: `spec/LIMITS.md:132`].

## Resource impact

| Item | Value |
|---|---|
| HBM | 8 × 141 GB = 1,128 GB |
| Host | 4 TB |
| Disk | ≥ 16 TB NVMe |
| Budget | ~9,400–11,400 P1 GPU-hours over phase 1 [est] |

Details are in [research/04-resource-model.md](../docs/research/04-resource-model.md).

## Test and acceptance plan

1. A1–A10 on delivery of P1. A1, A5–A8 on P2 and P3.
2. A11–A13 after M0's fork builds.
3. M0 gate: Super hidden-bf16 route 5 on P1 at 1K, with throughput within 15% of upstream's 627 tok/s/H100 [up: `guide/performance.md:14`] scaled to H200. The scale factor is itself measured in M0, as upstream bf16 against our bf16 on the same spec.

"Done" means the machines pass A1–A13, and the hardware record is filed (RFC 0016).

## Alternatives considered

| Option | Why not (phase 1) |
|---|---|
| 8×H100 80 GB + 2 TB (upstream's machine) | No 8K slot; vLLM's FP8 writer does not fit; host RAM at its edge [est] |
| 8×H100 + 4 TB, with a 4-bit writer | Fixes host RAM only. The writer then serves NVFP4 (W4A16 on Hopper [hf: model card, medium confidence]), and upstream reports that "4-bit servers mostly in English" often passed its score [up: `README.md:16`], so NVFP4 is our adversary, not our writer (RFC 0013). Still no 8K slot |
| 16×H100 over two nodes | `MAX_CARDS = 8` [up: `prover/machine.h:30`]; `cards = 8` only [up: `spec/PARAMETERS.md:23`]; soundness note "on up to 8 cards" [up: `spec/SECURITY.md:199`]. A protocol change |
| 8×B200 192 GB | "over 100 of its about 1,450 kernels compile to traps for Blackwell" [up: `spec/LIMITS.md:125`]. A port (RFC 0017) |
| 8×H20 / H800 | Same sm_90, but HBM ≤ 96 GB and lower compute. Slots barely improve |
| GH200 / GB200 superchips | Unified memory and Grace CPUs (Arm). Upstream builds for x86-64-v3 and has run only arm64 toys [up: `README.md:73`] |

## Risks and open questions

1. **H200 with 4 TB may not be available** (spec R6). Action: accept 3 TB as a supported floor, with the slow-route caveat. Owner: infra.
2. **Room scaling by capacity is an assumption.** Action: measure with `run/long/fit.py` on P3/P1 in M1 (RFC 0009).
3. **PCIe topology.** HGX boards put two GPUs behind one PCIe switch on some SKUs, halving host bandwidth per card under load. Action: A10 measures it. Below 40 GB/s per card with all 8 active, file a performance risk in RFC 0015.
4. **Driver versions.** Which driver branch supports CUDA 13.4–13.9 on H200 is the vendor's to state. Action: record the installed driver in the hardware record.
5. **Clean shutdown on power loss.** A UPS is recommended but not required [ours].

## References

- [docs/SPEC.md](../docs/SPEC.md) §5.3, §6.6, §9
- [docs/research/04-resource-model.md](../docs/research/04-resource-model.md)
- [RFC 0009](0009-prover-memory-plan.md), [RFC 0012](0012-serving-with-vllm.md), [RFC 0016](0016-operations-and-provenance.md), [RFC 0017](0017-beyond-phase-one.md)
- `upstream:README.md:61-97`, `upstream:start.py:118-141`, `upstream:Makefile:6-38`, `upstream:run/ROOMS.md:72,160`, `upstream:run/README.md:154-156,237`, `upstream:spec/LIMITS.md:124-133`, `upstream:prover/main.cpp:47,830-855`
