# 07: Production Verifiable Inference — Profiling, Disaggregation, Hardware Regimes, and Economics

Research plan for characterizing how zero-knowledge verifiable inference systems (specifically FlashProve v0.20.0 / "2.0" and NemoFlash) behave under production conditions, which GPU architectures fit which proving regimes, how to disaggregate serving from proving (taking inspiration from NVIDIA Dynamo's prefill–decode disaggregation), and what verifiable inference costs at scale under probabilistic audit sampling.

Every claim carries an evidence tag per [AGENTS.md](../../AGENTS.md): `[up]` (upstream FlashProve at `c0b901329435f3060a9b98720529ef1d5575ae69`), `[hf]`, `[ours]`, `[est]`, `[measured]`, or `[web]`. No `[est]` in this plan is treated as a fact; the purpose of Experiments `E1`–`E8` is to replace each `[est]` with `[measured]` artifacts that feed a public technical report and paper.

---

## 1. Motivation and Research Questions

FlashProve v0.20.0 (`2026-12`) cut proving overhead by ~30× relative to its initial November 2026 release, bringing 1K-token proving on 8×H100 to **3,680 tok/s/GPU** (`fastest`, 10-bit int), **2,900 tok/s/GPU** (`hidden`, 12-bit int), **2,260 tok/s/GPU** (Nemotron 3 Super `hidden`), and **627 tok/s/GPU** (Nemotron 3 Super `hidden-bf16`), with single-core CPU verification in **0.3–0.6 s** [up: `guide/performance.md:11-16`; web: `anthropic.com/research/progress-on-flashprove`, accessed 2026-12-21]. Overhead against vLLM prefill dropped from 70–95× to **3–5×** (`<4×` on `fastest`) and **4–7×** with architecture hiding [web: `anthropic.com/research/progress-on-flashprove`].

Yet running FlashProve in production exposes four open engineering and economic questions that are not answered by single-node synthetic benchmarks:

| # | Core Question | Why It Matters |
|---|---|---|
| **RQ1** | **Compute vs. memory vs. interconnect regime:** Where does wall-clock time actually go inside a FlashProve batch across kernel families (Tensor-Core matmuls, 128-bit prime-field sum-check, NTT/Reed–Solomon, BLAKE2b Merkle, Mamba/MoE, PCIe H2D weight streaming, NVLink collectives)? | Determines whether frontier GPUs (B200/B300) actually accelerate proving, or whether HBM capacity, HBM bandwidth, INT64 ALU throughput, or PCIe H2D bandwidth is the true bottleneck — before committing 3–6 engineer-months to a Blackwell kernel port ([RFC 0017](../../rfcs/0017-beyond-phase-one.md)). |
| **RQ2** | **Disaggregated verifiable serving:** What happens when we decouple **Prefill**, **Decode**, and **Proving** into separate heterogeneous GPU pools (analogous to NVIDIA Dynamo's prefill–decode disaggregation [web: `nvidia.com/en-us/ai/dynamo/`, accessed 2026-12-21]) instead of FlashProve's current co-located turn-taking (`vLLM sleep ↔ prover wake`)? | Eliminates user-facing latency stalls (4–8 min turn changeovers), reclaims ~570–650 GB host RAM + ~5.5 GB/card HBM on prover nodes, lets serving run on Blackwell/FP8/NVFP4 while proving runs on optimal prover hardware, and enables elastic sampling rates. |
| **RQ3** | **Production deployment architecture:** How do real labs and inference providers integrate verifiable inference into live APIs (synchronous vs. asynchronous vs. commit-then-challenge), handle copy changes (~42–60 min every ~17,000 batches), and maintain hiding/anti-gaming guarantees? | Bridges research prototypes to real SLA-backed production APIs and public audit arenas (e.g., `inferenceproofs.ai` [web, accessed 2026-12-21]). |
| **RQ4** | **Economics and deterrence under sampling:** Given end-to-end overhead $k_{\text{e2e}}$ (which differs fundamentally from prefill-only overhead $k_{\text{prefill}}$), what is the exact trade-off between sampling rate $s$, total fleet cost, detection probability $P_{\text{detect}}$, time-to-detection, and economic deterrence against rational cheating operators? | Quantifies whether verifiable inference costs +400% or **+1–4%** of a lab's serving bill while still making cheating economically irrational. |

---

## 2. Conceptual Framework: Three-Tier Disaggregated Verifiable Serving

### 2.1 Why Co-Located Serve + Prove Breaks Down in Production

Upstream FlashProve runs serving (vLLM) and proving on the **same 8×GPU host** in alternating turns: vLLM serves a batch of requests, sleeps (holding ~570 GB host RAM on Maverick [up: `run/README.md:237`], ~650 GB [est] on Ultra, and ~5.5 GB/card HBM [up: `run/long/fit.py`]), and the prover wakes to prove the batch [up: `run/ROOMS.md:160`]. On 2 TB hosts without room for sleeping vLLM, vLLM must restart every turn (4–8 min per start [up: `guide/performance.md:40`]).

This co-location conflates three workloads with opposite hardware profiles and SLOs:

| Tier | Workload Profile | Primary Bottleneck | Latency SLO | Ideal Hardware Affinity [est] |
|---|---|---|---|---|
| **1. Prefill Pool** | Prompt ingestion, KV-cache creation | Tensor-Core BF16/FP8/FP4 FLOPs | Tight TTFT (100 ms–2 s) | High-FLOPs frontier GPUs (B200 / B300 / H100) |
| **2. Decode Pool** | Autoregressive token generation | HBM bandwidth + HBM capacity (KV cache) | Tight TPOT (10–50 ms/tok) | High-HBM-BW GPUs (H200 / B200 / B300) |
| **3. Prover Pool** | Batched forward pass + 128-bit field sum-check + RS/NTT + BLAKE2b Merkle + full-model weight streaming | **Mixed / to be profiled (E1):** HBM capacity (batch slots amortize weight reads), HBM BW, PCIe H2D BW, INT/ALU, Tensor Cores | **Asynchronous / throughput-only** (minutes acceptable; no user TTFT/TPOT impact) | High-HBM-capacity, high-PCIe-BW, non-CC nodes (8×H200 today; non-CC 8×B300 with `--resident` weights if ported) |

### 2.2 The Dynamo-Inspired Three-Tier Architecture

Inspired by NVIDIA Dynamo's disaggregated serving (`PrefillRouter` + NATS task queue + `NIXL` non-blocking transfer [web: `nvidia.com/en-us/ai/dynamo/`]), we model a **three-tier verifiable serving plane**:

```
Client Request
      │
      ▼
┌──────────────────────────────────────────────────────────────────────┐
│  API Gateway & Verifiable Commit Layer                               │
│  • Assigns/commits unpredictable sampling seed + request commitment  │
│  • Streams reply to client with ZERO proving latency                 │
└───────────┬──────────────────────────────────────────┬───────────────┘
            │ (1) Serving path (TTFT / TPOT SLO)       │ (2) Async audit stream
            ▼                                          ▼
┌──────────────────────────────┐        ┌──────────────────────────────┐
│  Dynamo Serving Fabric       │        │  Sampling / Challenge Router │
│  • Prefill Pool (B200/B300)  │        │  • Full (s=100%) or          │
│  • NIXL KV Transfer          │        │    Unpredictable audit (s%)  │
│  • Decode Pool (H200/B200)   │        │  • Queues (prompt, reply,    │
│  • Serves FP8 / NVFP4 / BF16 │        │    seed, model_id) tuples    │
└──────────────────────────────┘        └──────────────┬───────────────┘
                                                       │ (3) Full-batch dispatch
                                                       ▼
                                        ┌──────────────────────────────┐
                                        │  Dedicated Prover Pool       │
                                        │  • 8×H200 (sm_90a) today     │
                                        │  • 100% duty cycle, no sleep │
                                        │  • PROVE_BESIDE = 0          │
                                        │  • Emits batch proof (~25MB) │
                                        └──────────────┬───────────────┘
                                                       │
                                                       ▼
                                        ┌──────────────────────────────┐
                                        │  CPU Verifier / Audit Store  │
                                        │  • 0.3–0.6s / reply on 1 CPU │
                                        │  • Group rule + ALARM check  │
                                        └──────────────────────────────┘
```

Key architectural properties to measure and validate:
1. **Zero serving-latency penalty:** Users receive tokens at full disaggregated Dynamo speed. Proofs attach asynchronously (seconds to minutes later) for audit logs, enterprise compliance, or client-side verification.
2. **Prover pool runs at 100% duty cycle:** No vLLM sleep memory tax (~570–650 GB host RAM freed; ~5.5 GB/card HBM freed, potentially unlocking +1 slot/card at 1K and significantly higher throughput at 8K — upstream notes Super 8K jumps from **214 to 367 tok/s/GPU (+71%)** without sleeping vLLM [up: `guide/performance.md:16`]).
3. **Elastic ratio of serving GPUs to proving GPUs:** Because proving is decoupled, a lab scales its prover fleet linearly with the chosen sampling rate $s$ (`Prover GPUs ≈ s × k_e2e × Serving GPUs`).
4. **Heterogeneous hardware freedom — with a numerical-fidelity caveat:** Serving can run on Blackwell (B200/B300) with FP8/FP4 while proving runs on Hopper (8×H200) with BF16 or 10/12-bit int. **Critical open question (`E4`):** Does cross-architecture rounding (Blackwell serving → Hopper proving) shift FlashProve's score distributions or false-positive rate?
5. **Security requirement for sampled disaggregation:** The serving fabric **must not know at generation time** which requests will be routed to the prover pool. Selection must occur *after* the reply is committed and returned to the user (via client-side random challenge, public randomness beacon, or cryptographically verifiable VRF reveal). Otherwise a dishonest operator serves the honest model only on flagged requests.

---

## 3. Hardware Regimes and the Blackwell (`b300-cc-1`) Question

### 3.1 Why Proving Hardware Selection Differs from Inference Hardware Selection

In standard LLM inference, hardware selection is dominated by Tensor-Core FLOPs (prefill) and HBM bandwidth (decode). In FlashProve, **five distinct hardware axes** can bottleneck a batch:

1. **HBM Capacity (GB/card):** Sets `slots_per_card` ([RFC 0009](../../rfcs/0009-prover-memory-plan.md)). Because every batch reads all model weights once, doubling HBM capacity roughly doubles slots per card, **halving the weight-streaming cost per token**. At ≥269 GB/card (B300), Ultra's ~137 GB/card weights can theoretically sit **resident in HBM** (`--resident`) alongside ~132 GB of prover buffers — eliminating per-batch PCIe weight streaming completely [est].
2. **Host→GPU PCIe Bandwidth (GB/s/card, 8 cards concurrent):** Whenever weights are not resident, each card streams its 1/8th shard every batch (~30 GB/card on Super, ~137 GB/card on Ultra [ours]). On HGX non-CC nodes, ≥40 GB/s/card keeps streaming under 10% of batch time ([RFC 0009 §6](../../rfcs/0009-prover-memory-plan.md)). On **Confidential Computing (`-cc`)** nodes like Lucid's `b300-cc-1`, CC bounce buffers cap Host→GPU at **~4 GiB/s** and GPU→Host at **~1.4 GiB/s** [web: `docs.verifiable.studio`, accessed 2026-12-21] — a **10× regression** that would stall weight streaming unless weights are resident.
3. **HBM Bandwidth (TB/s):** Governs NTT/Reed–Solomon encoding, sum-check folding, Mamba-2 scan, and expert gathers (H100: 3.35 TB/s; H200: 4.8 TB/s; B200/B300: ~8 TB/s [web]).
4. **INT32/INT64 ALU & Bitwise Throughput:** Governs 128-bit prime-field arithmetic ($p = 2^{128} - 9\cdot 2^{32} + 1$) and BLAKE2b Merkle hashing. Notably, Blackwell's massive FP4/FP8 Tensor-Core leap does **not** scale INT64/BLAKE2b proportionally.
5. **Host RAM & Local NVMe:** Determines whether weights stay pinned in OS page cache without disk reloads (≥2 TB for Super / Ultra prover-only; ≥3–4 TB for co-located Ultra serving [est: [RFC 0003](../../rfcs/0003-hardware-platform.md)]).

### 3.2 Candidate Hardware Matrix (Lucid Cluster + Frontier Cloud)

| Machine | GPUs / Arch | HBM (per card / total) | Host RAM | H2D BW / card | FlashProve v0.20.0 Status | Role in This Research |
|---|---|---|---|---|---|---|
| **Lucid `h100-sxm-1`** | 8× H100 SXM (`sm_90a`) | 80 GB / 640 GB | 2.01 TB | ~40–50 GB/s [est] | Native (upstream reference) | Baseline profiling (`E1`, `E2`) on Super & Maverick |
| **Lucid `h200-01/04/05`** | 8× H200 SXM (`sm_90a`) | 141 GB / 1,128 GB | 2.01 TB | ~40–50 GB/s [est] | Native + NemoFlash RFC 0009 patches | Primary prover & disaggregation benchmark (`E1`–`E5`) |
| **Lucid `b300-cc-1`** | 8× B300 (`sm_103` / Blackwell, **CC**) | 269 GB / 2,152 GB | 1.77 TB | **~4 GiB/s** (CC bounce buffer) [web] | **Blocked:** >100 kernels trap on Blackwell [up: `spec/LIMITS.md:125`] + CC attestation | Serving-tier benchmark (`E3`, `E4`) + Blackwell feasibility / micro-kernel probe (`E6`) |
| **Non-CC 8×B200 / 8×B300** (cloud / future) | 8× Blackwell (non-CC) | 192–269 GB / 1.5–2.15 TB | 2–4 TB | ≥50 GB/s [est] | Needs Blackwell port (3–6 eng-mo [est]) | Modeled via roofline projection from `E1` + `E6` |

**Strategic gate on porting to Blackwell:** Before investing 3–6 engineer-months porting >100 CUTLASS/CUDA kernels to `sm_100`/`sm_103`, `E1` + `E6` will answer two quantitative questions:
- What % of FlashProve batch time is actually Tensor-Core GEMM vs. field/NTT/BLAKE2b/streaming?
- Would non-CC B300's 269 GB HBM (enabling `--resident` weights + 2× batch slots) justify a port even if INT64/BLAKE2b speedups are modest?

---

## 4. Economics, Overhead Definitions, and Audit Sampling Math

### 4.1 Critical Distinction: Prefill Overhead ($k_{\text{prefill}}$) vs. End-to-End Serving Overhead ($k_{\text{e2e}}$)

FlashProve's published overhead numbers ("3–5×", "`<4×` on `fastest`", "14.5× on `hidden-bf16`") are defined as **proving time divided by vLLM prefill time** [up: `guide/performance.md:18-20`; web: `anthropic.com/research/progress-on-flashprove`].

In real production serving, a request has $L_{\text{in}}$ prompt tokens (prefill, compute-bound, cheap per token) and $L_{\text{out}}$ generated tokens (decode, memory-bandwidth-bound, expensive per token). Let:
- $r_{\text{pre}}$ = prefill throughput (tok/s/GPU),
- $r_{\text{dec}}$ = decode throughput (tok/s/GPU) at production TPOT SLO,
- $r_{\text{prv}}$ = prover throughput (tok/s/GPU, which processes *both* prompt and reply tokens in a single batched pass).

Then the GPU-seconds required to **serve** one request vs. **prove** it are:
$$T_{\text{serve}} = \frac{L_{\text{in}}}{r_{\text{pre}}} + \frac{L_{\text{out}}}{r_{\text{dec}}}, \qquad T_{\text{prove}} = \frac{L_{\text{in}} + L_{\text{out}}}{r_{\text{prv}}}$$

So the **true end-to-end economic overhead multiplier** is:
$$k_{\text{e2e}} = \frac{T_{\text{prove}}}{T_{\text{serve}}} = \frac{L_{\text{in}} + L_{\text{out}}}{r_{\text{prv}} \left(\frac{L_{\text{in}}}{r_{\text{pre}}} + \frac{L_{\text{out}}}{r_{\text{dec}}}\right)}$$

**Why this changes the economics dramatically [est]:**
- For **prefill-heavy** traffic ($L_{\text{in}} \gg L_{\text{out}}$, e.g., RAG / document summarization), $k_{\text{e2e}} \approx r_{\text{pre}} / r_{\text{prv}} = k_{\text{prefill}}$ (~3–5× on integer `fastest`, ~14.5× on `hidden-bf16`).
- For **decode-heavy** traffic ($L_{\text{out}} \gtrsim L_{\text{in}}$, e.g., reasoning / chain-of-thought / coding agents), $r_{\text{dec}}$ is typically **5–15× slower** than $r_{\text{pre}}$ [est]. Because proving runs at prefill-like parallelism over the *entire* $(L_{\text{in}} + L_{\text{out}})$ sequence, **$k_{\text{e2e}}$ can drop below 1×–2×** on reasoning workloads! Experiment `E3` measures $r_{\text{pre}}, r_{\text{dec}}, r_{\text{prv}}$ on the same cluster to pin down real $k_{\text{e2e}}$ curves across workload mixes.

### 4.2 Probabilistic Audit Sampling: Cost vs. Detection Power

Under disaggregated verifiable serving, a lab proves a cryptographically unpredictable fraction $s \in (0, 1]$ of requests.
- **Fractional compute cost overhead** (assuming identical GPU $/hr for serve and prove; refined in `E7` for heterogeneous pools):
  $$\text{Overhead}(s) = s \cdot k_{\text{e2e}}$$
- **Single-request detection model:** Suppose a cheating operator substitutes a cheaper model (or tampers with outputs) on fraction $q \in (0, 1]$ of requests, and an audited cheated request is detected with probability $d \in (0, 1]$ (e.g., $d \approx 0.95\text{–}0.99$ for sibling-model swap or wrong seed; lower for subtle quantization). After $N$ total API requests, the probability of catching the cheater at least once is:
  $$P_{\text{detect}}(N, s, q, d) = 1 - (1 - s \cdot q \cdot d)^N \approx 1 - \exp(-N s q d)$$
  The number of total requests required to reach detection probability $1 - \alpha$ is:
  $$N_{1-\alpha} = \left\lceil \frac{\ln \alpha}{\ln(1 - s q d)} \right\rceil \approx \frac{\ln(1/\alpha)}{s q d}$$

Exact values at $d = 0.95$ [ours]:

| Sampling Rate $s$ | Cost Overhead at $k_{\text{e2e}} = 4\times$ | Cost Overhead at $k_{\text{e2e}} = 1.5\times$ (decode-heavy [est]) | Cheating Rate $q = 100\%$ ($N_{95}$ / $N_{99}$) | Cheating Rate $q = 10\%$ ($N_{95}$ / $N_{99}$) | Cheating Rate $q = 1\%$ ($N_{95}$ / $N_{99}$) |
|---|---|---|---|---|---|
| **100%** ($s = 1$) | +400% | +150% | 2 / 2 reqs | 31 / 47 reqs | 314 / 483 reqs |
| **10%** ($s = 0.1$) | +40% | +15% | 31 / 47 reqs | 314 / 483 reqs | 3,152 / 4,846 reqs |
| **1%** ($s = 0.01$, 1 in 100) | **+4.0%** | **+1.5%** | **314 / 483 reqs** | **3,152 / 4,846 reqs** | **31,533 / 48,474 reqs** |
| **0.1%** ($s = 0.001$, 1 in 1,000) | **+0.4%** | **+0.15%** | 3,152 / 4,846 reqs | 31,533 / 48,474 reqs | 315,339 / 484,753 reqs |

**FlashProve 30-reply group rule (subtle cheats & quantized servers):**
When honest FP8/int rounding creates single-reply noise, FlashProve judges **groups of 30 replies** ([RFC 0013 §1](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md)). Upstream measured that a **10% part-time sibling/seed cheat** on Nemotron passes a single 30-reply group only **17–27%** of the time [up: `guide/scores.md:51`]. Taking a conservative $p_{\text{pass}} = 0.25$ per 30-reply group [ours]:

| Audited Groups $G$ (30 replies each) | Audited Requests ($30G$) | Total Traffic at $s = 1\%$ ($30G / s$) | Cumulative Detection Probability $1 - 0.25^G$ |
|---|---|---|---|
| 1 | 30 | 3,000 reqs | **75.00%** |
| 2 | 60 | 6,000 reqs | **93.75%** |
| 3 | 90 | 9,000 reqs | **98.44%** |
| 4 | 120 | 12,000 reqs | **99.61%** |
| 5 | 150 | 15,000 reqs | **99.90%** |

At **1% sampling (+4% cost at $k_{\text{e2e}}=4\times$)**, a lab serving 100,000 requests/day (~100M tokens/day at 1K/req) generates **~33 audited groups per day**, detecting a 10% part-time cheater with **>99.6% probability within ~3 hours**.

### 4.3 Economic Deterrence (Incentive-Compatibility Bound)

Let $\Delta c$ be the provider's cost savings per cheated request (e.g., substituting a smaller model or aggressive quantization), and let $F$ be the financial + SLA + reputational penalty incurred upon a verified `ALARM` / `NOT PASSED` fraud proof. A rational operator chooses $q > 0$ only if expected profit exceeds expected penalty:
$$q \cdot N \cdot \Delta c > P_{\text{detect}}(N, s, q, d) \cdot F$$

In the small-cheat regime ($N s q d \ll 1$, where $P_{\text{detect}} \approx N s q d$), $N$ and $q$ cancel out, yielding a remarkably clean **deterrence threshold**:
$$s^* > \frac{\Delta c}{d \cdot F}$$

- If a lab's penalty $F$ for a publicly verifiable cryptographic fraud proof is even $100{,}000\times$ the per-request cheating savings $\Delta c$ (e.g., $F = \$100\text{K}$ SLA/reputation loss vs. $\Delta c = \$0.001$/req saved, so $\Delta c / F = 10^{-8}$), **even $s = 0.1\%$–$1\%$ sampling makes cheating strictly negative-EV at every cheating rate $q$**, provided the sampling is unpredictable and the verifier has public standing.
- Experiment `E7` parameterizes this model with real measured $/M-token serving costs, measured proving costs on Lucid H100/H200, and measured detection powers $d(q)$ from [RFC 0013](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md).

---

## 5. Experimental Program (`E1`–`E8`)

All experiments below are designed to be executed by autonomous profiling/benchmarking agents on the Lucid VCF cluster (`h100-sxm-1`, `h200-01/04/05`, `b300-cc-1`) and recorded with RFC 0016 manifests (`out/runs/<id>/MANIFEST.json`).

### Summary Table

| ID | Experiment | Primary Target | Hardware | Est. Runtime | Key Output Artifact |
|---|---|---|---|---|---|
| **E0** | Cluster preflight & hardware characterization | Verify ECC, no-swap, NVLink, PCIe H2D, disk I/O, CUDA 13.x | `h200-01`, `h100-sxm-1`, `b300-cc-1` | 1 h | `docs/runs/hardware-<node>.md` |
| **E1** | Kernel-family & roofline profiling of FlashProve v0.20.0 | Break down wall time into GEMM, field sum-check, RS/NTT, BLAKE2b, Mamba/MoE, H2D, NVLink | `h100-sxm-1`, `h200-01` | 6–12 h | `perf/PROFILE-<model>-<gpu>.json` + `.md` |
| **E2** | H100 vs. H200 scaling & batch-slot sweep | Measure real speedup from 80→141 GB HBM & 3.35→4.8 TB/s BW (`PROVE_BESIDE=0` vs `5.5` GB) | `h100-sxm-1`, `h200-01` | 8–16 h | `perf/scaling-h100-vs-h200.json` |
| **E3** | True end-to-end overhead ($k_{\text{prefill}}$ vs. $k_{\text{e2e}}$) | Measure vLLM/Dynamo prefill + decode across prompt:output ratios (10:1, 1:1, 1:5) vs. prover | `h200-01`, `b300-cc-1` | 8–12 h | `perf/e2e-overhead-matrix.json` |
| **E4** | Disaggregated serve→prove prototype & cross-GPU score fidelity | Serve on B300/H200 (FP8/NVFP4/BF16), prove asynchronously on H200; measure throughput, latency, & score pass-rate delta | `b300-cc-1` + `h200-01` (or 2× H200) | 12–24 h | `perf/disaggregated-sim.json` |
| **E5** | Nemotron 3 Ultra (550B) proving & memory-envelope benchmark | Measure Ultra `ultra-bf16` (1K & 8K) on 8×H200: tok/s, HBM peak, host RAM, H2D streaming | `h200-01` (with 6–8 TB scratch) | 24–48 h | `perf/ultra-h200-bench.json` |
| **E6** | Blackwell (`b300-cc-1`) kernel-trap audit & micro-benchmarks | Catalog exact trapping kernels on `sm_103`, test BF16 MMA rounding vs. H100, measure CC H2D & `--resident` potential | `b300-cc-1` | 6–12 h | `perf/blackwell-port-audit.md` |
| **E7** | Production economics & sampling simulator | Combine `E2`–`E5` + RFC 0013 detection curves into $/M-token, GPU fleet sizing, and deterrence curves | CPU (local / P2) | 4 h | `tools/economics_model.py` + `perf/economics-tables.md` |
| **E8** | Operational endurance (copy-change, verifier CPU scaling, queue burst) | Measure copy-change downtime, verifier CPU fleet sizing, and burst queueing under diurnal API traffic | `h200-01` + CPU | 8–12 h | `perf/ops-endurance.json` |

---

### Detailed Experiment Specifications

#### `E0`: Cluster Preflight & Hardware Baseline
- **Goal:** Run RFC 0003 acceptance checks A1–A10 on `h200-01` and `h100-sxm-1` (plus read-only hardware check on `b300-cc-1`) before any timed run.
- **Measurements:** `nvidia-smi -L`, `ecc.mode.current`, `nvidia-smi topo -m`, `/proc/swaps`, `MemTotal`, `nvcc --version`, `g++ --version`, `fio` sequential read on `/scratch` and local NVMe, `nvbandwidth` concurrent 8-GPU H2D & D2H.
- **Blocker check:** Confirm `/scratch` quota expansion (≥6 TB needed for Ultra; ≥1.5 TB for Super) and CUDA 13.4–13.9 Apptainer container availability.

#### `E1`: Deep Kernel-Family & Roofline Profiling (Answering RQ1)
- **Models & Keys:** Nemotron 3 Super (`fastest` 10-bit, `hidden` 12-bit, `hidden-bf16`), Llama 4 Maverick (`fastest`, `hidden-bf16`), and mini-Ultra toys at full width (`d_model=8192`, `Mamba heads=256`, `shared=10240`).
- **Protocol (follows [RFC 0015 §4](../../rfcs/0015-performance-targets.md)):**
  - Separate timed runs (15 batches, report batches 1–9 median/range, 3 starts) from profiled runs so profiling perturbation never contaminates throughput numbers.
  - Capture one steady-state batch (batch 5) with:
    ```bash
    nsys profile -t cuda,nvtx,osrt,cublas --cuda-memory-usage=true \
      --gpu-metrics-devices=all --delay <to-batch-5> --duration <1-batch> \
      -o out/prof/<run-id> <prove-cmd>
    nvidia-smi dmon -s pucvmet -d 1 > out/prof/<run-id>.dmon
    pidstat -r -u -h 1 -p <pid> > out/prof/<run-id>.pidstat
    ```
  - *(Note: On Lucid non-CC nodes `nsys` works while `ncu` fails with `ERR_NVGPUCTRPERM`; use `nsys` + `dmon` SM/memory-utilization counters + arithmetic intensity from kernel source, and run `ncu` only if counter permissions are granted or on a bare-metal P3 box.)*
- **Deliverable:** Exact percentage breakdown of batch wall time into 7 buckets:
  1. CUTLASS / Tensor-Core GEMMs
  2. 128-bit field arithmetic & sum-check rounds
  3. Reed–Solomon / NTT encoding
  4. BLAKE2b Merkle tree hashing
  5. Mamba-2 scan & MoE routing/expert kernels
  6. PCIe H2D weight streaming & NVLink peer-access collectives
  7. CPU orchestration / sync / idle bubbles

#### `E2`: Hopper Scaling — H100 (80 GB) vs. H200 (141 GB) & Disaggregation Memory Bonus
- **Hypothesis:** Moving from 8×H100 to 8×H200 improves proving throughput via *two* distinct effects: (a) 1.43× HBM bandwidth (4.8 vs. 3.35 TB/s) on memory-bound kernels, and (b) ~1.8–2× more batch slots/card, amortizing weight streaming. Removing sleeping vLLM (`PROVE_BESIDE=0`, disaggregation) gives an additional measurable jump, especially at 4K–8K contexts.
- **Matrix:** `{h100-sxm-1, h200-01}` × `{1K, 2K, 4K, 8K}` × `{co-located (PROVE_BESIDE=5.5), disaggregated (PROVE_BESIDE=0)}`.
- **Deliverable:** Throughput (`tok/s/GPU`), batch latency, slots/card, proof size (MB), and speedup decomposition (BW effect vs. slot-amortization effect vs. disaggregation effect).

#### `E3`: True End-to-End Overhead ($k_{\text{prefill}}$ vs. $k_{\text{e2e}}$) Across Real Workload Mixes
- **Goal:** Replace single-point "vs. vLLM prefill" overhead with production-realistic end-to-end overhead curves.
- **Workload Mixes:**
  - *RAG / Summarization (prefill-heavy):* 4,096 in / 256 out (16:1) and 1,024 in / 128 out (8:1).
  - *Chat / General (balanced):* 512 in / 512 out (1:1).
  - *Reasoning / Coding Agent (decode-heavy):* 512 in / 2,048 out (1:4) and 1,024 in / 4,096 out (1:4).
- **Serving Baselines:** vLLM (standard co-located) and Dynamo-style disaggregated prefill+decode under realistic TTFT/TPOT SLOs (e.g., TPOT ≤ 30 ms/tok), on `h200-01` (FP8) and `b300-cc-1` (FP8 / NVFP4).
- **Deliverable:** Empirical table of $k_{\text{prefill}}$ vs. $k_{\text{e2e}}$ across all 5 workload mixes and both `fastest` (int) and `bf16` proving routes.

#### `E4`: Disaggregated Serve→Prove Prototype & Cross-Architecture Score Fidelity
- **Goal:** Build and benchmark a lightweight asynchronous serve→queue→prove harness (vLLM serving node → JSONL/NATS queue → dedicated 8×H200 prover node) and test **heterogeneous serving** (e.g., serving FP8/NVFP4 on `b300-cc-1` or `h200-04`, proving on `h200-01`).
- **Critical Fidelity Check:** Run FlashProve's client rule ([RFC 0013](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md)) on replies generated on Blackwell vs. Hopper and measure whether cross-GPU numerical differences change honest group pass rates.
- **Metrics:** End-to-end client TTFT/TPOT (verify zero regression), proof-delivery lag (p50/p95/p99), prover GPU utilization (target >95%), host RAM savings, and cross-architecture honest pass rates.

#### `E5`: Nemotron 3 Ultra (550B-A55B) Proving Benchmark on 8×H200
- **Goal:** Execute NemoFlash's `ultra-bf16` (1K and 8K) on `h200-01` (prover-only mode first to fit comfortably in 2.01 TB host RAM, then degraded serving mode per [RFC 0003 §6](../../rfcs/0003-hardware-platform.md)).
- **Measurements:** Validate SPEC §8's `[est]` 100–170 tok/s/H200 at 1K (112 vs. 120 slots), 8K throughput, proof size, 1-core verification time, and H2D streaming fraction of batch time.

#### `E6`: Blackwell (`b300-cc-1`) Port Feasibility & `--resident` Weight Analysis
- **Goal:** Produce concrete engineering evidence for/against porting FlashProve to Blackwell (following up on the discussion with the FlashProve authors).
- **Steps:**
  1. Compile FlashProve's CUDA targets for `sm_100a` / `sm_103a` inside a CUDA 13.x container and extract the exact list and root-cause taxonomy of every kernel that traps or fails to compile (CUTLASS `Sm90` WGMMA, TMA descriptors, inline PTX, etc.).
  2. Run a standalone BF16 MMA rounding micro-test on `b300-cc-1` vs. `h200-01` to check `spec/LIMITS.md:132`.
  3. Measure actual `b300-cc-1` CC overhead (H2D/D2H bandwidth, kernel launch latency, attestation overhead) and model **non-CC B300 with `--resident` weights** (using `E1`'s kernel breakdown + 269 GB HBM capacity) to quantify the exact expected speedup of a Blackwell port.

#### `E7`: Production Economics & Sampling-Deterrence Model
- **Goal:** Build a reproducible, dependency-free Python tool (`tools/economics_model.py`) that ingests measured numbers from `E2`–`E5` and detection rates from RFC 0013, and outputs:
  - $/1M tokens served vs. $/1M tokens proved (at 100%, 10%, 1%, 0.1% sampling) across H100, H200, and projected B200/B300 market $/GPU-hr rates `[est]`.
  - GPU fleet sizing for labs at **1B, 10B, and 100B tokens/day**.
  - Detection-probability and time-to-detection curves $P_{\text{detect}}(t, s, q)$ for full swaps, NVFP4 swaps, FP8 KV-cache swaps, and part-time cheaters ($q \in \{1\%, 5\%, 10\%, 50\%, 100\%\}$).
  - Minimum economically secure sampling rate $s^*$ as a function of slashing/SLA penalty $F$.

#### `E8`: Production Operations & Endurance
- **Goal:** Measure the hidden operational costs that rarely appear in micro-benchmarks:
  - Copy-change downtime (~42–60 min every ~17,000 batches) and hot-standby prover rotation strategies to keep zero-downtime SLAs.
  - Verifier CPU fleet sizing (at 0.3–0.6 s/reply on 1 core, how many CPU cores are needed per 8×GPU prover node — e.g., at 2,260 tok/s × 8 GPUs ≈ 18 replies/s at 1K, ~6–11 CPU cores keep up in real time [est]).
  - Queueing behavior under realistic 3× peak-to-average diurnal API traffic.

---

## 6. Agent Execution Plan (Parallel Workstreams)

Once the Lucid cluster prerequisites (`E0`: `h200-01` access + `/scratch` quota bump) are cleared, autonomous agents can execute this research phase in four parallel tracks:

| Agent Track | Experiments | Dependencies | Outputs |
|---|---|---|---|
| **Track 1 — Profiler Agent** | `E0`, `E1`, `E2` | `h100-sxm-1` + `h200-01` | Kernel breakdown JSONs, roofline charts, H100 vs. H200 scaling report |
| **Track 2 — Disaggregation & Serving Agent** | `E3`, `E4`, `E8` | `h200-01` (+ `b300-cc-1` or `h200-04`) | `k_e2e` matrix, disaggregated harness, cross-GPU fidelity table, ops report |
| **Track 3 — Frontier Scale & Blackwell Agent** | `E5`, `E6` | `h200-01` (6–8 TB scratch) + `b300-cc-1` | Ultra 550B benchmarks + Blackwell kernel-trap audit & `--resident` ROI study |
| **Track 4 — Economics & Paper Synthesis Agent** | `E7` + Paper Draft | Consumes JSONs from Tracks 1–3 | `tools/economics_model.py`, deterrence proofs, figures, and paper draft |

---

## 7. Target Paper & Public Report Outline

**Working Title:** *Disaggregated Verifiable Inference: Hardware Regimes, Serving Architectures, and the Economics of Audited Frontier AI*

1. **Introduction:** From cryptographic feasibility (FlashProve v0.20.0) to production economics; why co-located turn-taking hides the true systems design space.
2. **Background:** FlashProve's IOP/sum-check/RS/BLAKE2b pipeline, weight-streaming memory model, and group-score verification; NVIDIA Dynamo's prefill–decode disaggregation.
3. **Profiling FlashProve (`E1`, `E2`):** First detailed kernel-family and roofline breakdown of a frontier ZK inference prover across Hopper GPUs (H100 vs. H200), integer vs. BF16 routes, and 120B–550B hybrid MoE models (`E5`).
4. **Hardware Regimes & Frontier GPUs (`E2`, `E6`):** What actually accelerates proving (HBM capacity & slot amortization vs. HBM BW vs. PCIe H2D vs. Tensor Cores vs. INT64/BLAKE2b); Confidential Computing's 4 GiB/s streaming trap; concrete ROI analysis of a Blackwell (`sm_100`/`sm_103`) port and `--resident` weights.
5. **Three-Tier Disaggregated Verifiable Serving (`E3`, `E4`, `E8`):** Architecture, asynchronous commit-then-prove protocol, zero-latency serving, cross-architecture numerical fidelity, and operational endurance (copy-change rotation, verifier CPU scaling).
6. **The Economics of Probabilistic Verifiable Inference (`E3`, `E7`):** Prefill vs. end-to-end overhead ($k_{\text{prefill}}$ vs. $k_{\text{e2e}}$ across chat, RAG, and reasoning workloads); closed-form and empirical detection-vs-cost curves at 0.1%–100% sampling; incentive-compatibility deterrence theorem; lab-scale cost tables (1B–100B tok/day).
7. **Deployment Playbook & Open Arena Recommendations:** Concrete hardware/sampling recipes for AI labs, API routers, and independent audit arenas (`inferenceproofs.ai`).

---

## 8. References

- FlashProve repository: `https://github.com/anthropics/FlashProve` (pinned at `c0b901329435f3060a9b98720529ef1d5575ae69`) [up]
- Anthropic, *Progress on FlashProve* (`https://www.anthropic.com/research/progress-on-flashprove`, accessed 2026-12-21) [web]
- NVIDIA Dynamo (`https://www.nvidia.com/en-us/ai/dynamo/`, accessed 2026-12-21) [web]
- Inference Proofs Arena (`https://www.inferenceproofs.ai/p/flashprove`, accessed 2026-12-21) [web]
- Verifiable Studio / Lucid VCF cluster docs (`https://docs.verifiable.studio/`, accessed 2026-12-21) [web]
- Repo docs: [docs/SPEC.md](../SPEC.md), [04-resource-model.md](04-resource-model.md), [RFC 0003](../../rfcs/0003-hardware-platform.md), [RFC 0009](../../rfcs/0009-prover-memory-plan.md), [RFC 0013](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md), [RFC 0015](../../rfcs/0015-performance-targets.md), [RFC 0017](../../rfcs/0017-beyond-phase-one.md)
