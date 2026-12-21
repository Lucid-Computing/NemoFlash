# 04: Resource model

What it costs to prove Nemotron 3 Ultra with FlashProve, how each cost scales, and what hardware it implies. Every number is tagged as in [AGENTS.md](../../AGENTS.md#evidence-standard-non-negotiable). Upstream is cited as `upstream:path:line` at `c0b901329435f3060a9b98720529ef1d5575ae69`.

Nothing here has been measured on Ultra. Every Ultra figure is `[ours]` (exact arithmetic from the config) or `[est]` (an extrapolation with stated assumptions). RFC 0009 says how M1 replaces the `[est]` figures with `[measured]` ones.

---

## 1. The model's sizes, as the cost drivers see them

| Driver | Super | Ultra | Ratio | Source |
|---|---|---|---|---|
| Backbone parameters | 120,668,687,360 | 549,308,968,960 | 4.55 | [ours] `tools/nemotron_params.py` |
| Active parameters per token (excluding embedding lookup) | 12,233,346,048 | 54,985,076,736 | 4.50 | [ours] |
| BF16 backbone bytes | 0.241 TB | 1.099 TB | 4.55 | [ours] |
| Checkpoint on disk, including MTP | 0.247 TB | 1.121 TB | 4.54 | [hf] `model.safetensors.index.json` `total_size` = 1,121,049,257,984 |
| FlashProve layers (stages) | 48 | 60 | 1.25 | [ours]; one stage a layer [up: `spec/PROTOCOL.md`] |
| d_model | 4096 | 8192 | 2 | [hf] |
| Mamba heads | 128 | 256 | 2 | [hf] |
| Expert hidden × top-k | 2688 × 22 | 5120 × 22 | 1.90 | [hf] |
| Latent / shared hidden | 1024 / 5376 | 2048 / 10240 | 2 / 1.90 | [hf] |
| Attention heads (KV) | 32 (2) | 64 (2) | 2 | [hf] |
| Largest FlashProve layer | — | 11,364,592,384 weights | — | [ours] |

Two ratios govern almost everything [ours: the table above, `tools/nemotron_params.py`]:
- **total weights, ×4.55**, which drives host RAM, disk, commit time and the per-batch passes over all weights;
- **work per token, ×4.50**, which drives prover time.

They are nearly equal for Ultra. As a result, prover-time extrapolation is insensitive to how a batch's cost splits between them (§5).

## 2. What scales with what

| Resource | Scales with | Evidence |
|---|---|---|
| Host RAM | Total weights: converted weights live in the OS page cache and are pinned, plus a prover overhead, plus vLLM's sleeping copy | "The weights stay in the operating system's file cache … A few threads for each card pass them through small pinned buffers" [up: `prover/fetch.cu:5-7`]; "a first program takes 1.0 TB of the host's memory, 0.8 of it for the weights" [up: `run/ROOMS.md:160`]; "Asleep, vLLM … pins 570 GB of the host, beside the prover's 790" [up: `run/README.md:237`] |
| Host→GPU traffic per batch | Total weights, every batch: each card takes one run of a shared buffer and hands it to its peers | [up: `prover/fetch.cu:5-7`] |
| Per-card HBM | Tokens per card (slots × length) × the widest layer's per-row costs (Mamba heads, top-k × expert hidden, attention heads × length), plus vocab × d_model; weights on a card matter little | [up: `functions/exact/takes.py:56-68`, `functions/hybrid/takes.py:20-24`, `spec/TAKEN.md:50`]; §3 |
| Prover time per batch | Work per token × tokens per batch, plus per-batch passes over all weights (running fold, openings), plus per-stage fixed costs | [up: `guide/performance.md:3-29`]; §5 |
| Proof size | Held near 25 MB by a byte price; grows slowly with stages | "kit.py tells a proof's size over 25 MB … and refuses it if it passes 64 MiB" [up: `spec/LIMITS.md:72`]; "The default prices of a byte suit an H100's slots, so a batch with more can pass 25 MB" [up: `spec/LIMITS.md:125`] |
| Planning RAM and time | Program size: layers × tables | "an hour and 150 GB (400 with a class's samples …)" [up: `README.md:107`]; `PLANNERS=N` caps at 36 GB each [up: `plan/common.py:7`] |
| Lean keep / klq | Schedule size: layers × tables | [up: `lean/RUNS.md:116`] |
| Disk | Checkpoint + converted + kept trees + indexes + vLLM's copy | [up: `run/setup.py:92-97`, `run/README.md:27-30`] |
| Commit and copy change | Total weights | [up: `guide/performance.md:37,61`] |

## 3. Per-card HBM

### 3.1 The formula

Upstream estimates the bytes on one card from fits to measured loads [up: `spec/TAKEN.md:50`]. The estimate is coded in `functions/exact/takes.py:56-68` and, for the hybrid shape, `functions/hybrid/takes.py:20-24`. The thresholds are `ROOMY, ROOM = 70e9, 88e9`; past the first, "a key is fitted, and buffers may wait on the host" [up: `functions/exact/takes.py:20`].

`tools/hbm_estimate.py` ports that arithmetic unchanged [ours]. It reproduces upstream's listed hidden-bf16 slots exactly: 13/6/2/1 slots per card at 1K/2K/4K/8K, i.e. the 104/48/16/8 requests of `examples/hidden-bf16-8K.par:15-18` [up]. The unit test `tests/test_tools.py::HbmEstimate::test_reproduces_upstream_listed_slots` holds it there.

For cards other than the H100 we scale the room by HBM capacity: `room = 88e9 × HBM_GB / 80`. This is an **assumption** [est]. It is checked in M1 by `run/long/fit.py`, which reads the card's real memory from `nvidia-smi` [up: `run/long/fit.py:57-63`].

### 3.2 Results

`python3 tools/hbm_estimate.py configs/nemotron-3-ultra.json` [ours, est]:

```
 HBM GB  room GB   1024   2048   4096   8192   slots per card (x8 = requests per batch)
     80     88.0      7      3      1      0
    141    155.1     15      7      3      1
    192    211.2     21     10      4      1
bytes at one slot per card (GB): 1024: 38.9, 2048: 42.3, 4096: 61.1, 8192: 119.1
```

`python3 tools/hbm_estimate.py configs/nemotron-3-super.json` (Super as a public text alone; the listed class key gives it 13/6/2/1) [ours, est]:

```
 HBM GB  room GB   1024   2048   4096   8192
     80     88.0     15      7      3      1
    141    155.1     30     15      6      2
    192    211.2     42     21      9      3
```

`python3 tools/hbm_estimate.py --class-bounds` (upstream's hidden-bf16 class) [ours]:

```
 HBM GB  room GB   1024   2048   4096   8192
     80     88.0     13      6      2      1
    141    155.1     27     13      5      1
    192    211.2     39     18      7      2
```

### 3.3 What fills a card

The terms of the formula, in GB, for Ultra [ours, est; from the formula's own terms]:

| Load | rows (slots × n) | stream base `rows·(108,000 + 101 d)` | attention (incl. scores) | Mamba scan `rows·(14,400 H + 12,000 G)` | experts `rows·(25 k h + 83 s + 100 (L + E))` | estimate |
|---|---|---|---|---|---|---|
| Ultra, 15 slots × 1K | 15,360 | 14.4 | 28.8 | 58.1 | 60.2 | 154.0 |
| Ultra, 1 slot × 8K | 8,192 | 7.7 | 61.9 | 31.0 | 32.1 | 119.1 |
| Super, 15 slots × 1K | 15,360 | 8.0 | 14.6 | 29.8 | 31.9 | 84.0 |

- At 1K the Mamba scan and the routed experts dominate, and both double from Super to Ultra: 256 heads against 128, and 22 × 5120 against 22 × 2688 [hf; est: the table above, `tools/hbm_estimate.py`].
- At 8K the attention scores dominate. They grow with heads × n², and Ultra has 64 heads [hf; est: the table above].
- Weights resident on a card are small, because weights stream: the largest half's are ~1.5 G elements.

**Consequence.**
- On an 80 GB H100, Ultra gets 7 slots per card at 1K (56 requests a batch) and **no 8K slot at all**: one slot needs ~119 GB [est: `tools/hbm_estimate.py`, upstream's fitted formula outside its fitted range].
- On an H200 it gets 15/7/3/1 slots, i.e. 120/56/24/8 requests, about upstream's own hidden-bf16 numbers.
- The 15th slot at 1K is marginal. It needs 154.0 GB against a proportional room of 155.1e9. Under [RFC 0009](../../rfcs/0009-prover-memory-plan.md)'s additive room (`88e9 + (card − 84.9e9)`, ≈ 153.3e9) only 14 fit. So the plan is 112 requests at 1K, with 120 if a fit allows [est].

This is the main reason for RFC 0003's choice of H200.

### 3.4 Caveats

- The formula was fitted on loads up to the hidden-bf16 class bounds: d_model 5120, Mamba heads 128, latent 1024, expert hidden 2688. Ultra lies outside that range on every one of these. Upstream itself notes "These are fits to loads, so cards may still fill" [up: `spec/TAKEN.md:50`].
- Keys whose estimate passes 70e9 bytes a card go through `run/long/fit.py`, which "fits the key to the cards … and buffers may wait on the host" [up: `spec/TAKEN.md:50`]. In bf16 that has **not run**: "Not run are … keys past 70 x 10^9 bytes" [up: `spec/TAKEN.md:46`]. On an H200 every Ultra key passes 70e9.
- The prover's own default room is 83.5e9 bytes, less pinned and matrix bytes [up: `prover/program.cpp:884`]. Setup passes `--room 78.2` for the hybrid shape [up: `run/setup.py:87-91`]. Both are H100 numbers that RFC 0009 re-derives.

## 4. Host RAM

### 4.1 Measured upstream

| Fact | Source |
|---|---|
| Maverick's prover pins 0.8 TB of host memory and wants 1.0 | [up: `run/ROOMS.md:72`] |
| "a first program takes 1.0 TB of the host's memory, 0.8 of it for the weights, and its slow route 1.5" | [up: `run/ROOMS.md:160`] |
| Asleep, vLLM pins 570 GB of the host beside the prover's 790 (Maverick) | [up: `run/README.md:237`] |
| On 1.9 TB hosts it passed only with the checkpoint dropped from cache; one call ended for want of host memory | [up: `run/ROOMS.md:72`] |
| `start.py` accepts a host with MemTotal ≥ 1.7 (in units of 2^30 KiB, i.e. TiB) | [up: `start.py:133-136`] |
| bf16 refuses "more weights than the host holds" | [up: `spec/TAKEN.md:123`] |

### 4.2 Ultra [est]

| Item | Size | Assumption |
|---|---|---|
| Converted weights in page cache, pinned | 1.10 TB | Equal to the BF16 backbone; Maverick's 0.8 TB matches its BF16 size |
| Prover overhead beyond weights | 0.20–0.25 TB | Maverick's 1.0 − 0.8; scaled modestly for depth |
| vLLM asleep (FP8 routed experts + BF16 rest) | ~0.65 TB | 515.4B expert params × 1 B + ~34B other params × 2 B ≈ 0.58 TB of weights, plus a KV and Mamba cache capped at 8 GiB a card (RFC 0012); uncapped, ~0.9 TB |
| OS, page-cache slack, tools | ~0.2 TB | |
| **Total, serving and proving on one host** | **≈ 2.2 TB** | As SPEC §6.6 |
| Slow route (faults) | +0.5 TB over the first program | Maverick: 1.5 against 1.0 [up: `run/ROOMS.md:160`] |

So a 2 TB host cannot hold both the prover and a sleeping vLLM for Ultra, and cannot take the slow route at all. A 4 TB host holds both with ~1.8× headroom, and holds the slow route too. This sets RFC 0003's 4 TB. The degraded 2 TB mode follows upstream's own pattern for long keys: vLLM's files leave the cache and each turn reads them from disk [up: `run/ROOMS.md:160`].

## 5. Prover time

### 5.1 Measured upstream (8×H100)

| Spec / model | tok/s per H100 | Requests a batch | Batch | Source |
|---|---|---|---|---|
| hidden-bf16, Maverick | 738 | 104 | 17.5 s | [up: `guide/performance.md:13,16`] |
| hidden-bf16, Nemotron 3 Super | 627 | 104 | 20.6 s | [up: `guide/performance.md:14,16`] |
| bf16 (exact), Maverick, to1K … to8K | 840, 751, 544, 374 | 104, 48, 16, 8 | — | [up: `guide/performance.md:73-75`] |
| hidden-bf16 length keys, Nemotron, 1K … 8K | 630, 589, 467, 367 | — | — | [up: `guide/performance.md:16`] |

Check: 104 requests × 996 tokens / (20.6 s × 8) = 628 tok/s per GPU, which matches Super's 627 [ours].

### 5.2 Ultra [est]

Model a batch's time as three parts:
- work proportional to tokens × work per token;
- passes over all weights;
- per-stage fixed costs.

For Ultra against Super these scale by 4.50, 4.55 and 1.25. The last is small in a batch that takes tens of seconds. Under any split between the first two, the per-GPU rate on the same card is

```
rate_Ultra ≈ 627 / 4.5 ≈ 139 tok/s per GPU            (H100-equivalent, tuned as Super is)
```

Adjustments, each an assumption:

| Factor | Range | Why |
|---|---|---|
| H200 over H100 | ×1.0–1.3 | Same tensor throughput; HBM bandwidth 4.8 vs 3.35 TB/s helps memory-bound kernels only (NVIDIA datasheets). Field arithmetic is integer-ALU bound |
| Bigger batch (120 vs 104 requests) | ×1.0–1.05 | Amortises the per-batch weight passes, if those are a large share |
| Untuned at new widths | ×0.7–1.0 | Kernels and the planner's layouts were picked on Super and Maverick [up: `guide/performance.md:29` "The settings were picked on these models and GPUs"]; "In Mamba rows with widely spread values take a slower route" [up: `spec/MIXED.md:96`] |

Result: **~100–170 tok/s per H200 at 1K, central ~140** [est]. The 8K rate scales like upstream's length keys: Super went 630 → 367 from 1K to 8K, ×0.58, which gives **~60–100 tok/s per H200 at 8K** [est].

Batch time follows from rate and batch size:

```
T_batch = requests × tokens / (8 × rate)
1K, H200: 120 × 996 / (8 × {170, 140, 100}) = {88, 107, 149} s
1K, H200 at 112 requests (RFC 0009): 112 × 996 / (8 × {170, 140, 100}) = {82, 100, 139} s
```

The bandwidth needed to stream weights is not the bottleneck. 1.1 TB a batch over ~107 s is ~10 GB/s across the host, against PCIe Gen5 links of ~50 GB/s per card [est]. The stream is overlapped with compute [up: `prover/fetch.cu:3`; `prover/program.cpp:650` "they come at the end of the batch before"].

### 5.3 Timeouts

- Cards wait at most ~2 minutes for each other, and 20 minutes for the host, before the prover gives up [up: `spec/LIMITS.md:131`; `prover/main.cpp:304`, `120 * patience()`, with `--patience` up to 30 [up: `prover/main.cpp:67`]].
- One Ultra stage averages ~1.5–2.5 s (≈107 s over 60 stages), well inside the 2 minutes [est].
- The slow route is different: a crafted-weight case took 36 s for 2 of 13 slots on Maverick, "which scales to 130 to 215 s, past the service's wait of 126 s" [up: `spec/LIMITS.md:131`]. Ultra's slower stages bring that limit closer. RFC 0009 tracks it.

## 6. Proof size, setup, Lean

| Item | Upstream (measured) | Ultra [est] | Assumption |
|---|---|---|---|
| Batch proof | 24.7 MB hidden-bf16 [up: `guide/performance.md:14`]; 24.0 MB bf16 at 8K [up: `guide/performance.md:65`] | 25–35 MB; cap 64 MiB | Stages ×1.25; byte price unchanged; "a batch with more [slots] can pass 25 MB" [up: `spec/LIMITS.md:125`] |
| Client's first fetch | 13.1 MB hidden-bf16 [up: `guide/performance.md:14`] | 15–20 MB | Grows with programs and key |
| Planning a PK (with Lean) | hidden-bf16 55 min, 110 GB; bf16 32 min, 69 GB [up: `run/README.md:29-30`] | 1.5–2.5 h, 150–300 GB | Program size ×1.25–2 (depth and wider tables) |
| Commit alone | 36 min bf16 Maverick (format III) [up: `guide/performance.md:61`] | ~50 min | ∝ total weights: 549/400 |
| A copy change (link) | 42 min in bf16 [up: `guide/performance.md:37`] | ~58 min | ∝ total weights |
| Batches a copy serves | 17,000 in hidden-bf16 [up: `guide/performance.md:37`; `examples/hidden-bf16.par:2`] | 17,000 ≈ 21 days at 107 s a batch | proofs = 17000 kept |
| Lean `klv keep` | 1,710 s, 52 GiB; seals 158 s, 19 GiB [up: `lean/RUNS.md:116`] | 0.6–1.2 h, 65–110 GiB | ×1.25–2 |
| Lean `klq` | 3,401 s, 79 GiB [up: `lean/RUNS.md:116`] | 1.2–2 h, 100–160 GiB | ×1.25–2 |
| lean-spec spec-check | 100 min, 94 GiB (1K); 78 min, 206 GiB and 58 min, 293 GiB (8K) [up: `lean/RUNS.md:163-164`] | up to ~3.5 h; up to ~600 GiB at 8K | ×1.25–2 |
| Lean build | 3 h on 46 cores, 38 GB, 45 GB disk [up: `run/README.md:154`] | same | Independent of the model |
| `keep --text` (emit), per key | hidden: 90–150 min, 120–200 GB [up: `run/README.md:156`] | 2–5 h, 150–400 GB | ×1.25–2 |
| Check of `readable/` | "over a day, 1 TB; never run" [up: `run/README.md:156`] | ≥ 1 day, ≥ 1 TB | Needed only for listed keys (RFC 0011) |

The ×1.25–2 factor is the depth ratio (60/48) at the low end. At the high end it allows tables to grow with width where the planner unrolls them. Nothing upstream measures how Lean or the planner scale with width; M1's toys at full width give the first data point (RFC 0009 §Test).

## 7. Disk

Upstream's own budget table [up: `run/setup.py:92-97`]:

```
"keep":      exact=1230, hybrid=1230   (GiB)
"index":     210 per key family
"converted": super=220, hybrid=225
"served":    730
```

`kept_gib` sizes the kept trees by the code's length, capped at 2^34 [up: `run/setup.py:345-348`]:

```python
def kept_gib(setup, usual):
    n = max(... "n" of the commit ops ...)
    return 20 + usual * min(n, most := 2 ** (34 if usual > 1000 else 32)) // most
```

So the hybrid keep budget saturates at 1,250 GiB. If Ultra's commit needs n = 2^35, the estimate under-asks, because `min` hides it. RFC 0009 makes that an explicit check.

Ultra [est]:

| Item | Size | Basis |
|---|---|---|
| Checkpoint (BF16, with MTP) | 1.12 TB | [hf] |
| Converted files | ~1.0–1.1 TB | Super: 225 GiB from a 0.247 TB checkpoint |
| Kept trees (two copies) | ~1.25–1.35 TiB | `GIB["keep"]["hybrid"]` 1,230 GiB; may grow with n |
| Indexes | 210 GiB per key family; ~70 GB each index [up: `guide/performance.md:55`] | 1K key: ~0.2 TiB; with 8K length keys ~0.6 TiB |
| vLLM's served copy | 0.6–0.75 TB | `GIB["served"]` 730 GiB upstream; FP8 experts ~0.6 TB |
| Proofs, logs, records | ~0.1 TB per few weeks | |
| **Total, 1K** | **~4.3–5.0 TB** | |
| **With 8K, links (twin and root)** | **~6–7 TB** | Linked sites added 180 GiB on Maverick [up: `run/ROOMS.md:75`] |

A 16 TB NVMe volume holds two upstream versions' worth of keys side by side. Keys never carry across versions, so during a rebase both sets live at once.

## 8. Hardware verdict

| Platform | Shape bounds (B1–B5) | Per-card HBM | vLLM writer (FP8 MoE) | Host RAM | Kernels | Verdict |
|---|---|---|---|---|---|---|
| 8×H100 80 GB, 2 TB | must widen anyway | 7 slots at 1K; **0 at 8K** [est] | ~585 GB > 8 × 80 × 0.85 = 544 GB [est]; needs a 4-bit writer | ~2.2 TB > 2 TB [est] | run | **No** |
| **8×H200 141 GB, 4 TB** | must widen | 14/7/3/1 slots planned (15 at 1K if the M1 fit allows) [est] | ~585 GB < 8 × 141 × 0.85 = 959 GB [est] | ~2.2 of 4 TB | sm_90: same binary [up: `Makefile:38`] | **Yes (reference)** |
| 8×B200 192 GB | must widen | 21/10/4/1 slots [est] | fits | as H200 | "over 100 of its about 1,450 kernels compile to traps for Blackwell" [up: `spec/LIMITS.md:125`]; port all Sm90 CUTLASS collectives | **Later** (RFC 0017) |

The 0.85 is upstream's `gpu_memory_utilization` for the writer [up: `run/write.py:196`; see RFC 0012].

## 9. Beyond Ultra

### ~1T parameters, ~100B active (a hypothetical hybrid) [est]

- **Weights.** ~2 TB BF16. This is still under the total cap of 51 × 26,095,796,224 = 1.331e12 weights [up: `spec/TAKEN.md:48`, `functions/exact/takes.py:19,45`] only if total weights stay ≤ 1.33T. Each layer must stay ≤ 26.1e9 weights, so ≥ 40 layers at 1T.
- **Host.** ~2 TB of weights + 0.3 TB overhead + ~1 TB vLLM FP8 ≈ 3.5 TB: a 4 TB host at its limit.
- **Serving.** FP8 ~1 TB does not fit 8 × 141 × 0.85 = 959 GB. Serving needs B200 or a 4-bit writer.
- **Streaming.** ~250 GB a card a batch.
- **Depth.** Within RFC 0007's 64.

**Verdict:** one node of B200 after a Blackwell port, or H200 with a 4-bit writer.

### ~2.8T (Kimi K3 class) [est]

- BF16 is ~5.6 TB: above the protocol-level total cap (1.33e12 weights), above any single host's practical RAM, and above any 8-card HBM for serving.
- More than 8 cards changes the protocol parameter `cards`, `MAX_CARDS = 8` [up: `prover/machine.h:30`; `spec/PARAMETERS.md:23`], and the soundness note "≤ 2^31 points, which holds on up to 8 cards" [up: `spec/SECURITY.md:199`].
- Kimi K3's blocks (KDA, gated MLA, AttnRes, SiTU-GLU, MXFP4) are new functions.

**Verdict:** a new system version, not a port (RFC 0017).

## 10. What to measure first (feeds RFC 0009)

1. `run/long/fit.py` on a toy at Ultra's full width and 2 to 7 layers on one H200, against `tools/hbm_estimate.py`. This tests the room-scaling assumption.
2. Peak RSS of the prover with Ultra-sized weight files, using made-up weights at full size (`./fp draw`), on P1.
3. One batch's wall time at 1K on P1 with made-up weights. This tests §5's 100–170 tok/s.
4. Planning time and RAM for `ultra-bf16` on P2. This tests §6.
