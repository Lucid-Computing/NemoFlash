---
name: resource-estimate
description: Use when estimating GPU memory (HBM), slots per card, host RAM, disk, wall time or proof size for a model, key or machine, as in RFCs 0003, 0009, 0010 and 0015, or when checking someone else's estimate. Triggers include "will it fit", "how much RAM or disk", "how long will it take", "how many requests per batch".
---

# Estimating resources

No Ultra run exists yet. Every number here is an extrapolation and is written `[est]`, with its inputs beside it. It becomes `[measured]` only with a run ID.

## 1. HBM and slots per card

Use `tools/hbm_estimate.py`. It ports upstream's fitted formula (`upstream:functions/exact/takes.py:56-68`, `functions/hybrid/takes.py:20-24`; prose in `spec/TAKEN.md:50`).

```
python3 tools/hbm_estimate.py configs/nemotron-3-ultra.json --hbm 80 141 192
python3 tools/hbm_estimate.py --class-bounds        # sanity: must print 13 6 2 1 at 80 GB
```

- **Room.** Upstream's `ROOM = 88e9` bytes on an 80 GB H100 (`functions/exact/takes.py:20`). For other cards the tool scales it by HBM capacity, which is an assumption; state it.
- **Range.** The formula is "fitted to loads" at sizes up to the hidden-bf16 class bounds (d_model 5120, 128 Mamba heads). Ultra (8192, 256 heads) is **outside** that range. Say so.
- **Dominant terms for Ultra:** rows × (108,000 + 101·d), the scan's rows × 14,400 × heads, and the experts' rows × 25 × top_k × hidden.
- **Past 70e9 bytes a card** (`ROOMY`), upstream fits keys with `run/long/fit.py`, and buffers may wait on the host. This has **not run** in bf16 (`spec/TAKEN.md:46`).

## 2. Host RAM

The components are listed below. Get the parameter counts from `tools/nemotron_params.py`.

| Component | Rule | Source |
|---|---|---|
| Converted weights in page cache | ≈ 2 bytes × backbone params (bf16) | `upstream:prover/fetch.cu:3-7`; Maverick "pins 0.8 TB … wants 1.0" (`run/ROOMS.md:72`) |
| Prover overhead | ≈ 0.2–0.25 TB beyond the weights | `run/ROOMS.md:160` ("1.0 TB … 0.8 of it for the weights") |
| Sleeping vLLM | its host copy: FP8 experts plus bf16 rest | `run/README.md:237` (570 GB for Maverick) |
| OS and slack | ≥ 0.2 TB | judgement; state it |

For Ultra: ~1.1 + 0.25 + 0.6 + 0.2 ≈ 2.15 TB [est] (SPEC §6.6). Upstream's start check reads MemTotal in kB / 2^30 (`start.py:133`), so its "2 TB" is about 1.7 TiB.

## 3. Disk

Add up:
- checkpoint (bf16 ≈ 2 B/param, plus MTP);
- converted copy;
- kept trees: `run/setup.py:92-97` gives hybrid "keep" 1230 GiB; `kept_gib` caps n at 2^34 (`run/setup.py:345-348`), so check whether Ultra needs 2^35;
- about 70 GB (or 210 GiB in setup's table) per index or key;
- the optional vLLM copy;
- proofs and logs.

Ultra comes to ≈ 4.5–5 TB at 1K keys, and 6–7 TB with 8K keys and links [est].

## 4. Time

Scale from the nearest measured upstream number (`guide/performance.md`, `run/README.md:27-30`, `lean/RUNS.md`), and name each factor:

- **Prover throughput:** inversely with active params, from Super's hidden-bf16 627 tok/s/H100 (12.23B active → 54.99B: ×0.22), plus weight streaming (≈ total bf16 bytes / 8 per card per batch over PCIe). HBM bandwidth helps the memory-bound parts. Give a range, not a point.
- **Commit and copy change:** with total weights (bf16 Maverick: 36 and 42 min).
- **Planning:** with program size (layers × tables). hidden-bf16 took 55 min and 110 GB.
- **Lean keep and klq:** with schedule size. hidden-bf16 took 1,710 s and 52 GiB for keep, 3,401 s and 79 GiB for klq. Roughly linear in layers and widths, an assumption no upstream run measures.
- **Proof size:** about 23–25 MB, held by the byte price; it grows slowly with stages and column height. The cap is 64 MiB.

## 5. Writing it down

- One line per number: value, `[est]`, inputs, formula or tool command.
- Keep ranges as ranges. Don't average them into a point.
- Compare with the machine budget, and say which resource binds first.
- When a run measures it, replace the estimate with `[measured]` plus run ID, and keep the estimate in a footnote so the error of the method is visible.
