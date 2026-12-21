---
rfc: 0012
title: Serving Ultra with the vLLM writer
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0003, 0009]
supersedes: []
milestone: M3
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---
# RFC 0012: Serving Ultra with the vLLM writer

## Summary

Ultra's replies are written by upstream's writer, `run/write.py`: "stock vLLM 0.32.0 with the noise of spec/ENDS.md" [up: `run/write.py:3`]. It uses the pinned venv of `run/writer.txt`: vLLM 0.32.0, torch 2.13.0, flashinfer-python 0.7.0.post1 and transformers 5.19.0 [up: `run/writer.txt:43,177,183,192`].

We keep every upstream setting that the `ssm_state_size` branch applies to Nemotron [up: `run/write.py:195-201`]: TP = 8, online FP8 per-channel MoE, `mamba_ssm_cache_dtype="float16"`, the Triton MoE backend, and no prefix cache. We change two things, in one patch `writer-ultra`:
1. an explicit `kv_cache_memory_bytes` for Ultra, which bounds the host memory a sleeping vLLM pins;
2. seats sized to one prover batch.

MTP speculative decoding, NVIDIA's stochastic Mamba rounding and the FlashInfer Mamba backend stay **off**. Thinking stays off, as upstream renders every template [up: `third_party/transformers/template.py:46-50`].

## Motivation

The proof scores tokens; it never sees how they were written. The writer still matters for three reasons:
- **Pass rates.** A writer whose bf16 store points differ from what the proof's roundings were fitted against raises honest gaps, and so lowers honest pass rates. Upstream's rounding choices were "picked" against "the places where [vLLM's] kernels for Nemotron store bf16" [up: `THIRD_PARTY.md:44`].
- **Memory.** vLLM and the prover share P1's cards and host by turns. Asleep, vLLM "keeps 2.5 to 4 GB of each card and pins 570 GB of the host, beside the prover's 790" on Maverick [up: `run/README.md:237`].
- **Liveness.** A silent writer halts the service after "30 minutes and the time of its longest reply", at 0.1 s per token [up: `run/README.md:74`].

NVIDIA's recipe for Ultra uses vLLM 0.22.0 with `--trust-remote-code`, expert parallelism, `--max-num-seqs 16`, prefix caching, stochastic Mamba rounding, the FlashInfer Mamba backend and MTP with 5 speculative tokens [hf: `README.md:303-326`]. Most of those choices conflict with upstream's writer. This RFC decides each one.

## Goals / Non-goals

**Goals**
1. Serve Ultra BF16 on P1 (8×H200) under the upstream writer at the pinned vLLM, with a memory plan that leaves the prover its share (RFC 0009).
2. Decide each serving knob that can move bf16 rounding, and justify it.
3. Integrate with `run/setup.py`, `run/service.py` and `run/door.py` without forking their logic.
4. Define acceptance tests that show the writer's outputs score as an honest server's.

**Non-goals**
- Peak serving throughput. The prover sets the pace; the writer is ≈ 10–20% of a turn (§Resource impact).
- Serving dishonest variants. Those are RFC 0013's adversaries, built from the same writer with documented changes.
- Upgrading vLLM. A new vLLM needs a new rounding audit; see RFC 0002's sync policy.

## Design

### 1. Version pins and the config path

| Component | Pin | Source |
|---|---|---|
| vLLM | 0.32.0 | [up: `run/writer.txt:192`] |
| torch | 2.13.0 | [up: `run/writer.txt:177`] |
| flashinfer-python | 0.7.0.post1 | [up: `run/writer.txt:43`] |
| transformers (writer venv only) | 5.19.0 | [up: `run/writer.txt:183`] |
| transformers (all other steps) | 4.57 | [up: `run/README.md:35`] |

`run/write.py lay` installs the writer venv with uv; `run/setup.py` calls it as `run/write.py lay CHECKPOINT private/writer` [up: `run/write.py:5-8`, `run/setup.py:394`]. The two transformers versions never share a venv.

**Config path.** Super's config names remote code (`auto_map`) and a `hybrid_override_pattern` string. Ultra's config has **no** `auto_map` and gives its 108 blocks as a `layers_block_type` list [hf: `config.json`].
- Upstream sets `trust_remote_code=False` [up: `run/write.py:231`], so Ultra loads only if transformers 5.19 and vLLM 0.32 read NemotronH natively in the list form.
- NVIDIA's recipe passes `--trust-remote-code` on vLLM 0.22 [hf: `README.md:308`].
- **Verification V1** (M1, CPU only): in the writer venv, `AutoConfig.from_pretrained(<Ultra>)` and vLLM's `ModelConfig` must both resolve 48 Mamba, 48 MoE and 12 attention blocks in the right order.
- If V1 fails, we add a `hf_overrides` entry that writes the pattern string. We do **not** enable remote code, because that would run checkpoint-supplied Python in the account that holds the PRF keys [up: `run/README.md:238`].

### 2. Settings

The writer's settings come from `settings()` [up: `run/write.py:187-237`]. For Ultra:

| Setting | Upstream value for Nemotron | Ultra | Why |
|---|---|---|---|
| `tensor_parallel_size` | 8, halved while heads, KV heads or intermediate are indivisible [up: `run/write.py:190-192`] | 8 (64 heads, 2 KV heads, 5120 are all fine) [hf: `config.json`] | — |
| `quantization` | `"online"`, `{"moe": "fp8_per_channel"}` unless the checkpoint is quantized [up: `run/write.py:196-201`] | same | Upstream calibrated Nemotron pass rates with FP8 experts [up: `guide/scores.md:54`, `run/README.md:78`]; BF16 experts do not fit (below) |
| `mamba_ssm_cache_dtype` | `"float16"` [up: `run/write.py:196`] | same | Same store point as Super; NVIDIA uses the same [hf: `README.md:321`] |
| `gpu_memory_utilization` | 0.85 | 0.85 | Leaves room for the prover's arena on wake |
| `kv_cache_memory_bytes` | unset for Nemotron | **8 GiB per card** (new) | Bounds the sleeping pin (§4) |
| `max_num_seqs` | 64 (`--seats` overrides) [up: `run/write.py:196,217`] | `--seats 128` at 1K; `--seats 64` for 8K keys | One wave per 1K batch of 120 (RFC 0010) |
| `moe_backend` | `"triton"` [up: `run/write.py:226`] | same | Store points fitted against it |
| `enable_prefix_caching` | False [up: `run/write.py:227`] | same | Cached prefixes change the shapes that kernels see |
| `head_dtype` | float32 [up: `run/write.py:189`] | same | — |
| `logits_processors` | `run.noise:Noise` [up: `run/write.py:233`] | same | The proof's noise |
| speculative decoding | unset | unset (MTP off, §5) | — |
| `skip_tokenizer_init`, `generation_config="vllm"`, `max_logprobs=0` | as upstream [up: `run/write.py:228-230`] | same | — |

The environment stays upstream's [up: `run/write.py:62-110`]:
- loopback NCCL (`NCCL_SOCKET_IFNAME=lo`), `HF_HUB_OFFLINE=1`;
- `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_USE_FLASHINFER_SAMPLER=0`;
- small NCCL buffers, because "They leave the prover more memory".

**Tile sizes.** `run/write.py` copies one tuned Triton MoE tile file, for `E=128, N=1024` [up: `run/write.py:42-47,240-253`]. Ultra's experts (E = 512, latent 2048, hidden 5120) match no shipped file, so vLLM falls back to its default tiles. That affects speed only, unless a tile change alters the fp32 accumulation order. We keep the defaults at M3. A tuned file is an RFC 0015 backlog item, gated on RFC 0013 showing unchanged honest scores.

### 3. HBM arithmetic on 8×H200 [est]

The counts come from `tools/nemotron_params.py` on the pinned config [ours]: backbone 549.31B, of which routed experts 515.4B (48 MoE blocks × 512 experts × 2 × 2048 × 5120).

| Item | Total | Per card (TP 8) |
|---|---|---|
| Routed experts, FP8 per-channel (1 B/param, scales < 1 GB) | ≈ 515 GB | ≈ 64.4 GB |
| All else in BF16 (33.9B × 2 B) | ≈ 67.8 GB | ≈ 8.5 GB |
| **Weights** | **≈ 583 GB** | **≈ 72.9 GB** |
| Budget at 0.85 × 141 GB | | ≈ 119.9 GB |
| Activations, CUDA graphs, NCCL, workspace (allowance) | | ≈ 6–10 GB |
| `kv_cache_memory_bytes` (proposed) | 64 GiB | 8 GiB |
| Free under the budget | | ≈ 28–32 GB |

On H100 80 GB the weights alone (72.9 GB per card) exceed 0.85 × 80 = 68 GB. That matches the model card's "16x H100, 8x H200" minimum [hf: `README.md:73`]. BF16 experts (≈ 1.10 TB, 137 GB per card) do not fit on 8×H200 either.

The MTP head (11.2B) is outside these sums. We expect vLLM to skip its weights when no speculative config is set; V2 checks the loaded parameter count.

**Per-sequence state** (Ultra: 48 Mamba blocks, 256 heads × 64, state 128, conv 4, d_inner 16384, 8 groups; 12 attention blocks, 2 KV heads × 128 [hf: `config.json`]):

| State | Formula | Total | Per card |
|---|---|---|---|
| SSM state, fp16 | 48 × 256 × 64 × 128 × 2 B | 201 MB | 25.2 MB |
| Conv state, bf16 | 48 × (16384 + 2·8·128) × 3 × 2 B | 5.3 MB | 0.7 MB |
| KV, bf16 per token | 12 × 2 × 2 × 128 × 2 B | 12,288 B | 6,144 B (one KV head per card, replicated) |
| One 1K sequence | | ≈ 219 MB | ≈ 32 MB |
| One 8K sequence | | ≈ 307 MB | ≈ 76 MB |

Under the writer's `float16` cache the SSM state of one sequence is ≈ 201 MB (≈ 206 MB with conv), the figure `docs/SPEC.md` §6.7 uses; an fp32 cache would double it.

With 8 GiB per card, the cache holds ≈ 260 sequences at 1K or ≈ 110 at 8K [est]. vLLM's hybrid allocator pads Mamba pages to the attention page size, so we take half of that as safe. That still covers 128 seats at 1K and 64 at 8K. **Memory does not bind `max_num_seqs` on H200**; the prover's batch shape does, and so does latency. V3 measures the allocator's real use with `vllm` startup logs.

### 4. Sleeping vLLM and host RAM

With `--sleeps` (set when `PROVE_BESIDE` is in the environment [up: `run/service.py:96`]), "weights and replies under way wait in host memory" [up: `run/write.py:13`].

**Calibration on Maverick.** The writer caps KV at `CACHE_BYTES` = 18,265,276,416 B (17 GiB) per card [up: `run/write.py:42-47`]. Int8 experts (≈ 400 GB) plus 8 × 17 GiB ≈ 546 GB is close to the 570 GB upstream reports pinned [up: `run/README.md:237`] [est]. So the pin is weights plus KV cache.

**Ultra.**
- Without a cap, vLLM gives the whole free budget (≈ 40 GB per card) to cache. The pin would be ≈ 583 + 320 ≈ 0.9 TB [est].
- With 8 GiB per card it is ≈ 583 + 69 ≈ **0.65 TB** [est]. That is `docs/SPEC.md` §6.6's ~0.65 TB row. This is why the cap is the one new setting.
- On HBM, sleeping vLLM keeps 2.5–4 GB per card [up: `run/README.md:237`]. RFC 0009 subtracts that from the prover's room.
- "A PK without room for it restarts vLLM in each turn" [up: `run/README.md:237`]. That is the degraded mode of `docs/SPEC.md` §6.6. A restart reloads ≈ 1.1 TB of BF16 from page cache and re-quantizes online, ≈ 4–8 min per turn by upstream's start time [up: `guide/performance.md:40`].

### 5. MTP off, and other recipe flags we decline

| NVIDIA flag [hf: `README.md:303-326`] | Decision | Reason |
|---|---|---|
| `--speculative-config nemotron_h_mtp, 5` | **off** | (a) Verifying 5 drafts in one forward pass changes the shapes, and so the kernels, tiles and bf16 store order, against token-by-token decoding, so honest gaps move by an unmeasured amount. (b) The noise processor `run.noise:Noise` [up: `run/write.py:233`] is upstream's only tested sampling path, and the writer sets no speculative config. (c) The MTP head (11.2B) is excluded from the proof, so a draft-only error shows only as a score. We revisit after RFC 0013 measures MTP-on as a separate condition |
| `--enable-mamba-cache-stochastic-rounding`, `--mamba-cache-philox-rounds 5` | off | Random rounding of the state store cannot match the proof's deterministic rounding; it adds honest gap |
| `--mamba-backend flashinfer` | off (vLLM default) | Upstream's store points were picked against vLLM's default kernels [up: `THIRD_PARTY.md:44`] |
| `--enable-expert-parallel` | off | Upstream's writer runs TP alone; it sets no expert parallelism [up: `run/write.py:221-237`]; EP changes the all-to-all order of expert sums |
| `--enable-prefix-caching` | off | Upstream sets False [up: `run/write.py:227`] |
| `--trust-remote-code` | off | §1 |
| `--reasoning-parser nemotron_v3`, `--tool-call-parser` | not used | The writer skips the tokenizer and returns token ids [up: `run/write.py:9-10,228`]; thinking is off in the template |
| `--kv-cache-dtype fp8` | off | An FP8 cache is an RFC 0013 adversary; upstream saw it pass 20–98% in other languages and 0 in thin ones [up: `guide/scores.md:55`] |

### 6. Rounding store points

`THIRD_PARTY.md:44` [up] ties three things to vLLM's Nemotron kernels:
- the roundings of `lean/KL/Mix*` and `EvalBf16Mixed*`;
- `readable/Protocol/Mixed` and `Mixed/`;
- `functions/hybrid`.

Ultra runs the same vLLM code path (`NemotronHForCausalLM`, Mamba-2 mixer, latent MoE, Triton fused MoE) at larger widths. Store points are fixed by the code, not the width, except where a kernel is chosen by shape. We check four such places, as the question of `docs/SPEC.md` §11 (Q4):

1. The router's top-k at k = 22 of 512. Does vLLM dispatch another top-k kernel than at Super's k?
2. Triton fused-MoE tiles at E = 512 (§2), and whether `K = 2048` splits the reduction.
3. The Mamba chunked scan at 256 heads and 8 groups (32 heads per group against Super's 16). Is the state still stored once per chunk in fp16?
4. All-reduce of the shared expert at width 10240 across TP 8.

**Method (V4).** On P1, with tracing hooks on the writer's workers (the `run.beside.Beside` extension [up: `run/write.py:234`]), dump the bf16 hidden states at each block boundary for 64 prompts. Compare them with `./fp eval` of the same tokens (RFC 0008's float reference). Report, per block kind, the share of elements where writer and proof round differently. Acceptance: the per-token honest gap on English greedy replies is at most 1.5× Super's on the same prompts, measured as RFC 0013 defines. A larger gap opens an RFC 0008 calibration item. It is never a reason to change the bars.

### 7. Chat template and reasoning

- Ultra's reasoning mode is "Configurable on/off via chat template (`enable_thinking=True/False`)" [hf: `README.md:76`].
- Upstream renders every template with `enable_thinking=False`, `tools=None` and `documents=None` [up: `third_party/transformers/template.py:46-50`], through `run/text.py`'s `template()` [up: `run/text.py:190-215`].
- `run/text.py` refuses templates that write dates or change earlier turns, and replaces a dated or long default system text with one short line. The question has 23 tokens of room outside hidden [up: `run/README.md:36`].
- RFC 0004 owns the template check. This RFC's acceptance runs `run/ask.py HOME --remake CHECKPOINT` and requires the TEXT digest to match setup's [up: `run/README.md:98`].
- Thinking off means Ultra answers without a reasoning trace. Our pass rates describe that mode only. Thinking-on serving is future work: its replies run long, past the 1,001-token single-key bound [up: `run/README.md:18`].

### 8. Service integration

No change to `run/service.py` or `run/door.py`:
- The service already passes `--seats`, `--most`, `--sleeps` and `--drops` to the writer [up: `run/service.py:94-97`].
- We start it as `python3 run/service.py SITE SPOOL --pace SECONDS --seats 128` [up: `run/README.md:5-14`, `run/service.py:5`] with `PROVE_BESIDE=1` in full mode, and without it in degraded mode.
- A turn is: the prover proves, sleeps, vLLM writes [up: `run/README.md:66`].
- vLLM's workers listen on loopback without a secret [up: `run/README.md:238`], so P1 runs no other tenant's account.

Writing a 1K batch of 120 replies: memory-bound decode streams ≈ 72.9 GB per card per step at H200's 4.8 TB/s, so ≈ 15–20 ms per step. Up to ≈ 1,000 tokens of reply per seat at 128 seats takes ≈ 15–20 s per wave [est]. The 30-minute silence threshold is never near.

## Soundness, hiding and trust impact

- **Soundness.** None. The writer is outside the proof. "The writer's weights aren't compared with the checkpoint, and other weights show by the score alone" [up: `run/README.md:78`].
- **Hiding.** The writer runs under the account that holds the PRF keys, shut out of `SITE/private` where Landlock is available [up: `run/README.md:238`]. Declining `--trust-remote-code` keeps checkpoint code out of that account.
- **Trust.** Clients learn nothing about the writer's settings. A provider could serve FP8 KV or NVFP4 and still pass at some rate, which is exactly what RFC 0013 measures.

## Resource impact

[est] unless marked:
- HBM: ≈ 81 GB per card awake (72.9 weights + 8 KV + allowance) at a budget of 120; 2.5–4 GB asleep [up: `run/README.md:237`].
- Host: ≈ 0.65 TB pinned asleep.
- Disk: the writer venv ≈ 8 GB [up: `run/README.md:78`], plus `lay`'s folder of weights as vLLM reads them (links to the BF16 checkpoint where `lay` allows, else ≤ 1.1 TB).
- Time: a cold start with online quantization ≈ 4–8 min [up: `guide/performance.md:40`]; writing ≈ 10–20% of a 1K turn.

## Test and acceptance plan

| ID | When | Test | Pass |
|---|---|---|---|
| V1 | M1, CPU | Config resolves natively in the writer venv | 108 blocks, kinds in order, no remote code |
| V2 | M3, P1 | `write.py serve` starts; startup log | Parameter count excludes MTP; per-card weight bytes within 5% of §3 |
| V3 | M3, P1 | 128 seats × 1K, then 64 seats × 8K, both awake; then sleep and wake | No OOM; host pin ≤ 0.75 TB; HBM asleep ≤ 4 GB per card |
| V4 | M3, P1 | Store-point comparison (§6) | Gap ratio to Super ≤ 1.5 on English greedy |
| V5 | M3, P1 | `run/ask.py --remake` | TEXT digest equals setup's |
| V6 | M3, P1 | Full turn under `service.py`: 30 greedy English replies proved, `check.py` | `PASSED`, last line quoted in full |
| V7 | M4 | Degraded mode (no `--sleeps`) on one turn | Completes; turn time recorded for RFC 0015 |

## Alternatives considered

- **BF16 experts.** They do not fit (§3).
- **Upstream's int8 experts, as on Maverick.** Untested on Nemotron's latent MoE, and Nemotron's honest calibration used FP8 [up: `guide/scores.md:54`].
- **NVIDIA's vLLM 0.22 recipe as is.** It conflicts with the pinned plug-ins (`run/noise.py` and `beside.py` are written for 0.32.0 [up: `THIRD_PARTY.md:44`]), and with the knobs in §5.
- **SGLang or TensorRT-LLM.** No upstream noise plug-in exists for them, and no store-point audit.

## Risks and open questions

- **Q1** (`docs/SPEC.md` §11 Q4). Store points differ at Ultra's widths. Mitigated by V4 and RFC 0008.
- **Q2.** Does vLLM 0.32 load Ultra's MTP weights without a speculative config? V2 answers it; if it does, +2.8 GB per card.
- **Q3.** Does the hybrid allocator honour `kv_cache_memory_bytes` with Mamba layers as with attention alone? V3 answers it.
- **Q4.** `docs/SPEC.md` §11 Q6, sleep against reload. Settled by V3 and V7 together with RFC 0009.
- **R1.** NVIDIA's model card targets vLLM 0.22 [hf: `README.md:280`]; regressions in 0.32's NemotronH path would be upstream vLLM bugs we cannot patch without leaving "stock vLLM".

## Implementation status

Written; V1 run, the rest not run.
- Series 8, `[rfc0012 1/1]` in `fork/patches/`: `run/write.py` bounds the KV cache to 8 GiB a card for NemotronH configs 8192 wide or more, and leaves Super's and Nano's settings unchanged [ours: `tests/ultra_writer.py` in isolation], and on 2026-12-20 it ended ok on the whole queue, on CPU as an unprivileged account [ours: the queue's `NEMOFLASH.md`, open items; no RFC 0016 manifest]. V1 passes (below), so no `hf_overrides` fallback is needed or written.
- `tools/writer_v1.py` runs V1 offline with `trust_remote_code=False` and compares the block kinds that transformers and vLLM resolve with the pinned 108-block pattern. Its plumbing is tested against fake libraries [ours: `tests/test_writer_v1.py`].
- **V1 passes** [ours, 2026-12-21; a 4-core CPU container, not P1; no RFC 0016 manifest]. The writer venv was made the way `run/write.py lay` makes it: `uv pip install --no-deps --require-hashes --only-binary :all: -r run/writer.txt` from the pin's file, which the queue does not change, into a uv venv on the system's Python 3.12 rather than uv's managed one. Inside it, `python tools/writer_v1.py configs/nemotron-3-ultra.json` ends `V1: PASSED`, exit code 0:
  - transformers 5.19.0 and vLLM 0.32.0, both at the writer pins, resolve `NemotronHConfig` natively, and vLLM names `NemotronHForCausalLM`;
  - `layers_block_type`, `hybrid_override_pattern` and `layer_types` each give 108 blocks (48 Mamba, 48 MoE, 12 attention) in the pinned order, in both libraries.
  - vLLM also printed `Failed to import from vllm._C: ModuleNotFoundError("No module named 'vllm._C'")` and that FlashInfer kernels are disabled. Both come from the machine having no CUDA toolkit or GPU, and resolving a config uses neither. Serving has not run.
  - Controls: Super's config against its own pattern passes the same way (88 blocks, 40/40/8). Ultra's config against Super's pattern fails every check, exit code 1 [ours, same run].

## References

- [docs/SPEC.md](../docs/SPEC.md) §6.6, §6.7, §11
- [RFC 0003](0003-hardware-platform.md), [RFC 0008](0008-numerics-calibration.md), [RFC 0009](0009-prover-memory-plan.md), [RFC 0013](0013-score-calibration-and-adversarial-evaluation.md)
- upstream: `run/write.py`, `run/writer.txt`, `run/README.md` (The writer, Faults, Limits), `THIRD_PARTY.md:44`, `third_party/transformers/template.py`
- Hugging Face: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` at `77df655d5e9f8362164ed14dd8b48f8bce657498`, `README.md` and `config.json`
