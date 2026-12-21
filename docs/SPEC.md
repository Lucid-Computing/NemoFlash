# NemoFlash: Technical Specification

| | |
|---|---|
| Version | 0.1 (draft for review) |
| Date | 2026-12-20 |
| Upstream | `anthropics/FlashProve` v0.20.0 at `c0b901329435f3060a9b98720529ef1d5575ae69` (2026-12-18) |
| Target model | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` at `77df655d5e9f8362164ed14dd8b48f8bce657498` |
| Status | Draft. Every design decision here is elaborated, and may be overturned, in an RFC ([index](../rfcs/README.md)) |

This document is the single source of truth for **what** NemoFlash builds and **why**.
The RFCs say **how**. Research notes in [docs/research/](research/) hold the evidence.

Every claim is tagged by its source:
- **[up]** documented upstream, cited as `upstream:path:line` at the pinned commit;
- **[hf]** read from Hugging Face files of the pinned revision;
- **[ours]** computed by a tool in this repository (reproducible, tested);
- **[est]** our extrapolation, with its assumptions stated.
- **[web]** a secondary public source (press, blog), used only where no primary source exists.

Nothing here is measured on Ultra yet.

---

## 1. Summary

FlashProve proves, for each reply that a provider serves, a **score**: how far the reply's tokens lie from the choices of a model whose weights were committed ahead of time. The proof hides the weights. Today it runs end to end on Llama 4 Maverick (400B MoE) and, in two of its specs, on Nemotron 3 Super (120B hybrid). It runs on one node of eight H100s with 2 TB of host RAM [up: `upstream:README.md`].

**NemoFlash** makes FlashProve prove **Nemotron 3 Ultra 550B-A55B**. That is the largest open-weight model whose every block kind FlashProve already proves:
- Mamba-2;
- attention without RoPE;
- latent MoE with squared-ReLU experts, a shared expert, and a sigmoid router with selection bias.

Compared with Maverick, Ultra is **1.37×** in total parameters and **3.2×** in active parameters. Compared with Super it is **4.5×** in both [ours: `tools/nemotron_params.py`].

The gap is size, not kind. Ultra exceeds **five bounds** of FlashProve's bf16 hybrid shape (§5.2) [ours: `tools/nemotron_params.py` against `configs/flashprove-limits.json`]:
- depth, 60 layers against 48, checked in Python only;
- Mamba width: d_inner is exactly 2^14, and the bound is strict. **Lean re-proof**;
- Mamba heads a group, 32 against 16: a GPU kernel's tiling;
- shared expert, 10240 against 2^13. **Lean re-proof**;
- the expert table, a planner and kernel capacity.

Reading the proofs suggests both re-proofs are light.

It also exceeds the **memory envelope** of the reference machine: no 8K slot fits on an 80 GB H100, and host RAM runs near 2 TB [est: `tools/hbm_estimate.py`; host RAM ≈ 2.2 TB serving and proving, [research/04](research/04-resource-model.md)].

We therefore build on **8×H200 (141 GB, sm_90)**, the same instruction set as the H100, with **4 TB** of host RAM. We take the **bf16 hybrid route**, with a public-architecture spec, `ultra-bf16`, that hides the weights but not which model it is. First at 1K tokens, then at 8K.

---

## 2. Background: FlashProve in one page

What follows is a condensed map. [research/02-flashprove-system-map.md](research/02-flashprove-system-map.md) has the full picture with citations.

- **Texts.** Three public texts define what is proved: a **model** text (in one of four *numerics*: `int_transformer`, `int_hybrid`, `int_general`, `bf16`), **constraints** (scores, safeguards) and **protocol parameters** [up: `spec/LANGUAGES.md`, `spec/MODELS.md`]. A *source* text in `numerics = real` describes a network loosely. `./fp lower` turns it into a spec.
- **Functions.** Each model family's arithmetic is a hand-written *function* in `functions/NAME/`. It has tables and constraints in `rules.py`, GPU kernels in `*.cu`, and a CPU model in `model.py`. bf16 models with Mamba-2 or latent experts derive from the **bounded shape** of `functions/hybrid`. Its public numbers are only size bounds, and smaller members are zero-padded [up: `spec/COMPILER.md:5-13`, `spec/MIXED.md`].
- **Pipeline.** inputs → derive (Python planner) → index (circuits, verifier programs, Lean `keep`) → commit (convert weights, commit proofs) → prove (vLLM writes replies; the GPU prover proves batches) → verify (Rust verifier proven equivalent to Lean's) [up: `ARCHITECTURE.md:6-15`].
- **Proof system.**
  - A public-coin, zero-knowledge IOP, made non-interactive with BCS-style Fiat–Shamir and proof-of-work.
  - Field p = 2^128 − 9·2^32 + 1, hash BLAKE2b.
  - Masked sum-checks carry a running claim from outputs back to inputs.
  - Reed–Solomon codes under Merkle roots (Johnson-regime list decoding).
  - A late 126-bit prime checks dyadic-exact constraints, which is how bf16 arithmetic is *exact* [up: `spec/PROTOCOL.md:93`].
  - The verifier's own arithmetic is delegated to a committed circuit (Spark/Spartan-style holography) [up: `spec/PROTOCOL.md`].
- **What is proved.**
  - The Lean 4 verifier is sound in the random-oracle model (error ≈ q/2^128 + 2^-119 per request) under keys that Lean has *kept*.
  - The Rust client verifier is proved to accept only what Lean's accepts.
  - The GPU prover, the planner and the converters are **only tested** [up: `README.md` "What is proved"; `ARCHITECTURE.md:18-28`].
- **Machine.** Exactly 8 cards (`MAX_CARDS = 8`), one host, peer access between GPUs, no NCCL in the prover. sm_90a only. Weights stream from the OS page cache to the GPUs every batch [up: `prover/machine.h:30`, `prover/fetch.cu:3-7`, `Makefile:38`].
- **Governance.** Upstream is a research release: "it isn't maintained, and takes no contributions" [up: `README.md:3`]. Keys we make are **unlisted**, so a client must keep them with Lean or trust a list we publish (§6.8).

---

## 3. Goals, non-goals, success criteria

### 3.1 Goals
1. **G1 — Prove Ultra.** Serve and prove replies of Nemotron 3 Ultra 550B-A55B (BF16 master weights), with clients verifying them on a CPU, under FlashProve's protocol and soundness argument, unchanged except where an RFC says otherwise.
2. **G2 — Keep the guarantees.** The verifier stays proved sound in Lean for our keys. Any Lean predicate we widen is re-proved, not assumed.
3. **G3 — Measure what a score means on Ultra.** Measure honest pass rates and adversarial detection rates, as upstream did for Maverick and Super.
4. **G4 — Reproducible.** Pinned upstream, pinned checkpoint, byte-reproducible client builds, and every number in our docs traceable to a run, a file or a tool.
5. **G5 — Leave a path.** Document what the next model up (≥1T, Kimi K3-class) would take. Do not build it.

### 3.2 Non-goals (phase 1)
- The integer routes (`fastest`, `hidden` 10/12-bit). Their Nemotron support is Super-specific through and through: latent fixed at 1024, d_model ≤ 5,120, `lean/KL/NemBase.lean` hard-coded to Super's sizes [up: `spec/TAKEN.md:17,30-31,58`]. See RFC 0017.
- Hiding *which* model it is (a class shared with Super or Maverick). Phase 1 hides the weights only. See RFC 0017.
- Proving NVFP4 or FP8 arithmetic. We prove the BF16 master weights. Quantized *servers* are an adversary we measure (RFC 0013), not a format we prove.
- Contexts above 8K. The bf16 hybrid shape has no long form beside Mamba-2 or latent experts [up: `lean/KL/DslWalkFloats.lean` "no chunks beside Mamba2 or latent"].
- More than 8 GPUs, multi-node, or Blackwell (RFC 0017).
- The MTP head. It only drafts tokens; we commit and prove the backbone alone (RFC 0004).

### 3.3 Success criteria (definition of done for phase 1)

| ID | Criterion | Measured by |
|---|---|---|
| S1 | A batch of ≥ 30 Ultra replies at 1K is proved under our `ultra-bf16` key on 8×H200 and verified by `./fp verify` → `PASSED`; the same proof with one byte flipped → `NO` | RFC 0014 full-size runbook; logs archived |
| S2 | The verifier key is kept by Lean (`klv keep` and seals pass), and every widened Lean predicate is re-proved: `lean/tools/check.sh` passes | RFC 0011 |
| S3 | Prover throughput ≥ 80 tokens/s per GPU at 1K (floor); goal 150 | RFC 0015 protocol |
| S4 | Batch proofs ≤ 64 MiB (expected 25–35 MB); client verification ≤ 10 s on one core without Lean | RFC 0015 |
| S5 | Honest pass rates measured on ≥ 5 languages at the two temperatures upstream judges (0 and 1), plus group pass rates at 0.6; detection measured against ≥ 4 dishonest servers (NVFP4, FP8, Super-as-Ultra, a light fine-tune) | RFC 0013 |
| S6 | An 8K key (`ultra-bf16-8K`) passes S1 and S2 | RFC 0010 |
| S7 | Every number in docs/ cites a run, a file or a tool; CI is green | `tools/check_docs.py`, tests |

---

## 4. Target model

### 4.1 Selection

[research/01-model-selection.md](research/01-model-selection.md) has the full survey of the Nemotron 3 / 3.5 family and 16 other large open MoE models as of December 2026. The decision:

| Candidate | Total / active | New block kinds FlashProve lacks | Verdict |
|---|---|---|---|
| **Nemotron 3 Ultra 550B-A55B** | 549.3B backbone (560.5B stored) / 55.0B | **none** | **Target** |
| Nemotron 3 Super 120B-A12B | 120.7B / 12.2B | none | Already supported upstream |
| Nemotron 4 Ultra | announced 2026-12-01, no weights | unknown | Not available |
| Kimi K3 (2.8T / 104B) | ~5.6 TB in bf16 | KDA linear attention, gated MLA, AttnRes, SiTU-GLU, MXFP4 native | Separate project (RFC 0017) |
| DeepSeek V4-Pro (1.6T / 49B) | | CSA/HCA sparse attention, MQA-512, mHC, softplus router | Separate project |
| Qwen3.8-2.4T-A95B / Qwen3.5-397B | | Gated DeltaNet | Separate project |
| GLM-5.x (~744B) / Mistral Large 3–4 | | MLA, DSA indexer | Separate project |

Ultra is the only open model above 400B whose every block kind FlashProve already proves. The user's premise that Ultra is ~550B and in Super's family is **confirmed** [hf]: both use `NemotronHForCausalLM`, `model_type: nemotron_h`, the same four block kinds, the same router, and the byte-identical tokenizer. Note that the repository id is **A55B**; `A50B` does not exist.

Upstream already anticipates Ultra. It credits "Nemotron 3 Ultra (NVIDIA; OpenMDW-1.1)" as a possible source of "17 constants of functions/super/format.h … and the bucket of 8 octaves in lean/KL, readable/Protocol, functions/hybrid …" [up: `THIRD_PARTY.md:18`].

### 4.2 Ultra against Super [hf, ours]

| Field | Super 120B-A12B | **Ultra 550B-A55B** | Ratio |
|---|---|---|---|
| Blocks (Mamba / MoE / attention) | 88 (40/40/8) | **108 (48/48/12)** | 1.23 |
| FlashProve layers (mixer + optional half) | 48 | **60** | 1.25 |
| d_model | 4096 | **8192** | 2 |
| Attention heads / KV heads / head_dim | 32 / 2 / 128 | **64** / 2 / 128 | 2 |
| Mamba heads × head_dim (d_inner) | 128 × 64 (8192) | **256 × 64 (16384)** | 2 |
| Mamba groups / heads per group / state / conv | 8 / 16 / 128 / 4 | 8 / **32** / 128 / 4 | |
| Routed experts / top-k | 512 / 22 | 512 / 22 | 1 |
| Latent / expert hidden / shared hidden | 1024 / 2688 / 5376 | **2048 / 5120 / 10240** | ~2 |
| Router | sigmoid + FP32 correction bias, renormalised, ×5.0 | same | |
| Vocab / tied | 131072 / no | 131072 / no | |
| Config form | `hybrid_override_pattern` | **`layers_block_type` list** (no `num_hidden_layers`) | |
| MTP head | `*E`, 2.94B | `*E`, 11.2B | |
| Backbone params | 120.67B | **549.31B** | 4.55 |
| Active params / token | 12.23B | **54.99B** | 4.50 |
| BF16 backbone | 0.241 TB | **1.099 TB** | |
| Official checkpoints | BF16, FP8, NVFP4 | **BF16, NVFP4 (no FP8)** | |
| License | NVIDIA Nemotron Open Model License | **OpenMDW-1.1** | |

Ultra's block pattern, in FlashProve's source syntax (A = `MEMEMEM*E`, B = `MEMEM*E`; checked by `tools/nemotron_params.py`):

```
layers = 4 * [3 * [m, e], m, a, e, 2 * [m, e], m, a, e, 3 * [m, e], m, a, e] + 4 * [m, e]
```

### 4.3 Semantics that matter [hf: `modeling_nemotron_h.py`]

- **Attention.** NoPE: no rotary embedding is applied in the forward pass, although `rope_theta` appears in the config. GQA with groups of 32, softmax scale `head_dim^-0.5`.
- **Mamba-2.**
  - `in_proj` splits into [z, xBC, dt]: 35,072 rows.
  - Depthwise causal conv (k = 4, with bias), then SSD scan with D skip.
  - **Gated group-RMSNorm** over d_inner / n_groups = **2048** channels, then `out_proj`, with K = **16384**, the longest inner product in the model.
- **LatentMoE.**
  - `y = fc2_latent(Σ_k w_k · down_k(relu²(up_k(fc1_latent(x))))) + shared(x)`. Experts are non-gated and act in the 2048-wide latent space. The shared expert is non-gated, at full width, with K = 10240 on its down projection.
  - Router: `sigmoid(logits)`, selection by `scores + e_score_correction_bias` (FP32), top-22 of 512. The unbiased gathered scores are renormalised (plus 1e-20) and scaled by 5.0.
- **Left out of the proof, as upstream does for Super** [up: `examples/nemotron.model:3`]:
  - the Mamba `time_step_min` floor of 0.001;
  - the MTP layers;
  - the router's 1e-20.

---

## 5. The gap: Ultra against FlashProve

### 5.1 Two routes, one choice

| | bf16 hybrid (`functions/hybrid`) | int_hybrid (`functions/super` in `menu`) |
|---|---|---|
| What it proves [up: `README.md:30,33`] | bf16 arithmetic, exact sums | 12-bit integer forms fitted by converters |
| Bounds Ultra meets | d_model, attention, experts, top-k, latent, expert hidden | almost none: d_model ≤ 5,120; latent ≡ 1024; experts ≤ 512; top-k ≤ 24; groups ≤ 8; Lean `NemBase` fixed at d = 4096 [up: `spec/TAKEN.md:17,30-31`, `lean/KL/NemBase.lean:15`] |
| Bounds Ultra breaks | 5 (§5.2): two need Lean re-proofs | ≥ 9, most at protocol level |
| Speed on Super [up: `guide/performance.md:11,14`, eight H100s of 80 GB, the prover alone] | 627 tok/s/H100 (hidden-bf16) | 2,260 tok/s/H100 (hidden) |
| Context | ≤ 8K | to 128K (class far) |
| **Decision** | **Phase 1** | Phase 2+ (RFC 0017) |

The bf16 route is chosen: it is the one where Ultra's distance from what has already run is *sizes*, not *formats*. It costs about 3.6× in speed against the integer route (measured on Super: 2,260 against 627 tok/s per H100 [up: `guide/performance.md:11,14`; ours, arithmetic]) and limits context to 8K [up: `spec/TAKEN.md:37,42`: context to 8,192, and no chunked beside Mamba2 or latent]. Both are acceptable for phase 1.

### 5.2 Bounds Ultra exceeds on the bf16 hybrid route [up, ours]

These come from `python3 tools/nemotron_params.py configs/nemotron-3-ultra.json`, using the table `configs/flashprove-limits.json`. Super passes every bound in that table, which is the table's own check.

Each bound has a **level**, defined in `configs/flashprove-limits.json`:
- `python` — a refusal in Python;
- `lean` — a predicate that Lean's theorems use, which must be re-proved;
- `lean-check` — a check in Lean's text walk that, by upstream's own comment, "no theorem reads" [up: `lean/KL/Walk.lean:34`]. It records a planner or kernel capacity;
- `kernel` — a GPU kernel's layout.

| # | Size | Ultra [ours] | Bound [up] | Levels | Where | RFC |
|---|---|---|---|---|---|---|
| B1 | FlashProve layers | 60 | ≤ 48 (Lean allows 96) | python | `functions/hybrid/takes.py:33`; `spec/TAKEN.md:42` | 0007 |
| B2 | Mamba heads, i.e. d_inner = 64 · heads | 256, d_inner = 2^14 exactly | heads ≤ 248 (python) and < 256 (Lean); 64 · heads < 2^14 (both) | python, **lean** | `functions/hybrid/takes.py:15`; `functions/hybrid/scan.py:43`; `lean/KL/MixScanRules.lean:22` (`Scan.ok`); `lean/KL/MixScanTop.lean:15` (`wide`) | 0005 |
| B3 | Mamba heads a group | 32 | ≤ 16 | python, lean-check, **kernel** | `functions/hybrid/takes.py:31`; `lean/KL/DslWalkFloats.lean:109`; `functions/hybrid/scan_folds.cu:12,56` (`addStates` tiling) | 0005 |
| B4 | Shared expert hidden | 10240 | ≤ 2^13 | python, **lean** | `functions/hybrid/takes.py:14`; `lean/KL/MixExperts.lean:14` (`Experts.ok`) | 0006 |
| B5 | Expert table: experts × max(hidden, latent), and experts / 8 × hidden | 2,621,440 and 327,680 | ≤ 2^21 and ≤ 2^18 | python, lean-check | `functions/hybrid/takes.py:32`; `lean/KL/DslWalkFloats.lean:110`; `spec/TAKEN.md:42` | 0006 |

What the research behind RFCs 0005 and 0006 found in upstream's Lean [research/03](research/03-limits-and-gaps.md):
- **B2 is strict and Ultra sits exactly on it.** It is one bound seen two ways: 64 · heads < 2^14 [up: `functions/hybrid/scan.py:43`, `lean/KL/MixScanRules.lean:22`]. The theorems need d_inner ≤ 2^14 and fewer than 256 heads a group [up: `lean/KL/MixScanTop.lean:15,89`]. Moving `Scan.ok` to `heads ≤ 256 ∧ members < 256` took ten proof edits, not the two lemmas first read, and the whole development builds with it [ours: `fork/patches/0009`; RFC 0005, Implementation status].
- **B3 is a kernel's tiling, not a proof limit.** The scan theorems allow up to 255 heads a group [up: `lean/KL/MixScanRules.lean:22`; the 16 is `functions/hybrid/scan.py:46`].
- **B4 is load-bearing in one size bound only** (`MixExpertsTotal`). It is a minor term there, about 2^227 against a dominant 2^267 under a 2^272 limit.
- **B5's purpose in the planner and prover is not yet traced.** RFC 0006 gives it a one-week spike.

So **two Lean re-proofs, both expected to be light (B2, B4), and two kernel/capacity items (B3, B5)**, beside the depth work of B1.

Bounds Ultra meets, some at the edge [ours: `tools/nemotron_params.py`]:
- latent 2048, exactly the Lean maximum 2^11;
- d_model 8192 (< 2^14);
- attention heads 64;
- top-k 22 ≤ 32 and experts 512 ≤ 1024;
- per-layer weights 11.36B ≤ 26.1B;
- total weights ≤ 51 × 26.1B;
- vocab 2^17.

Splitting tricks that would avoid B2 to B4 were considered and **rejected**; [research/03-limits-and-gaps.md](research/03-limits-and-gaps.md) gives the reasons.
- **16 groups of 16 heads instead of 8 groups of 32**, with B/C duplicated. It still has 256 heads, so it does not touch B2. It is exact for the scan but changes the gated group-RMSNorm, whose width is tied to the group, unless Lean's norm frame is reworked.
- **Splitting the shared expert in two.** The shape has a single squared shared slot.
- **Two Mamba blocks in one layer.** Mixers in a layer read the same input [up: `spec/MIXED.md:8`].

### 5.3 Envelope constraints Ultra exceeds [up, est]

| Constraint | Ultra | Where | RFC |
|---|---|---|---|
| Per-card HBM at 8K | needs ~119 GB at one slot per card; an H100's room is 88e9 | [est] `tools/hbm_estimate.py` (upstream formula, `spec/TAKEN.md:50`) | 0003, 0009 |
| Per-card key > 70e9 bytes | likely | "not run" in bf16 [up: `spec/TAKEN.md:46`] | 0009 |
| Host RAM | prover ≈ 1.1 TB weights + 0.25 TB; sleeping vLLM ≈ 0.65 TB with its KV cache capped; ≈ 2.2 TB total | [est] from [up: `run/ROOMS.md:72,160`, `run/README.md:237`] | 0003, 0009, 0012 |
| vLLM writer at FP8 on 8×H100 | ≈ 585 GB > 8 × 80 × 0.85 = 544 GB | [est] from `run/write.py` settings | 0012 |
| Disk | ≈ 4.5–5 TB at 1K keys, 6–7 TB with 8K and links | [est] from `run/setup.py:92-97` | 0009 |
| Converters and readers | Ultra's `layers_block_type` config form is unread; the own-model guide offers no "Mamba outside Super's type and sizes of heads" | `statement/source.py:85-106`; `guide/your-model.md:19` | 0004, 0005 |
| Numerics fitted on Super | relu² floor 2^-20 / clamp 2^15, gains, 8-octave bucket, dt clamp | [up: `spec/MIXED.md:52`, `THIRD_PARTY.md:18`] | 0008 |

---

## 6. Design

### 6.1 Repository and upstream (RFC 0002)

- **Two repositories.**
  - **This one (`NemoFlash`)** holds the spec, RFCs, research, tools, CI and agent context.
  - **A fork of FlashProve**, `flashprove-ultra`, holds the code changes. Its branches are named `ultra/<upstream-version>` and its history is a linear **patch queue** on top of the pinned upstream commit: one patch series per RFC.
- **Mounting.** The fork is mounted here as a git submodule at `third_party/flashprove`, pinned by commit. `upstream-pin` in every RFC's front matter names the upstream commit it was written against.
- **Rebases are deliberate.** A new upstream version gets a new `ultra/<version>` branch, a replayed patch queue, and a re-run of the test ladder (RFC 0014). Keys never carry across versions [up: `README.md` "FlashProve 0.16.0 … don't verify here"].
- **Licensing.** Our patches are Apache-2.0, in step with upstream's exceptions. Upstream's "Built with Llama" covers its Maverick materials, not ours. Ultra's weights are under OpenMDW-1.1, and our model texts carry that attribution.

### 6.2 Model and checkpoint ingestion (RFC 0004)

- **Pin.**
  - Checkpoint: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` at `77df655d…`; total size 1,121,049,257,984 bytes [hf].
  - Shards: the SHA-256 of every shard, from Hugging Face's per-file hashes, in `configs/ultra-checkpoint.sha256`, checked before conversion. Upstream's `run/convert.py` LISTED holds digests of *converted* files, which RFC 0004 adds after the first conversion.
- **Config reader.** `statement/source.py` and `functions/menu/look.py` must accept both NemotronH config forms (`hybrid_override_pattern` and `layers_block_type`). We also accept the in-memory renames `linear_attention`/`full_attention`. A unit test feeds both forms of Super's config and asserts identical results; `tests/test_tools.py` holds the same test for our own reader.
- **Fixed words.** Ultra's config matches every word that `statement/source.py:38-39` fixes (checked against `configs/nemotron-3-ultra.json`): relu2, `n_group = topk_group = n_shared_experts = 1`, `use_conv_bias`, `time_step_min = 0.001`, no biases.
- **Router dtype.** In the checkpoint the router weight is BF16, and only `e_score_correction_bias` is F32 [hf: shard headers]. The FP32 router that transformers shows is an in-memory upcast (`_keep_in_fp32_modules_strict`). `functions/super/released.py:106` accepts BF16/F32; RFC 0004 states how the bias enters the bf16 shape's `sigmoid_lut` router.
- **MTP excluded.** `mtp.*` tensors are left out of the commitment. vLLM runs with speculative decoding **off** in phase 1 (RFC 0012).
- **Source text.** `examples/nemotron-ultra.model` (a source, `numerics = real`):

```
# Nemotron 3 Ultra (NVIDIA, 550B-A55B), as a source. A layer is one block.
# Left out: the least step of 0.001, which isn't proved, the layers that predict further tokens, and the 1e-20 in the router's divisor.
model Ultra {
  vocab = 131072
  d_model = 8192
  context = 262144
  start_token = 10
  norm = RMSNorm(eps = 1e-5)
  m = Mamba2(heads = 256, head_dim = 64, state = 128, conv = 4, groups = 8)
  a = Attention(heads = 64, kv_heads = 2, head_dim = 128, pos = none)
  e = MoE(experts = 512, top_k = 22, router = sigmoid, selection_bias, normalize = chosen, gain = 5, latent = 2048,
          expert = MLP(hidden = 5120, act = relu2), shared = MLP(hidden = 10240, act = relu2))
  layers = 4 * [3 * [m, e], m, a, e, 2 * [m, e], m, a, e, 3 * [m, e], m, a, e] + 4 * [m, e]
}
```

`start_token = 10` is Super's value. The tokenizer is byte-identical, but RFC 0004 must still confirm the token.

### 6.3 Widening the bf16 hybrid shape (RFCs 0005, 0006, 0007)

One new shape, **`UltraWide`**, is added beside upstream's `WIDE` in `functions/hybrid/rules.py`. Its sizes [ours: `ULTRA_WIDE` in `[rfc0006 4/4]`, `fork/patches/`]:
- layers 64, width 8192;
- scan_heads 256, groups 8, members ≤ 32;
- pool 512, chosen 22, latent 2048, picked 5120, shared 10240.

Changes by bound:

| Bound | Change | Kind of work |
|---|---|---|
| B1 depth | Lift Python's cap to 64. Tenant bits are 2 a layer, and only where a layer has both kinds of its pair; a public text fixes each layer's kinds, so it has **none** [up: `spec/MIXED.md` §2]. Several upstream sites read `num_hidden_layers` or `hybrid_override_pattern` directly (RFC 0004). Planner, frame stacking and file counts (≤ 56 files, frame ≤ 2^26 words) are re-checked at 60 layers | engineering, plus the first run past 48 |
| B2 Mamba width | Lean: `Scan.ok` from `heads < 256` to `heads ≤ 256` with `members < 256`; `MixScanTop.wide` from `< 2^14` to `≤ 2^14`. Re-prove the dependent lemmas. Python: `scan.py:43` to `≤ 2**14`, and `takes.py` SIZES to 256. **Not** beyond 256: that would break the d_inner ≤ 2^14 budget the theorems need | **Lean re-proof** (expected light) |
| B3 heads a group | Re-tile `addStates` (`OWN = 4, TEAMS = 4`, static shared memory just under 48 KiB) for 32 members, or loop over two half-groups. Lift the Python check and the Lean `cards` check, which no theorem reads. CPU = GPU byte equality on toys at 32 a group | **kernel**, no re-proof |
| B4 shared | Lean `Experts.ok`: `shared ≤ 2^14`. Re-close the size bound in `MixExpertsTotal` (arithmetic, `norm_num`). Python `takes.py` to match | **Lean re-proof** (expected light) |
| B5 expert table | Find what `pool / 8 · picked ≤ 2^18` and `pool · max ≤ 2^21` protect in planner and prover (a one-week spike), then raise them to 2^19 and 2^22, or split each card's experts into two tables | engineering, maybe kernel |

**Invariant.** Every widened predicate is re-proved and `lean/tools/check.sh` passes (134 min, 38 GB [up: `lean/RUNS.md:222`]; the build alone is 68 min on 46 threads [up: `lean/README.md:46`]). No `sorry`, no new axioms. `lean/tools` already enforces the axiom list.

### 6.4 Numerics and calibration (RFC 0008)

The bf16 hybrid shape departs from GPU bf16 in documented places. Each departure has a converter-fitted range that is **not proved** to contain the model's activations [up: `spec/MIXED.md:52`]:
- the squared sums' floor of 2^-20 and clamp of 2^15;
- the per-layer gains p = 2^a and q = 2^b;
- the logstep clamp, which holds the step between 2^-40 and 2^14.5;
- the 24-octave decay cutoff;
- the 8-octave window bucket.

RFC 0008 defines the **calibration run**:
1. A float32 reference forward of Ultra on a fixed corpus: 2,000 prompts in 8 languages, code and prose, 1K and 8K.
2. Per-layer histograms of every clamped quantity.
3. The converter's refusal check (`functions/hybrid/experts_frame.py`) is run on Ultra.

Its outputs are new gains and, if needed, a widened clamp. A widened clamp is a Lean change, and goes through RFC 0005/0006's process. The **accumulation length** doubles to K = 16384 (Mamba `out_proj`). The exact-sum machinery is length-generic, but its limb and range budgets are re-checked in `plan/bounds.py`.

### 6.5 Specs and keys (RFC 0010)

- **Specs.** `ultra-bf16` (1K) and `ultra-bf16-8K`. Each is a public-architecture text in `numerics = bf16`: a class of one, with exact sizes, the Ultra layer line, and only the kinds Ultra uses.
  - `gain`, `shared_gain` and Mamba-2's norm `eps` are **private in place**, as the language requires beside Mamba-2 or latent experts [up: `spec/TAKEN.md:42`]; the top-level norm `eps` stays as lowering writes it. Whether this bf16 text passes `index --hiding` is **unknown**: the upstream text that fails it "with public numbers of Mamba2" is the integer-route test `tests/unseen/hybrid` [up: `spec/TAKEN.md:44`], and the bf16 test `tests/unseen/mixed.model` was kept but never run with `--hiding` [up: `spec/TAKEN.md:46`]. RFC 0010 makes it a toy test in M1.
  - Texts are generated by `./fp lower examples/nemotron-ultra.model OUT --numerics bf16 --context 8192`, then reviewed against the draft in RFC 0010.
- **Constraints.** Taken from `examples/hidden-bf16.constraints` (`Scored(unit_bits = 10, clip = 2816, …)`), with the start token re-derived.
- **Parameters.**
  - Modelled on `examples/hidden-bf16.par`: `prime128_binary128`, Reed–Solomon, BLAKE2b, security 128, work 23 [up: `examples/hidden-bf16.par:2-4`].
  - Slots come from the HBM model on H200: **14 / 7 / 3 / 1 slots per card** at 1K / 2K / 4K / 8K, i.e. 112 / 56 / 24 / 8 requests a batch [est: `tools/hbm_estimate.py`]. At 1K, 15 slots need 154.0 GB against a room of 153–155 GB depending on how the H100 room is carried over (RFC 0009), so 14 is planned and 15 is taken only if M1's measured fit leaves ≥ 3 GB spare. `run/kit.py make`'s own fit decides.
- **Planning budget** [est]: 1.5–2.5 h and 150–300 GB RAM per key, against hidden-bf16's 55 min and 110 GB [up: `run/README.md:27-30`].

### 6.6 Hardware (RFC 0003) and memory plan (RFC 0009)

**Reference platform.**

| Machine | Purpose | Spec |
|---|---|---|
| **P1 prover/serving node** | convert, commit, serve, prove | 8× H200 SXM 141 GB (NVLink, ECC on), x86-64-v3, **4 TB DDR5**, no swap, **≥ 16 TB NVMe** (RAID-0), Linux ≥ 6.2, CUDA 13.4–13.9, g++ 13 |
| **P2 CPU node** | planning, Lean build/keep/klq/spec-check, readable/ checks | ≥ 96 cores, **≥ 1.5 TB RAM**, 4 TB NVMe |
| **P3 dev GPU** | toys, kernels, CPU=GPU equivalence | 1–2× H100/H200 |

**Why H200.**
- Same sm_90 instruction set, so the prover's Hopper-only CUTLASS kernels run unchanged.
- HBM rises from 80 to 141 GB per card, which gives an 8K slot and a full 1K batch.
- The 8-card single-node model of the protocol is kept.
- vLLM serves Ultra on 8×H200 with FP8 experts (~585 GB). BF16 does not fit: 1.099 TB of weights against 8 × 141 × 0.85 ≈ 959 GB [ours, est]. The writer's tokens are scored, not proved, so an FP8 writer is what upstream already does for Super [up: `run/write.py:191-201`].

**Why not B200.** More than 100 of the ~1,450 kernels compile to traps on Blackwell [up: `spec/LIMITS.md` "Machines"]. Moving there is a port.

**Code changes for H200 (RFC 0009):**
- `--room` (default 83.5e9) [up: `prover/program.cpp:884`];
- `ROOM/ROOMY` (88e9 / 70e9) [up: `functions/exact/takes.py:20`];
- the `"H100"` string check [up: `start.py:141`];
- `run/long/fit.py` thresholds;
- `run/setup.py`'s GiB disk budgets, and the 2^34 cap in `kept_gib` [up: `run/setup.py:345-348`].

**Host RAM budget [est].**

| Item | Size |
|---|---|
| Converted weights in page cache | ~1.1 TB |
| Prover overhead | ~0.25 TB |
| Sleeping vLLM (FP8 experts + BF16 rest), with its KV cache capped at 8 GiB a card (RFC 0012; uncapped it pins ~0.9 TB) | ~0.65 TB |
| OS and slack | ~0.2 TB |
| **Total** | **≈ 2.2 TB** |

4 TB gives ~1.8× headroom. **Degraded mode** on a 2 TB host: vLLM does not sleep; it restarts and reloads each turn, as long keys already do [up: `run/ROOMS.md`]. It is documented, not supported.

### 6.7 Serving (RFC 0012)

- **Writer.** The upstream writer (vLLM 0.32.0, torch 2.13.0, flashinfer 0.7.0.post1 [up: `run/writer.txt`]) with Ultra's config. vLLM serves Ultra since 0.22 [web: vLLM blog, 2026-06-04], but NVIDIA's recipe uses `--trust-remote-code`, which the upstream writer forbids (`trust_remote_code=False` [up: `run/write.py:231`]). Whether vLLM 0.32 reads Ultra's `layers_block_type` config natively is check V1 of RFC 0012; the fallback is `hf_overrides`, never remote code. The writer environment pins its own transformers (5.19.0 [up: `run/writer.txt:183`]) apart from the 4.57 of every other step.
- **Settings.**
  - TP = 8 (`cards`); online FP8 per-channel MoE, as for Super [up: `run/write.py:191-201`].
  - `mamba_ssm_cache_dtype float16`, as upstream sets for Super.
  - `max_num_seqs` re-fitted to HBM: Ultra's Mamba state is ~206 MB per sequence in the writer's float16 cache [up: `run/write.py:196`] (~408 MB in the config's float32), which does not bind on H200.
  - MTP speculative decoding **off**.
- **Why off.** The proof scores tokens and never sees how they were drafted. Rejection-sampled MTP preserves the distribution, but it changes bf16 rounding paths, and so the pass rates we must calibrate. We turn it on only after RFC 0013 measures it.

### 6.8 Lean, keys and trust distribution (RFC 0011)

- **Lean runs per key:**
  - `run/lean.py keep PK --own --index-records … --hiding`;
  - the seals, and `klq` for hiding;
  - optionally lean-spec `spec-check`.

  For hidden-bf16, keep took 1,710 s and 52 GiB, and klq 3,401 s and 79 GiB [up: `lean/RUNS.md:116`]. For Ultra we budget ≤ 3 h and ≤ 200 GiB per call, and up to 600 GiB for spec-check at 8K [est].
- **Listing.** Clients refuse unlisted keys unless they keep them with Lean themselves (20–150 min, 20–200 GB per key [up: `run/README.md:156`]) or pass `--unkept`. Our fork **lists our own keys** by the upstream procedure:
  - `client/kits.txt`, `plan/pinned.py`, `run/plans.sums`, `run/lean.sums`;
  - the three lists `plan/compiled.txt`, `plan/written.txt`, `client/src/road/labelled.txt`;
  - `client/src/road/edges.txt`, without which a text has score bars only up to 1,024 tokens [up: `client/src/road/main.rs:416-417`, `guide/scores.md:9`], so the 8K key needs a line backed by RFC 0013's calibration;
  - `readable/` emit [up: `ARCHITECTURE.md:61-65`].

  A client built from our fork then trusts our list exactly as an upstream client trusts Anthropic's. The trust statement is printed in our client README.
- **Commitments.** We publish VK, commitments and index records with digests, signed with a release key, and the trust root states who vouches for the weights. "Crafted [weights] pass any greedy reply at a score above 0" [up: `README.md`], so someone trusted must vouch for them.

### 6.9 Evaluation (RFC 0013)

Upstream's calibration was measured on Maverick and Super only. We re-measure on Ultra:
- **Honest pass rates.** Groups of 30 replies; 8 languages (English, Japanese, Polish, plus 5 thin languages); temperatures 0 and 1, the only ones at which upstream judges inexact replies [up: `guide/scores.md:77`], plus group pass rates at 0.6; 1K and 8K.
- **Dishonest servers:**
  - Ultra NVFP4 (the official 4-bit checkpoint);
  - Ultra with an FP8 KV cache;
  - Super passed off as Ultra;
  - a LoRA fine-tune of Ultra;
  - a hidden system prompt;
  - a part-time cheat (k of 30 replies swapped).
- **Report.** Per-condition AUC and pass rate with confidence intervals. Pre-registered analysis; no post-hoc bars.

### 6.10 Testing (RFC 0014), performance (RFC 0015) and operations (RFC 0016)

**Test ladder.** Each rung gates the next:
1. Unit tests in this repo.
2. Upstream `start.py test` on the fork: 30 min on 12 cores [up: `README.md:97`].
3. `tests/takes.py`, both sides of every widened limit.
4. **mini-Ultra toys.** Made-up weights in Ultra's exact kinds and bound edges (256 Mamba heads in 8 groups, shared 10240, latent 2048) at d_model 256–1024 and 2–7 layers, then 60 layers at d_model 256. Each is run CPU = GPU byte-equal and through `tests/suite/run.sh short|cards`.
5. `tests/unseen.sh`-style text-to-verdict at full security on made-up full-width weights.
6. The full-size runbook on P1.

**Performance protocol.** Throughput and proof size measured upstream's way [up: `guide/performance.md`]: full batches of replies that are not the model's own, the prover alone, then served. Each reported with machine, keys and run IDs.

**Operations.** Upstream's long-command discipline [up: `AGENTS.md`]: `nohup`, one run at a time, resume in place, never delete a run folder, quote the last line in full. Run logs are archived with a manifest (commit, pins, hardware, wall time, peak RAM/HBM).

---

## 7. Security and trust deltas

| Area | Upstream | NemoFlash | Delta |
|---|---|---|---|
| Soundness | Lean-proved for kept keys | Same, under widened predicates, re-proved | Re-proof is part of S2 |
| Key listing | Anthropic's list | Our fork's list | Clients trust our list; documented |
| Planner | Tested; ~10 known faults [up: `spec/LIMITS.md:93`] | Same planner, at new sizes | Lean keep makes the planner untrusted for soundness in the ROM [up: `lean/GAPS.md:32`] |
| GPU prover | Tested | Tested at new sizes; kernels launch larger than checked [up: `spec/LIMITS.md:126-127`] | Completeness and hiding risk, not soundness |
| Hiding | Weights hidden; partly proved | Same claim for `ultra-bf16`: weights, not model kind | `index --hiding` outcome unknown until M1's toy test (§6.5) |
| Weights vouching | A trusted party sees the commit | Same | Named in our release |
| Swap/ECC | No swap, ECC on | Same, checked by `start.py` | none |

The threat model is upstream's [up: `spec/SECURITY.md`, `guide/known-limits.md`]. We add no new party.

---

## 8. Resource budget summary

| Quantity | Maverick (measured) | Super (measured) | **Ultra** |
|---|---|---|---|
| Backbone params / active | 400B / 17B | 120.7B / 12.2B | 549.3B / 55.0B [ours] |
| BF16 weights | ~0.80 TB | 0.24 TB | 1.10 TB [ours] |
| hidden-bf16-style prover tok/s per GPU, 1K | 738 (H100) | 627 (H100) | 100–170 per H200 [est] |
| Requests per 1K batch | 104 | 104 | 112, perhaps 120 (H200) [est] |
| Batch time, 1K | 17.5 s | 20.6 s | 80–150 s [est] (112–120 requests × ~1K tokens at 8 × 100–170 tok/s) |
| Proof size | 24.7 MB | 24.7 MB | 25–35 MB [est] |
| Planning per key | 55 min, 110 GB | (class) | 1.5–2.5 h, 150–300 GB [est] |
| Lean keep per key | 1,710 s, 52 GiB (class) | (class) | ≤ 3 h, ≤ 200 GiB [est] |
| Commit | 36 min (bf16) | — | ~50 min [est] |
| Disk at 1K / with 8K | ~2.2 TB | ~1.5 TB | ~5 TB / ~7 TB [est] |
| Host RAM, prover + sleeping vLLM | ~1.36 TB (prover pins 0.79, vLLM asleep 0.57) [up: `run/README.md:237`] | — | ~2.2 TB [est] (RFC 0009) |

The tok/s estimate takes Super's 627 and scales it two ways: by the active-parameter ratio (12.23 / 54.99), and by the weight-streaming cost of ~137 GB per card per batch. H200's HBM bandwidth (4.8 vs 3.35 TB/s) helps the memory-bound parts. [research/04-resource-model.md](research/04-resource-model.md) shows the arithmetic.

---

## 9. Milestones

| M | Name | Exit gate | Main RFCs | Est. effort | GPU use |
|---|---|---|---|---|---|
| **M0** | Foundations | Repo, CI, fork and submodule pinned. Upstream routes 1–4 reproduced; route 5 on **Super hidden-bf16** at 1K on P1, with throughput within 15% of upstream's 627 tok/s/H100 scaled to H200 | 0001–0003, 0014, 0016 | 3 pw | 1 week P1 |
| **M1** | Ultra on paper | Ultra source text lowers; `./fp check` passes with Python bounds lifted; `start.py member` reads Ultra; HBM and disk plan accepted; mini-Ultra toys at 2–7 layers CPU = GPU | 0004, 0007, 0009 | 4 pw | P3; 0.5 week P1 (float32 calibration pass) |
| **M2** | Proofs widened | Lean predicates B2 and B4 widened and re-proved; B3 kernel re-tiled; B5 capacity raised; `lean/tools/check.sh` green; toys at bound edges kept by Lean | 0005, 0006, 0011 | 5–8 pw (critical path) | P2 |
| **M3** | First light (1K) | S1, S2 at 1K; calibration (RFC 0008) done | 0008, 0010, 0012 | 5 pw | 2–3 weeks P1 |
| **M4** | Measure | S3, S4, S5 | 0013, 0015 | 4 pw | 2 weeks P1 |
| **M5** | 8K | S6 | 0010, 0009 | 3 pw | 1 week P1 |
| **M6** | Release | Fork tagged; listed keys; client builds reproducible; docs complete; S7 | 0011, 0016 | 2 pw | 0.5 week P1 (release rehearsal) |

pw = person-weeks. GPU time is budgeted in RFC 0003 (~9,400–11,400 P1 GPU-hours plus 25% contingency [est]). The critical path is M2: the Mamba lifts (Lean for B2, a kernel for B3). M1 and M2 run in parallel once M0 is done. Total ≈ 26–29 pw, or ~4–5 months for a team of three (proof-systems/Lean, GPU, ML infra) working with agents.

---

## 10. Risks

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R1 | The Mamba lifts are harder than reading suggests: B2's re-proof touches more lemmas than the two found, or B3's re-tiled `addStates` cannot keep its shared memory under the static limit | M | H | RFC 0005's 2-week spike before M2's estimate is committed; B3 can fall back to two passes of half-groups. (The 16-group rewrite was examined and rejected: it does not touch B2, and it changes the group norm) |
| R2 | Ultra's activations break the relu² clamp 2^15 or the floors; the converter refuses | M | H | Calibration first in M1 (it needs only CPUs and a float32 forward on P1); a clamp change rides with RFC 0006's Lean work |
| R3 | Per-card keys > 70e9 bytes have never run in bf16; `fit.py` places buffers on the host and slows batches | H | M | H200 room; measure in M1 with `run/long/fit.py` on toys at full width |
| R4 | Depth 60 exposes planner or audit faults never seen at 48 | M | M | Toys at 60 layers in M1; Lean keep makes faults visible (refusal, not unsoundness) |
| R5 | Upstream releases a new version mid-project and keys break | M | M | Pin; rebase only at milestone boundaries; patch queue per RFC |
| R6 | 8×H200 with 4 TB RAM not available | M | H | P1 spec accepts 3 TB with degraded serving; cloud fallback list in RFC 0003 |
| R7 | Honest Ultra fails pass rates in thin languages more than Super does | M | M | Pre-registered evaluation; publish, don't tune bars post hoc |
| R8 | Hiding check (`index --hiding`) refuses the public Ultra text (upstream's bf16 analogue was never run with `--hiding`) | M | M | Toy test in M1 (RFC 0010); private numerics as the language requires; else ship without the hiding claim, and say so |
| R9 | Proofs exceed 64 MiB at 60 layers | L | M | Byte price in `.par`; measured in M1 on toys at full depth |
| R10 | Licensing (OpenMDW-1.1 attribution; upstream's exceptions) | L | M | RFC 0002 review; attribution in texts and NOTICE |

---

## 11. Open questions

Each is tracked in its RFC:
1. Why Python's `scan.py:43` check is strict (`< 2**14`) when the theorems need only `≤ 2^14`, and whether a planner layout relies on it. (0005)
2. Can `addStates` hold 32 members a group in its shared memory, or does it take two passes? (0005)
3. What `pool / 8 · picked ≤ 2^18` protects in planner and prover. (0006)
4. Does vLLM 0.32's NemotronH path round the Mamba and router stores the way upstream fitted for Super [up: `THIRD_PARTY.md:44`]? (0012)
5. Which `start_token` does Ultra's chat template make unused? (0004)
6. Can the prover run with vLLM's sleeping copy in 4 TB, or should serving and proving alternate by reload? (0009, 0012)

---

## 12. Future work (RFC 0017)

- **Ultra in a class with Super** (hidden-bf16-XL), to hide which model it is.
- **The integer route** for Ultra (int_hybrid at d_model 8192, latent 2048).
- **Blackwell port** (sm_100).
- **More than 8 cards.** This reaches the protocol parameter `cards`, `MAX_CARDS`, and the soundness domain bound "≤ 2^31 points, which holds on up to 8 cards" [up: `spec/SECURITY.md:199`].
- **Kimi K3 class (2.8T).** New functions for KDA, MLA, AttnRes and SiTU-GLU; MXFP4 numerics; multi-node.

---

## Appendix A. Reproducing the numbers here

```
python3 tools/nemotron_params.py configs/nemotron-3-ultra.json      # §4.2, §5.2
python3 tools/nemotron_params.py configs/nemotron-3-super.json      # Super passes every bound
python3 tools/hbm_estimate.py --class-bounds                        # reproduces upstream's 13/6/2/1 slots
python3 tools/hbm_estimate.py configs/nemotron-3-ultra.json         # §5.3, §6.5
python3 -m unittest discover -s tests -v
```

## Appendix B. Glossary

Upstream's glossary is `upstream:GLOSSARY.md`. Terms specific to this project:

| Term | Meaning |
|---|---|
| FlashProve layer | One mixer (Mamba-2 or attention) and optionally one half (MoE or MLP) that reads its output. Super's 88 blocks are 48 layers; Ultra's 108 are 60 [ours: `tools/nemotron_params.py`] |
| UltraWide | The new bounded shape of `functions/hybrid` sized for Ultra (§6.3) |
| P1 / P2 / P3 | Reference machines (§6.6) |
| B1–B5 | The bounds Ultra exceeds (§5.2) |
| [up] [hf] [ours] [est] | Evidence tags (top of this document) |
