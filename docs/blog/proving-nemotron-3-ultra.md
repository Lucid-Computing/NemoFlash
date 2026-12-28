---
title: "Proving NVIDIA Nemotron 3 Ultra (550B-A55B) in native BF16 with FlashProve"
date: 2026-12-28
authors:
  - Lucid Computing
summary: "How we extended Anthropic's FlashProve across 27 patches, Lean 4 re-proofs, a two-pass Mamba-2 CUDA kernel, a 1.06 TB host-memory fix, and a bit-exact 0.27% squared-ReLU rescaling to generate and independently verify full end-to-end zero-knowledge inference proofs of Nemotron 3 Ultra on 8x H200."
tags:
  - zero-knowledge
  - flashprove
  - nemotron-3-ultra
  - lean4
  - cuda
  - verifiable-inference
---

# Proving NVIDIA Nemotron 3 Ultra (550B-A55B) in native BF16 with FlashProve

On 24 and 27 December 2026, we generated and verified two full end-to-end zero-knowledge proofs of native BF16 inference on NVIDIA Nemotron 3 Ultra 550B-A55B (549,308,968,960 committed backbone parameters, 560,524,578,816 total stored parameters including the excluded 11.2B multi-token prediction head, and 54,985,076,736 active parameters per token). Both proofs cover all 108 blocks (60 FlashProve layers, embedding to output logits) on a single 8x NVIDIA H200 node using a 27-patch fork of Anthropic's [FlashProve](https://github.com/anthropics/FlashProve) v0.20.0 (pinned at `c0b901329435f3060a9b98720529ef1d5575ae69`).

Each batch proof is 18.43 to 18.44 MB (27.30 to 27.36 MB with commitment proofs and receipts), scores exact match (`G = 0`), and verifies on CPU without weights or GPUs in about 25 seconds with Lean on a verifier key derived from scratch on a separate server. Both proofs also pass in seconds under `--quick` on unmodified upstream FlashProve `c0b9013` inside Docker on an arm64 Mac. The proof bundle, run logs, verification scripts, and recomputable overhead logs are published in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71) (`nemoflash-ultra-proofs.tar.gz`, 71,854,631 bytes, SHA-256 `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3`).

As of 28 December 2026, to our knowledge from public benchmarks and proof artifacts, Nemotron 3 Ultra is the largest model with an open-source, publicly verifiable, full end-to-end cryptographic zero-knowledge inference proof (downloadable proofs, public verifier, and open Lean 4 formal proofs), the largest model publicly reported as proved end to end in native BF16 without weight quantization, and at 55.0B active parameters per token, the highest active-parameter compute per token publicly reported for an end-to-end ZK inference proof. In closed-source commercial work without public code, verifiers, or downloadable proof artifacts, [Attestable reported on 4 December 2026](https://attestable.com/blog/provable-security-survive) proving a modified, integer-quantized variant of GLM-5.3 (754B-class MoE, ~40B active) up to 1M-token context alongside integer-quantized Llama 4 Maverick (400B / 17B active) on 8x H200.

Four boundaries sit beside that claim from the start. First, the committed weights are a bit-for-bit reversible, BF16-exact power-of-two rescaling of 336,168 routed expert neurons (0.27%) across three layers, because FlashProve's unmodified converter rejects the raw checkpoint. Second, tying either weight commitment to NVIDIA's Hugging Face checkpoint rests on our run records rather than on the proof itself. Third, the 8-slot verifier key (`fbb40e66...`) is unlisted and depends on our fork's widened Lean predicates, which nobody outside Lucid has audited yet. Fourth, the safeguard model is FlashProve's placeholder, which detects nothing.

## Where 550B-A55B sits in verifiable inference

Claims about ZK-proved LLMs blur quickly when component microbenchmarks, sampled spot checks, and hardware enclaves sit side by side. What separates published systems is whether they prove a full forward pass end to end, publish verifiable proof artifacts, and rest on cryptographic assumptions rather than hardware trust.

| System | Date | Model | Total / active params | Full end-to-end ZK proof? | Public proof / open source? | Measured proving speed | Proof size & CPU verify |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| **NemoFlash (Lucid Computing)** | Dec 24 & 27, 2026 | NVIDIA Nemotron 3 Ultra (BF16) | **549.3B / 55.0B** (560.5B stored) | Yes (all 60 FlashProve layers, 1K slots) | Yes (2 proofs in Discussion #71; 27-patch fork) | 8x H200: 541 tok/s (68/GPU at 112 slots, 32.8x vLLM BF16) / 363 tok/s (45/GPU at 8 slots) | 18.4 MB (8-slot), 28.7 MB (112-slot); ~25 s w/ Lean |
| [Anthropic FlashProve v0.20.0](https://www.anthropic.com/research/progress-on-flashprove) | Dec 17, 2026 | Llama 4 Maverick; Nemotron 3 Super | 400B / 17B; 120.7B / 12.2B | Yes (1K to 256K ctx) | Yes (Apache-2.0) | 8x H100 (per GPU): 3,680 tok/s (10-bit), 2,900 tok/s (12-bit hiding), 852 tok/s (BF16 Maverick), 627 tok/s (BF16 Super) | 23 to 24 MB (1K); 0.3 to 0.6 s 1-core |
| VerInf (`JamesPetrie/VerInf`) | 2026 | Llama 4 Maverick (int) | 400B / 17B | Yes (1,000-token pass) | Yes | 1x DGX Spark: ~0.02 tok/s (14.3 hours) | 93.6 GB; ~1 day |
| [Attestable](https://attestable.com/blog/provable-security-survive) (commercial) | Dec 4, 2026 | Modified GLM-5.3 (int, 78 layers); Llama 4 Maverick (int) | 754B-class / ~40B; 400B / 17B | Claimed (up to 1M ctx on GLM-5.3; 1K on Maverick) | No (closed-source; no public code, verifier, or proof) | 8x H200: GLM-5.3 131 tok/s/GPU at 64K to 42 at 1M (table; prose ~150 at 128K, ~40 at 1M); Maverick ~1,200 tok/s/GPU (~9,500/node) at 1K | GLM-5.3: ~3.5 MB, ~200 ms 1-thread CPU; Maverick: 2.77 MB, 40 ms |
| [FlashProve-Next](https://arxiv.org/abs/2611.33741) | Nov/Dec 2026 | Qwen3-30B-A3B-FP8, Qwen3-4B | 30B / 3B | Partial (spot-checked sampled circuit) | Yes (Qwen3-4B proof shipped) | 1x GPU: 50 to 114 s prove stage | 8.39 MB container; 283 to 391 ms |
| [ZK-DeepSeek](https://arxiv.org/abs/2511.19902) | Nov 2025 | DeepSeek-V3 submodules (o1js/Kimchi) | *(671B / 37B target)* | No (8 isolated components only) | Code/weights; no full proof | CPU: 2,447 to 204,138 s per component (56.7 h for one `24x7168x512` GeMM) | 32 to 36 KB per component |

Among open-source, publicly verifiable ZK systems, Meta Llama 4 Maverick (400B total / 17B active) was the prior largest model proved end to end (by VerInf and Anthropic FlashProve); Nemotron 3 Ultra is 1.37x larger in total backbone parameters and 3.2x larger in active parameters per token, and 4.55x larger in backbone parameters (4.50x active) than Nemotron 3 Super (120.7B / 12.2B active). In closed-source commercial work, Attestable's 4 December 2026 post reports larger total parameters and much longer context (a modified integer-quantized GLM-5.3 at 754B-class total / ~40B active up to 1M tokens, superseding its August 2026 Gemma 4 31B benchmark), though without published proof artifacts, open verifier binaries, public formal proofs, or a native BF16 benchmark.

Three other verifiable-inference families rely on different trust assumptions and belong in separate categories. Hardware TEEs (NVIDIA Confidential Computing on H100/B200, Intel TDX, AMD's SEV-SNP, and hosted platforms such as Phala and Tinfoil) run 671B to 1T+ models under 10% overhead, trusting silicon and firmware rather than cryptographic soundness. Optimistic ML (opML) relies on economic bonds, public re-execution, and challenge windows, yielding delayed finality and no weight hiding from challengers. Activation-hash spot checks like TOPLOC verify locality-sensitive hashes of intermediate activations, requiring open weights and validator GPUs to re-run inference. FlashProve and NemoFlash produce software-only validity proofs resting on BLAKE2b in the random-oracle model, checked on a plain CPU with no access to weights.

## What FlashProve actually proves (and leaves out)

FlashProve proves a score (one of 42 grades) measuring how far a batch of served reply tokens lies from the choices of committed model weights and safeguards under FlashProve's defined arithmetic function. It does not prove that a serving stack ran PyTorch or vLLM bit for bit.

The underlying proof system is a public-coin zero-knowledge IOP compiled via BCS-style Fiat-Shamir with proof-of-work (`work = 23`), over the 128-bit prime field $p = 2^{128} - 9 \cdot 2^{32} + 1$ (`prime128_binary128`) with BLAKE2b Merkle commitments to Reed-Solomon codewords in the Johnson regime. Masked sum-checks carry a running claim backward from outputs to inputs. To prove BF16 inner products exactly without quantizing weights to integers, FlashProve draws a late random 126-bit prime $q$ and checks dyadic-exact sums via batched remainders. The verifier's own sparse linear algebra is delegated to a committed circuit in the Spark/Spartan style. For our 8-slot key (`run/ultra-1k-8.par`, `proofs = 17000`, security target 128), the soundness audit in `key-machine-C.log` reports `129.99 bits a round, 120.93 in all, 101.72 without work`, check error $2^{-121.23}$, and hiding within $2^{-187.0}$.

Only at score `G = 0` (`K = 0, E = 0`, `bits: none set`) is every proved token the exact argmax of the committed weights under FlashProve's defined BF16 exact-sums function. GPU serving kernels (PyTorch, vLLM, FlashInfer) round per operation and per accumulation tile, whereas FlashProve accumulates exact inner products and applies defined BF16 rounding, squared-ReLU floors ($2^{-20}$ steps below $2^{-13}$) and clamps ($2^{15}$), and a 24-octave Mamba-2 decay cutoff. Identical weights can still produce different argmax tokens in vLLM versus FlashProve on close logits. Every verifier verdict prints that limitation explicitly: `state space drops old tokens, and floors and clamps go untold`.

Weight hiding depends on the commit key. When a provider commits weights with a secret random PRF key (as we did for `one-reply` on 24 December, model commitment `2c410b66...`), the commitment and proofs hide the weights. When a provider passes `--published` (as we did for `eight-replies` on 27 December, model commitment `49179085...`), FlashProve uses a public deterministic commit key, dropping weight hiding so anyone with the checkpoint can recompute the commitment. Neither mode embeds a human-readable model name in the proof; binding a commitment hash to NVIDIA's checkpoint requires either a trusted voucher or independent recomputation.

FlashProve's Python planner is unproved and has documented faults (`upstream:spec/LIMITS.md:93`), and its GPU prover and weight converters are only tested. Lean 4 verification keeps those moving parts out of the soundness trusted computing base: `lean/KL` proves the Lean verifier sound in the random-oracle model, and `proved/` proves that the fast Rust client verifier accepts only what Lean's verifier accepts.

Upstream's glossary uses three terms of art that should never be rounded up. A key is `kept` once Lean's `klv` checks the planner's constraint program and schedules against `KL/Eval*`, removing the planner and prover from soundness. Listing goes further: a `listed` key appears in `client/kits.txt`, `run/plans.sums`, and `run/lean.sums` with client files emitted from `readable/`, and upstream claims its Rust-verifier theorem only for listed keys and builds. Saying a checkpoint `fits` (`FITS` versus `REFUSED`) means only that it satisfies structural bounds and format checks, not that runtime activations stay inside numerical clamps. Our 8-slot Ultra key is kept by our fork's Lean build and unlisted, so checking it with Lean requires deriving and keeping the key from our fork.

## Why a 550B hybrid Mamba-2 and MoE model breaks upstream limits

Nemotron 3 Ultra (`nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`, revision `77df655d5e9f8362164ed14dd8b48f8bce657498`, OpenMDW-1.1) is the only open-weight model above 400B whose every block type already exists in FlashProve v0.20.0. Anthropic built `functions/hybrid` for Nemotron 3 Super (120B-A12B), covering Mamba-2, NoPE GQA attention, and Latent MoE with squared-ReLU experts and a sigmoid router with FP32 selection bias. Upstream even cited Nemotron 3 Ultra in `THIRD_PARTY.md:18` as a possible source of 17 constants and the 8-octave scan window bucket. Larger open models like DeepSeek-V3/V4, Kimi K3, Qwen3.5/3.8, and GLM-5 rely on MLA, Gated DeltaNet, KDA linear attention, sparse indexers, or native MXFP4, none of which exist in FlashProve.

We chose the BF16 hybrid route (`functions/hybrid`) over FlashProve's faster 12-bit integer route (`functions/super`) because the integer route hard-codes Super's dimensions into Lean variable tops (`lean/KL/NemBase.lean`: `d = 4096`, `latent = 1024`, `head = 16`) and CUDA headers (`functions/super/format.h`). On the BF16 hybrid route, Ultra uses the exact same block kinds and breaks five size bounds.

| Dimension | Nemotron 3 Super (120B-A12B) | Nemotron 3 Ultra (550B-A55B) | Upstream BF16 hybrid limit |
| --- | ---: | ---: | --- |
| Backbone params (committed) | 120.67B | 549.31B (1.099 TB BF16) | 51 x 26.1B (1.33T) |
| Active params / token | 12.23B | 54.99B | fits |
| Blocks (Mamba-2 / MoE / NoPE Attn) | 88 (40 / 40 / 8) | 108 (48 / 48 / 12) | grouped into layers |
| FlashProve layers (mixer + optional half) | 48 | 60 (36 `ME`, 12 `M`, 12 `*E`) | `<= 48` (Python; Lean allows 96) |
| `d_model` / vocab (untied) | 4,096 / 131,072 | 8,192 / 131,072 | `< 2^14` / `2^17` |
| Attention heads / KV heads / `head_dim` | 32 / 2 / 128 (NoPE) | 64 / 2 / 128 (NoPE) | fits |
| Mamba-2 heads x `head_dim` (`d_inner`) | 128 x 64 (8,192) | 256 x 64 (16,384 = `2^14`) | `heads < 256`; `d_inner < 2^14` (Python, Lean, CUDA) |
| Mamba-2 groups / heads per group | 8 / 16 | 8 / 32 (group-norm width 2,048) | `<= 16` / group (Python, Lean `cards`, CUDA) |
| Routed experts / top-k / latent | 512 / 22 / 1,024 | 512 / 22 / 2,048 | `<= 1,024` / `<= 32` / `<= 2^11` (edge) |
| Expert hidden / per-card expert rows | 2,688 / 172,032 | 5,120 / 327,680 (64 experts/card) | `<= 2^13` / `<= 2^18` (262,144) (Python, Lean `cards`) |
| Shared expert hidden (`relu2`) | 5,376 | 10,240 | `<= 2^13` (8,192) (Python, Lean) |

Routed experts account for 515,396,075,520 parameters, or 93.83% of Ultra's backbone. Split across 8 cards (64 experts per card), routed expert weights take 2.68 GB per card per MoE layer, or 128.8 GB per card across 48 MoE layers. They cannot sit in HBM beside activations, so FlashProve streams weights layer by layer from host RAM on every batch. Moving from 8x H100 (80 GB) to 8x H200 (141 GB) preserves Hopper's `sm_90a` ISA so FlashProve's ~1,450 CUTLASS kernels compile unchanged while providing enough HBM for 1K batches (up to 112 slots, 14 per card) and future 8K slots.

Our fork on `c0b9013` is organized as 27 patches across 13 RFC-backed series (`fork/patches/`, yielding fork commit `23533063368f5e9a627ba44c50f2dce65a63660d`, tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`; see [fork/README.md](../../fork/README.md) and [docs/SPEC.md](../SPEC.md)).

### Widening the five size bounds (B1 to B5)

Depth (B1, patch `0008`, [RFC 0007](../../rfcs/0007-depth-beyond-48.md)) was the simplest fix: Lean already admitted 96 layers, and only `functions/hybrid/takes.py:33` stopped at 48, so we lifted Python's cap to 64.

Mamba-2 width (B2, patches `0009` and `0011`, [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md)) required real Lean proof work. Ultra's 256 heads of 64 channels put `d_inner` at exactly `2^14 = 16,384` against a strict `< 2^14` bound in Python (`functions/hybrid/scan.py:43`) and Lean (`lean/KL/MixScanRules.lean:22`, `MixScanTop.lean:15`). Our spike ([research/05-mamba-spike.md](../research/05-mamba-spike.md)) verified that no 14-bit channel index or sentinel sat behind the strict inequality. We changed `Scan.ok` from `heads < 256` to `heads ≤ 256 ∧ members < 256`, changed `MixScanTop.wide`'s third conjunct from `< 2^14` to `≤ 2^14` (an internal lemma where every reader required only `≤`), and updated all 10 dependent proofs across `MixScanTop`, `MixScanFill`, `MixLine`, `SaysHoused`, and `MemberBf16*`. On the GPU side, an independent soundness review caught a refusal in `functions/hybrid/scan_steps.cu` (`REQUIRE(heads < 256)`), which would have launched 288 threads against `__launch_bounds__(256)`. At 256 heads, the 512 seats fit exactly into one 256-thread block with no padding.

Mamba-2 group size (B3, patches `0010` and `0011`, [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md)) turned out to be a CUDA tiling limit rather than a soundness bound. Lean's scan theorems already allowed up to 255 heads per group; the 16-member cap lived in Lean's `cards` check (`DslWalkFloats.lean:109`, marked "No theorem reads it") and in `addStates` (`functions/hybrid/scan_folds.cu:12,56`). That kernel tiles `OWN = 4` members across `TEAMS = 4` warps in 45,056 bytes of static shared memory, just under Hopper's 48 KiB static limit. Doubling `TEAMS` to 8 would push shared memory to 116 KiB (118,784 bytes) of dynamic smem, halve occupancy, and double the members summed into `i64` limb accumulators without an existing overflow proof. Instead, we modified `addStates` to run two 16-member passes and add the two outputs modulo the drawn prime $q$. Because `joined(words)` computes $\sum_k w_k 2^{32k} \bmod q$ as a field element `Fe` and `Fe` addition is modular addition, two passes match one 32-member pass identically while keeping shared memory and `i64` accumulator ranges unchanged. We rejected splitting 8 groups of 32 into 16 groups of 16 with duplicated B/C rows because FlashProve ties Mamba's gated group-RMSNorm width to `members * 64`, so changing group count would change the norm semantics and force rewriting norm theorems.

Shared expert width (B4, patches `0012` and `0013`, [RFC 0006](../../rfcs/0006-latent-moe-at-ultra-widths.md)) touched one Lean predicate and one arithmetic bound. `Experts.ok` (`lean/KL/MixExperts.lean:14`) capped `shared <= 2^13`. Its single theorem consumer is `MixExpertsTotal.total.size`, which bounds the MoE update by $2^{272}$. The latent routed sum dominates at $2^{11} \cdot 2^{128} \cdot 2^{128} = 2^{267}$, while raising `shared` to $2^{14}$ moves the shared term from $2^{227}$ to $2^{228}$. With $2^{267} + 2^{228} < 2^{268} \le 2^{272}$ (more than 40 bits of slack), `norm_num` re-closed the proof unchanged. By contrast, `picked <= 2^13` sits tight against a $2^{251}$ budget, and Ultra's 5,120 stays inside it.

Per-card expert rows (B5, patches `0014` and `0015`, [RFC 0006](../../rfcs/0006-latent-moe-at-ultra-widths.md)) reached 327,680 on Ultra (64 experts per card x 5,120 hidden rows) against the `2^18` (262,144) cap. Our spike ([research/06-b5-spike.md](../research/06-b5-spike.md)) audited `plan/`, `functions/`, and `prover/`, confirming 64-bit indexing across `findUnits`, `makeResidues`, and `expertAt` with no fixed-size structure at `2^18`. We raised the Python and `cards` checks to `2^19` rows per card (`pool * max <= 2^22`) and added `ULTRA_WIDE`.

Supporting patches filled in the surrounding plumbing: a NemotronH config normalizer for Ultra's `layers_block_type` list (patches `0003` to `0007`), H200 card-aware memory rooms via `NEMOFLASH_CARD_BYTES` and lifted `kept_gib` disk budgets past $2^{34}$ (patches `0016` to `0019`), an 8 GiB/card KV cache cap for the vLLM writer (patch `0021`), `ultra-bf16` texts (patches `0022` to `0023`), and lowerer fingerprint binding to the changed Lean files (patch `0025`).

### Touching a Lean-verified verifier leaves zero shortcuts

Every Lean edit changes upstream's source sum (`run/lean.sums`) and demands a full build and replay from scratch. On 22 December 2026, we ran `lean/tools/check.sh` on two independent Linux x86-64 machines (jobs 14049 and 14267, taking 64 minutes and 65 minutes):

```text
check.sh: passed: text, build, axioms, replay of 3428 files, built from nothing, on Lean (version 4.33.1, x86_64-unknown-linux-gnu, commit 819816b2e0a3bf405af45ae5c7af2491d8f5bee6, Release); sum 61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55; 64 min
```

Both builds produced the exact same sum across 3,428 files and 121,409 theorems, with zero `sorry` and only Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Patch `0027` touches nothing under `lean/`, so this sum matches the fork tree behind both published proofs.

The Lean edits relax two predicates: `MixScanTop.wide`'s third conjunct weakens from `< 2^14` to `≤ 2^14` (unavoidable at 256 heads), and `Dsl.sized`'s bf16 membership check now admits 32 Mamba heads per group instead of 16. Two companion checks also remain unfinished: `readable/` has not been adapted yet (`readable/Mixed/ScanShape.lean:42` and `FormatWords.lean:41` still expect `heads < 256`), and `proved/check.sh` passed all 428 proof files along with its axiom checks, replay, and unit tests before halting at `FAILED: builds: not all are in ../SUMS` (upstream's unmodified build list).

### The 1.061 TB host-memory trap (RFC 0019, patch `0027`)

After the Lean suite and CUDA kernels compiled, Ultra still failed to launch on our 2.01 TiB H200 host. FlashProve's setup writes 714 transposed expert binaries (1,040,442,245,072 bytes, 1.040 TB) and symlinks the original 232-shard checkpoint directory (1.121 TB) so the prover can read the remaining 949 direct BF16 views (60,309,569,536 bytes across 58 shards) straight out of the source shards. Before starting a batch, FlashProve's OS page-cache walker adds up the allocated blocks of every file reachable in the weight tree and refuses to launch if they exceed available host RAM.

Walking both the transposed expert stacks and the symlinked checkpoint directory summed to 2,161,749,893,120 bytes (2.162 TB), exceeding our host's physical memory before a single prover buffer was allocated. Patch `0027` ([RFC 0019](../../rfcs/0019-ultra-weight-files.md), `--ultra-files`) materializes those 949 direct BF16 views as ordinary files beside the transposed experts, removing the checkpoint symlink from the cache walk. The cached tree dropped to 1,670 files and 1,100,981,129,216 bytes (1.101 TB), saving 1,060,768,763,904 bytes (1.061 TB) without changing a single weight bit or protocol check.

## The real blocker: three expert layers and an impossible exponent constraint

With all five size bounds lifted, Lean green, and host memory under budget, FlashProve's unmodified weight converter (`functions/hybrid/experts_frame.py:53-68`) immediately rejected NVIDIA's pinned BF16 checkpoint:

```text
layer0/rest/latent_gain: floor or clamp would change this model
```

Inside `experts_frame.py`, FlashProve selects one layer-wide binary gain exponent $e \in [-24, 24]$ for each MoE layer's routed experts. Scaling the layer's inputs by $2^{-e}$ (with matching output compensation) places squared-ReLU activations inside the prover's fixed dynamic window: sums under $2^{-13}$ round toward zero in $2^{-20}$ steps, and sums at or above $2^{15}$ clamp just under $2^{30}$. From the weight norms alone, the converter enforces two opposing inequalities on $e$.

To avoid clamp saturation, the largest neuron's effective up-projection norm (`sizes`, scaled by the layer's `fc1_latent_proj * norm` scale) multiplied by $\text{reach} = 1.01 \sqrt{\text{numel}}$ must satisfy $\max(\text{sizes}) \cdot \text{reach} < 2^e \cdot 2^{15}$, which pushes $e$ upward. To limit rounding-floor loss, the weighted mass of faint rows under the rounding floor must satisfy $\text{faint} \le \text{usual} / 2^{12}$; raising $e$ shrinks scaled activations and can only add nonnegative terms to `faint` while the ceiling stays fixed, which pushes $e$ downward.

In 45 of Ultra's 48 MoE layers, a valid exponent exists. In three early expert layers (checkpoint blocks 1, 3, and 5; FlashProve frame layers 0, 1, and 2), the weight norms span too many octaves for any single layer-wide exponent to satisfy both conditions ([RFC 0018](../../rfcs/0018-reversible-ultra-ingest.md)):

| Checkpoint block | Frame layer | Default exponent | Lowest clamp-safe exponent | Faint total at that exponent | Max allowed (`usual / 2^12`) | Target exponent | Shifted neuron pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | -7 | -10 | `1.23617e-16` | `1.91977e-27` | -23 | 7,570 |
| 3 | 1 | -4 | -7 | `5.60334e-14` | `1.16927e-24` | -20 | 72,094 |
| 5 | 2 | -3 | -6 | `1.56427e-12` | `5.25936e-15` | -11 | 256,504 |

In block 1, any exponent below `-10` breaks the clamp check. At `-10`, the faint total is already 11 orders of magnitude past the ceiling (`1.23617e-16` versus `1.91977e-27`). Moving $e$ above `-10` only increases the faint total. The interval of valid exponents is empty, so passing custom layer gains via `--gains` cannot fix blocks 1, 3, or 5.

We could weaken FlashProve's converter rule or widen the squared-ReLU clamp and floor in Lean and CUDA, changing the proved arithmetic itself, or we could exploit an exact mathematical symmetry of the model.

### Squared-ReLU gauge invariance (RFC 0018, patch `0026`)

Nemotron 3 Ultra's routed experts use a non-gated squared-ReLU MLP in the 2,048-wide latent space. Each expert neuron $j$ has an incoming up-projection row $U_j \in \mathbb{R}^{2048}$ and a paired outgoing down-projection column $D_j \in \mathbb{R}^{2048}$, computing:

$$f_j(x) = \max(U_j \cdot x,\, 0)^2 \, D_j$$

Because $\text{ReLU}^2(z) = \max(z, 0)^2$ is positively homogeneous of degree 2 ($\max(cz, 0)^2 = c^2 \max(z, 0)^2$ for any $c > 0$), scaling a neuron's incoming weights by $c = 2^q$ for any integer $q \in \mathbb{Z}$ and its outgoing weights by $c^{-2} = 2^{-2q}$ cancels identically in real arithmetic:

$$\max\big((2^q U_j) \cdot x,\, 0\big)^2 \cdot (2^{-2q} D_j) = 2^{2q} \max(U_j \cdot x,\, 0)^2 \cdot 2^{-2q} D_j = \max(U_j \cdot x,\, 0)^2 \, D_j$$

In plain ReLU networks, this same positive-homogeneity gauge symmetry (as in `arXiv:1906.04721`) pairs $c$ on $U_j$ with $c^{-1}$ on $D_j$; squared ReLU doubles the outgoing shift to $c^{-2}$. Gated activations such as SwiGLU or GeGLU lack this exact cancellation because the sigmoid or GELU gate is not homogeneous.

Restricting $c = 2^q$ to pure powers of two buys an exact floating-point property: for every normal BF16 number that avoids subnormal underflow and overflow, multiplying by $2^q$ or $2^{-2q}$ shifts only the 8-bit exponent field and leaves all 7 mantissa bits intact.

In `run/ultra_ingest.py` (patch `0026`), normal neurons stay untouched and only the outlier neurons in blocks 1, 3, and 5 are pulled down into each layer's target dynamic window (`target = -23, -20, -11`). For each neuron pair with positive effective norm $s$:

$$q = \min\!\left(0,\; 4 \left\lfloor \frac{\text{target} - \operatorname{frexp}(s).\text{exponent}}{4} \right\rfloor\right)$$

with $q = 0$ for $s = 0$. Since $q \le 0$ is a non-positive multiple of 4 (`-16 <= q <= 0` in blocks 1 and 3; `-8 <= q <= 0` in block 5), $2^q U_j$ shrinks outlier up-projection rows so the layer's maximum norm lands on the target exponent while $2^{-2q} D_j$ scales up the paired down-projection column to preserve the neuron's output.

### Checking invertibility and BF16 logits

Across Ultra's 125,829,120 routed expert neurons (48 layers x 512 experts x 5,120 neurons), this schedule touches 336,168 neuron pairs (0.27%), rewriting 1,376,944,128 BF16 words across 15 of the 232 safetensors shards (74,790,087,896 bytes, 69.65 GiB). The remaining 217 shards are symlinked unmodified.

During derivation (`natconvert-14102`), `run/ultra_ingest.py` checks in BF16 integer arithmetic that every shifted word is finite and nonzero with exact BF16 representation, then applies the inverse shifts $(-q, +2q)$ in memory and asserts that all 15 restored shards match NVIDIA's published Hugging Face SHA-256 digests down to the safetensors headers. The source 232-file manifest SHA-256 is `ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8`; the derived 232-file manifest SHA-256 is `d3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847`.

Stock `Filler.fill()` and the unmodified `experts_frame.py` range check then run with zero edits and pass all 96 gain checks across all 108 blocks (`job 12344`).

To test empirical output equivalence, we ran an independent PyTorch BF16 evaluator (BF16 products with an FP32 residual stream between blocks across all 108 blocks, `job 17935`) over 4,097 prompts x 131,072 vocabulary = 537,001,984 next-token logits and observed 0 bit differences between the original and derived checkpoints. In FlashProve's own Python reference (`reference/bf16_mixed.py`, `job 12344`) on the proved prompt, all 131,072 logits also matched with 0 differences against original weights forced through the refused exponent (inside block 1, 1,385,209 of 3,379,200 squared values differed before rounding, all below the rounding floor, and 0 differed after rounding). One caveat belongs right beside that 537M-logit check: 4,096 of the 4,097 prompts were short synthetic questions from 12 templates spanning only 20 distinct top tokens. Zero differences on that set prove equality on those prompts, not on arbitrary text, and do not replace [RFC 0008](../../rfcs/0008-numerics-calibration.md)'s 2,000-text multilingual calibration corpus, which has not yet run.

### The cryptographic trade-off of rescaling and `--published`

Because rescaling alters 15 shards, the weight commitment binds to the derived copy rather than to NVIDIA's raw bytes. A proof only ties replies to a commitment hash. When committed with a secret random PRF key (as in our 24 December `one-reply` proof, model commitment `2c410b66...`), weights stay hidden, which also means a third party without that PRF key cannot recompute the commitment from NVIDIA's release.

For open-weights checkpoints, hiding weights is optional when the point is auditing that a server ran the public model. On 27 December, we added one word (`"--published"`) to the flag allowlist in `run/ultra_files.py:202` (`verify/published.patch`, touching nothing in proof verification) so our second proof (`eight-replies`) could commit using FlashProve's published deterministic key (`model` commitment `49179085...`). Dropping weight hiding allows anyone with NVIDIA's pinned checkpoint and the deterministic `ultra_ingest.py` shift tables to recompute the exact derived commitment independently, though doing so still takes hours of setup compute on the 1.1 TB model.

## Two verified proofs and an independent three-machine audit

Both proofs in Discussion #71 use the same 8-slot, 1,024-token verifier key (`run/ultra-1k-8.par`, `start_token = 10`):

- Verifier key (`vk`): `fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409`
- Spec digest: `2d20c031c3f822821e561ff1cd8a62a1f555a3eef9d2731bd62fb6af86442da4`
- Tokenizer digest: `24315125453b63788c8ff12abc23d13b3fbd21b6f0dd3f5b72b5fcd821e09cf9`

| Metric | Proof 1: `one-reply` (24 Dec 2026) | Proof 2: `eight-replies` (27 Dec 2026) |
| --- | --- | --- |
| Requests in 8-slot batch | 1 real request + 7 filler slots | 8 real requests (0 filler slots) |
| Prompts | `"What is 2 + 2? Reply with just the digit."` (30 tok in) | 8 cut-off multilingual (EN/JA/PL) question runs (989 to 991 tok each; 7,923 tok in) |
| Proved reply tokens (`limit = 1, temp = 0`) | `"4"` (ID `1052`) | `"omp"`, `"no"`, `" a"`, `"ork"`, `" explain"`, `" the"`, `" "`, `"ください"` (8 tokens) |
| Score | `G = 0, K = 0, E = 0` (`1 exact`) | `G = 0, K = 0, E = 0` on all 8 (`8 exact`) |
| Weight commit key | Secret random PRF key (hides weights) | Published key via `--published` (does not hide weights) |
| `model` commitment | `2c410b667e88b45195588ccba06f43155ea713484acfd74901073ab13fe7ff7f` | `49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a` |
| `safeguards` commitment | `d6a813ca7cbf2819ed62acd2c9b6202368fcdcea641397879982de93e21c2af6` | `4e38a7ae7b9aa01aef9dfd28d1897ba66128be02389044f6caaae10d351c7dc6` |
| Batch proof size (`given/proof`) | 18,435,474 B (18.44 MB / 17.58 MiB) | 18,433,394 B (18.43 MB / 17.58 MiB) |
| `given/proof` SHA-256 | `00a9437ce99aafa991c2f6a3e2a63fa5b97ff7ff4cb37d735e28ceadb8c7243b` | `49915a808d76629d2a17d4f66e4b5e569ce88ce46bc020f0bee4cc1167ca783d` |
| Commitment proofs (`keep/*.proof`) + receipts | 8.23 MB weights + 0.63 MB guard + 1,373 B receipts (27.30 MB total) | 8.23 MB weights + 0.64 MB guard + 60,186 B receipts (27.36 MB total) |
| One-time setup wall time | 13,820.782 s (3h 50m; fresh convert 9,626 s, keep 1,468 s, walk 2,169 s) | 3,726 s (1h 02m; reused pre-converted weights) |
| Prove command wall time (8x H200, incl. load) | 200.673 s (peak RSS 1.19 TB, peak HBM 149.98 GB/card) | 192 s |
| CPU verify wall time (with Lean + proved verifier) | 25.648 s (Machine-B, 64 CPU threads, 2.22 GB peak RSS) | 25 s (Machine-A) |

Both proofs were generated on Machine-A (8x NVIDIA H200, 140.4 GiB HBM3e each with ECC on, driver `580.196.07`, CUDA `13.4`, Intel Xeon Platinum 8568Y+ with 192 cores, 2.01 TiB host RAM, zero swap). On 24 December, the proving command exited `0` and released the proof (`is released: YES: 18435474 bytes`), while the Slurm job wrapper exited `1` because container teardown ran past 45 seconds; a card health test passed immediately afterward with exit `0` (`card-test-after.log`).

Machine-B (CPU-only Intel Xeon Platinum 8568Y+, 64 allocated CPU threads, 736 GiB RAM) verified `one-reply` in 25.648 seconds with exit code `0`, peaking at 2.22 GB RSS. Both the Machine-B check on `one-reply` and the Machine-A check on `eight-replies` ended with the exact line:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)
```

To verify that the verifier key was not forged or mismatched, Machine-C (a separate x86_64-v4 Linux CPU server with 96 threads) derived the verifier key from scratch directly from the three source texts and index seals. Key derivation took 1 hour 57 minutes 14 seconds (`32,757.96 s` user, `5,373.35 s` sys), peaking at 48.2 GB RAM (`48,213,616 KiB`) and 13 GB disk, and reproduced `vk = fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409` byte for byte. Machine-C then verified both `one-reply` and `eight-replies` with Lean against its self-derived key (noting in its verdict line that its fast build was in part unproved) and tested two negative controls on each proof. Mutating a reply failed with exit code `1` (`NO: of the batch the verifier says NO: a path does not lead to its root`, `src/tree_paths.rs:80:9`), and flipping a single proof byte failed with exit code `1` (`NO: of the batch the verifier says NO: a proof of work fails`, `src/steps.rs:60:5`).

We also cross-checked both proofs using `--quick` inside Docker (`python:3.12-slim` + rustup) on an arm64 Mac running completely unmodified Anthropic FlashProve `c0b9013` (`fv 9673b7238af9fd09, road 5f2368218216cfc2, verifier a4b99926fb200736, the listed builds`). Building the image took about 3 minutes and checking each proof took a few seconds: both proofs passed and both negative controls failed with exit code `1`.

## Dissecting overhead: cold-load illusions vs steady-state throughput

On 24 December, three single-shot commands ran on Machine-A: generating the unproved control reply took `120.632 s`, generating the reply to prove took `118.569 s`, and proving it took `200.673 s`. Taking `(118.569 + 200.673) / 120.632` yields 2.65x.

Do not cite 2.65x as proving overhead. All three commands cold-loaded 1.1 TB of BF16 weights from disk. Inside `120.6 s` and `118.6 s`, the actual forward loop ran for 5.3 to 5.4 seconds while ~113 to 115 seconds went to weight loading. Comparing three cold-start commands buries a ~30x to 50x compute gap under disk I/O.

On 27 December, we measured true steady-state throughput on Machine-A using FlashProve's benchmarking protocol: 15 consecutive prover batches after warmup (counting batches 1 to 9, matching FlashProve) against vLLM 0.35.0 BF16 prefill on the same 8x H200 node. The raw logs and `overhead/code/report.py` are in the proof archive so anyone can recompute every ratio from timestamps.

| Workload (Machine-A, 8x H200) | Batch size | Mean batch time (batches 1 to 9) | Total throughput | Per-GPU throughput | Proof size | Slowdown vs measured vLLM BF16 | Traffic-free est. slowdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM 0.35.0 BF16 prefill (`steps = 8192`, plain comm, TP=8, EP on, `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`) | 128 prompts (1,024 tok) | 7.395 s / 131,072 tok (median) | 17,725 tok/s (~21,314 traffic-free est.) | 2,216 tok/s/GPU | none | 1.0x | 1.0x |
| Prover, 112 req/proof (114,688 pos/batch, 1,001 req tok/slot) | 112 req | 207.2 s (206.6 to 207.8 s; batches 1 to 13: 207.1 s) | 541 tok/s | 68 tok/s/GPU | ~28.70 MB | 32.8x | ~39x `[est]` |
| Prover, 8 req/proof (8,192 pos/batch, 1,001 req tok/slot) | 8 req | 22.1 s (21.9 to 22.3 s; batches 1 to 13: 22.1 s) | 363 tok/s | 45 tok/s/GPU | ~18.43 MB | 48.9x | ~59x `[est]` |

At 112 requests per proof, startup pinned weights in 292.7 seconds (`placed after 8.7 s`, `loaded in 85.5 s`, `all is pinned after 292.7 s`), requiring 143.7 GB free HBM per card (leaving 2.0 GB spare) and 1,350 GB host RAM (1,099 GB for weights plus 65 GB pinned working memory). Batching 112 requests instead of 8 amortizes streaming 1.1 TB of BF16 weights per batch, raising proving throughput 1.49x (from 363 to 541 tok/s) while growing proof size from 18.43 MB to 28.70 MB.

The 32.8x ratio is not directly comparable to Anthropic's 12 to 22x BF16 range. Anthropic benchmarked Llama 4 Maverick (400B / 17B active) on H100s against vLLM with FP8 experts, whereas we ran Ultra (550B / 55B active, 3.2x more active compute) on H200s against vLLM in BF16. Machine-A also could not use NVLS (all five initial vLLM runs failed with exit code `1` until `NCCL_NVLS_ENABLE=0` and `disable_custom_all_reduce=True` were set). Removing all inter-card communication time in a rough estimate raises vLLM from 17,725 to ~21,314 tok/s (1.20x), putting the slowdown near ~39x at 112 slots and ~59x at 8 slots.

Two measurement limits also apply to these runs. First, the 30 timed batches (`prove-8.log`, `prove-112.log`) are not included in the proof archive and passed only the prover's own unproved self-check; no 112-request proof has been run through the client verifier yet. Second, each timed request used 501 prompt tokens plus 500 given reply tokens (not generated by Ultra), with 23 of each 1,024-token slot reserved for FlashProve's safeguard question (counting all 1,024 tokens makes the factor 2.2% smaller). Setup, weight loading, reply generation, and client verification all sit outside these steady-state numbers.

## Honest boundaries and how to verify the proofs yourself

These two proofs confirm that Ultra fits and proves on 8x H200 under FlashProve's BF16 IOP, while leaving our full Phase 1 acceptance bar in [docs/SPEC.md](../SPEC.md) unfinished.

Every machine in our audit (Machine-A through Machine-C and the arm64 Mac) belongs to Lucid; nobody outside Lucid has audited the 27-patch fork's widened Lean limits or independently checked either proof. The 8-slot verifier key (`fbb40e66...`) is unlisted, so upstream's Rust-verifier theorem does not cover it. Inside the fork, `readable/Mixed/ScanShape.lean:42` and `FormatWords.lean:41` still assume `heads < 256` (so `readable/check.sh` is expected to fail until adapted), `proved/check.sh` stopped at upstream's unmodified `../SUMS` build list after passing its 428 proof files, `python3 start.py test` has not run yet, and patch `0025` alters the Lean source tag so `tests/lowered.py` refuses upstream's pre-bundled verifier programs.

On the model-evaluation side, both proofs cover single-token outputs at 1K context (`"4"` with 7 filler slots in `one-reply`, and 8 single next-token continuations on cut-off multilingual prompts in `eight-replies`) with FlashProve's no-op safeguard placeholder. Neither meets SPEC S1 (at least 30 real replies in one 112-slot batch), M4 (RFC 0008 corpus calibration and RFC 0013 honest and adversarial score evaluation across NVFP4, FP8, Super-as-Ultra, and fine-tuned servers), or M5 (8K context). Finally, three raw logs from 24 December (`control`, `run`, and `take`) were not preserved; their JSON manifests, exit codes, and timings are in `records/one-reply/`.

### Reassembling the archive from Discussion #71

Because GitHub Discussion attachments cap at 25 MB per file, `nemoflash-ultra-proofs.tar.gz` (71,854,631 bytes) is split into four raw 20 MB chunks wrapped in uncompressed (store-mode) `.zip` files in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71):

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `nemoflash-ultra-proofs.tar.gz.part01.zip` | 20,000,170 | `975cd057ed69c500345912bcad5379e2f80bdbc3bbf373c3e149771955480609` |
| `nemoflash-ultra-proofs.tar.gz.part02.zip` | 20,000,170 | `09d0b98972389ba19821ef737c691e2160682d82f4336ce982dcbd0849239511` |
| `nemoflash-ultra-proofs.tar.gz.part03.zip` | 20,000,170 | `99d26f028c55c308d9967530205b1775fa3602a22e1c2ee0da2515c39b4e7c96` |
| `nemoflash-ultra-proofs.tar.gz.part04.zip` | 11,854,801 | `b7555df47122e7182d28bd4466f4e6194459c3959dd6e401f344b00675d8dc13` |
| Reassembled `nemoflash-ultra-proofs.tar.gz` | 71,854,631 | `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3` |

Put all four `.zip` files in an empty directory, reassemble the tarball, and check all 130 internal hashes (replace `shasum -a 256` with `sha256sum` on Linux):

```sh
set -eu
for z in nemoflash-ultra-proofs.tar.gz.part0*.zip; do
  unzip -o "$z"
done
cat nemoflash-ultra-proofs.tar.gz.part01 \
    nemoflash-ultra-proofs.tar.gz.part02 \
    nemoflash-ultra-proofs.tar.gz.part03 \
    nemoflash-ultra-proofs.tar.gz.part04 \
    > nemoflash-ultra-proofs.tar.gz

echo "769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3  nemoflash-ultra-proofs.tar.gz" \
  | shasum -a 256 -c -
tar -xzf nemoflash-ultra-proofs.tar.gz
cd nemoflash-ultra-proofs
shasum -a 256 -c SHA256SUMS
export PKG="$PWD"
```

### Quick check on unmodified Anthropic FlashProve (`--quick`)

This path needs git and Docker with 8 GB RAM. It builds Anthropic's listed verification binaries without our fork, checks both proofs and both negative controls in minutes, and skips Lean and verifier-key derivation (trusting the verifier key inside `$PKG`):

```sh
(
set -eu
cd "$(mktemp -d)"
git clone https://github.com/anthropics/FlashProve
git -C FlashProve checkout c0b901329435f3060a9b98720529ef1d5575ae69
docker build -f "$PKG/verify/Dockerfile" -t flashprove-check FlashProve
for p in one-reply eight-replies; do
  docker run --rm -v "$PKG:/pkg:ro" flashprove-check \
    python3 -I -B /pkg/verify/recheck.py "/pkg/proofs/$p" /fp /tmp/work --quick
done
echo ALL DONE
)
```

### Full check with Lean and from-scratch key derivation

The full check needs x86-64 Linux, elan, rustup, Python 3.12, g++, ~70 GB disk, ~48 GB RAM, roughly 3 hours for Lean's programs (per FlashProve's `run/README.md` on 46 cores), and ~2 hours on 96 threads for verifier-key derivation. Both merged `main` (`7c14aa0703ba69730c335747597272745ecaacaf`) and the PR #69 commit cited in `START-HERE.md` (`05bde2ffbbd68afd907f733c6804bbf1f74e4cbc`) materialize the exact same fork commit `23533063368f5e9a627ba44c50f2dce65a63660d` and tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`:

```sh
(
set -eu
W=$(mktemp -d); cd "$W"
git clone https://github.com/Lucid-Computing/NemoFlash
cd NemoFlash
git checkout 7c14aa0703ba69730c335747597272745ecaacaf
python3 tools/fork.py materialize "$W/fork"
cd "$W/fork"
test "$(git rev-parse HEAD)" = 23533063368f5e9a627ba44c50f2dce65a63660d
./build.sh fetch
./build.sh road verifier proved
export KL="$W/KL" NEMOFLASH_CARD_BYTES=150108897280 PLANNERS=4
bash run/ultra_build.sh
K="$PKG/proofs/one-reply/key"
./fp digest "$K/model" examples/ultra-bf16.model
./fp digest "$K/constraints" examples/ultra-bf16.constraints
./fp digest "$K/par" run/ultra-1k-8.par
for p in one-reply eight-replies; do
  python3 -I -B "$PKG/verify/recheck.py" "$PKG/proofs/$p" "$W/fork" "$W/work"
done
echo ALL DONE
)
```

To recompute the steady-state overhead report from raw logs with plain Python and no GPU:

```sh
cd "$PKG/overhead" && python3 -I code/report.py \
  vllm-first-five.jsonl,vllm-six-more.jsonl traffic.json \
  8=prove-8.log 112=prove-112.log | diff - report-output.txt && echo SAME
```

## Where verifiable frontier inference goes next

Taking FlashProve to a 550B hybrid state-space MoE model showed that the underlying IOP and Lean verification architecture scale past 400B without modifying the core protocol. Three systems problems sit between these proofs and routine production auditing of frontier open-weights models ([RFC 0017](../../rfcs/0017-beyond-phase-one.md)).

### Open-weights architecture diversity and the integer route

Proving Ultra took 27 patches because FlashProve already had Mamba-2 and Latent MoE operators from Nemotron 3 Super. Other frontier open-weights families (DeepSeek-V3/V4, GLM-5, Qwen3.5/3.8, Kimi K3) rely on MLA, Gated DeltaNet, KDA linear attention, sparse indexers, and native MXFP4/MXFP8 training. Supporting them requires writing new arithmetic functions, CUDA kernels, and Lean evaluation theorems rather than lifting size bounds. For Nemotron 3 Ultra itself, moving from exact BF16 to the calibrated 12-bit integer hybrid route (`int_hybrid`, RFC 0017 Track B) would give an estimated 3 to 4x throughput increase (assuming Super's measured 3.6x ratio of 2,260 versus 627 tok/s/H100 holds at twice the width), at the cost of generalizing `NemF`/`NemBase` in Lean to symbolic widths and completing full activation calibration. Pushing beyond ~1.33T parameters or 8 GPUs hits a deeper protocol ceiling: FlashProve's hiding argument (`spec/SECURITY.md:199`) bounds the evaluation domain at $2^{31}$ points (holding up to 8 cards), and its prover communicates via intra-node CUDA peer access with no multi-node collective transport.

### The Blackwell gap (`sm_100`)

FlashProve builds for Hopper (`sm_90a`) only. Upstream notes that over 100 of its ~1,450 CUDA kernels compile to traps on Blackwell, and that long BF16 proofs depend on undocumented H100 BF16 MMA product-rounding behavior (`upstream:spec/LIMITS.md:125,132`). If Blackwell's MMA instruction rounds BF16 products differently, long BF16 proving is blocked until the reference semantics change. Porting those CUTLASS Sm90 warp-specialized collectives and checking `sm_100` rounding is required for verifiable inference to run on the B200/B300 clusters frontier labs actually deploy. Moving from 141 GB H200s to 192 GB B200s lifts estimated Ultra capacity from 15/7/3/1 (14 planned and measured at 1K in RFC 0009) to 21/10/4/1 slots per card at 1K to 8K context (per `tools/hbm_estimate.py`), though upstream observes that newer cards accelerate serving more than proving, widening the relative slowdown unless proving kernels catch up.

### Disaggregated verifiable inference

Production LLM serving already separates compute-bound prefill from memory-bandwidth-bound decode across distinct GPU pools. Cryptographic proving introduces a third workload with a different hardware envelope again. On Ultra, our 112-slot prover streams 1.1 TB of BF16 weights from host RAM across PCIe/NVLink on every batch, pins 143.7 GB of HBM per GPU and 1,350 GB of host RAM, runs 207-second offline batches at 541 tok/s, and outputs a 28.7 MB proof checked on a CPU in seconds. Co-locating serving and proving on one 2 TB host breaks down immediately: vLLM cannot sleep beside the prover without triggering a full 1.1 TB reload every turn, and serving wants FP8/NVFP4 tensor cores while proving wants high host-memory bandwidth, large per-card HBM capacity, and high-batch finite-field sum-check throughput. Disaggregating latency-critical token generation (on Blackwell FP8/NVFP4 pools) from asynchronous, high-batch proving pools (on high-RAM, high-HBM nodes sized for weight streaming and sum-check arithmetic) decouples user latency from proving time and lets operators price audited inference by sampling rate, batch window, and hardware class.
