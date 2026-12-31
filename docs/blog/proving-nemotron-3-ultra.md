---
title: "Proving NVIDIA Nemotron 3 Ultra (550B-A55B) in native BF16 with FlashProve"
date: 2026-12-28
authors:
  - Lucid Computing
summary: "How we extended Anthropic's FlashProve across 27 patches (plus a one-word --published patch for Proof 2), Lean 4 re-proofs, a two-pass Mamba-2 CUDA kernel, a 1.061 TB host-memory fix, and a shard-reversible 0.27% squared-ReLU rescaling to generate and cross-verify two 60-layer native BF16 validity proofs of Nemotron 3 Ultra on 8x H200."
tags:
  - zero-knowledge
  - flashprove
  - nemotron-3-ultra
  - lean4
  - cuda
  - verifiable-inference
---

# Proving NVIDIA Nemotron 3 Ultra (550B-A55B) in native BF16 with FlashProve

## Abstract

On 24 and 27 December 2026, we generated two end-to-end validity proofs of native BF16 inference on NVIDIA Nemotron 3 Ultra 550B-A55B (549,308,968,960 committed backbone parameters, 560,524,578,816 total stored parameters including the excluded 11.2B multi-token prediction head, and 54,985,076,736 active parameters per token). Both proofs cover all 108 blocks (60 FlashProve layers, embedding to output logits) on a single 8x NVIDIA H200 node by extending Anthropic's FlashProve v0.20.0 (pinned at `c0b901329435f3060a9b98720529ef1d5575ae69`) [1]. Proof 1 (`one-reply`, 24 December, 27-patch fork commit `23533063368f5e9a627ba44c50f2dce65a63660d`) used FlashProve's weight-hiding mode with a secret pseudorandom function (PRF) commit key. Its hiding theorem covers the prover as defined in Lean, not the GPU implementation we ran. Proof 2 (`eight-replies`, 27 December, the same 27 patches plus a one-word allowlist patch `verify/published.patch`) is a public-weight succinct validity proof using `--published`, which gives up weight hiding. FlashProve makes no claim that its hiding theorem protects client texts under this key. Lucid verified each proof with Lean on two machines. Machine-B checked Proof 1, Machine-A checked Proof 2, and Machine-C checked both.

Each 8-slot batch proof is 18.43 to 18.44 MB (27.30 to 27.36 MB with commitment proofs and receipts), achieves an exact score (`G = 0`), and verifies on CPU without weights or GPUs in about 25 seconds once a verifier key and Lean build are on hand. Deriving that verifier key from scratch on a separate Lucid CPU server took 1 hour 57 minutes 14 seconds and 45.98 GiB RAM (49.37 GB). [FlashProve reports](https://github.com/anthropics/FlashProve/blob/c0b901329435f3060a9b98720529ef1d5575ae69/run/README.md#L154) about 3 hours on 46 cores to build Lean's verification programs [up]. Both proofs also pass in seconds under `--quick` on unmodified upstream FlashProve `c0b9013` in Docker on an arm64 Mac, though `--quick` trusts the prover-supplied verifier key inside the bundle and checks only generic interactive oracle proof (IOP) transcript consistency without certifying Ultra's architecture or our fork's widened Lean invariants. The proof archive, selected records, verification scripts and logs for separate timing runs are publicly available in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71) [26] (`nemoflash-ultra-proofs.tar.gz`, 71,854,631 bytes, SHA-256 `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3`).

The comparison below distinguishes the proofs we checked from other teams’ reports. Attestable [2] reports proving all 78 layers of a modified, integer-quantized GLM-5.3 at up to 1M tokens on 8x H200. It compares the variant’s capabilities with those of the original 754B-parameter model and gives no parameter count for the variant. It also reports results for integer-quantized Llama 4 Maverick (400B / 17B active) [web].

Six scope boundaries sit beside this result from the start. First, both published proofs cover single-token greedy outputs (`limit = 1, temp = 0`) at 1K context (`one-reply` proves one real reply plus 7 filler slots; `eight-replies` proves 8 single next-token continuations on cut-off multilingual prompts). Second, the committed weights are a shard-reversible power-of-two rescaling of 336,168 routed expert neurons (0.27%) across three layers because FlashProve's unmodified converter rejects NVIDIA's raw checkpoint; FlashProve's fixed rounding floor and clamp break exact degree-2 homogeneity and were spot-checked on one prompt in `reference/bf16_mixed.py`. Third, tying either weight commitment to NVIDIA's Hugging Face checkpoint rests on our run records, including the private conversion logs in Table 11. The published model commitment has yet to be independently reproduced. Fourth, the 8-slot verifier key (`fbb40e66...`) is unlisted and relies on widened Lean predicates. Fifth, formal and test closure remain incomplete: `readable/` is not yet adapted to 256 heads, `proved/check.sh` halted at upstream's unmodified `../SUMS` build list after passing its 428 proofs, `python3 start.py test` has not run, and every audit machine belonged to Lucid with no outside third-party audit yet. Sixth, the safeguard model is FlashProve's stand-in placeholder, which detects nothing.

Throughout this report, binary IEC units (`KiB`, `MiB`, `GiB`, `TiB`, powers of $2^{10}$) and decimal SI units (`KB`, `MB`, `GB`, `TB`, powers of $10^3$) are stated explicitly alongside exact byte counts and measurement tools (`nvidia-smi`, `cudaMemGetInfo`, `/usr/bin/time -v`, `ru_maxrss`, `st_blocks * 512`). The tag `[est]` marks unmeasured extrapolations from upstream formulas or arithmetic.

## Where 550B-A55B sits in verifiable inference

Claims about cryptographically proved LLMs blur when component microbenchmarks, sampled spot checks, closed-source benchmarks, and hardware enclaves sit side by side. What separates published systems is whether they prove a full forward pass end to end, publish downloadable proofs and open verifiers, operate in native floating point or integer quantization, and rest on cryptographic assumptions or hardware trust.

FlashProve and NemoFlash sit in the line of sum-check and IOP-based verifiable ML systems. Interactive sum-check protocols [3] and layered circuit delegation (GKR) [4] were adapted to neural networks in `zkCNN` for convolutional models [5] and extended to 13B-parameter integer large language models in `zkLLM` [6] (proving LLaMA-2 13B at ~2.5 tok/s batched on an A100). VerInf [7] used a committed integer model via Ligero-style hash-based proofs to prove floating-point inference of Meta Llama 4 Maverick (400B / 17B active) by bounding unexplained output information (14.3 hours and 93.6 GB per 1,000-token pass on a single DGX Spark). Anthropic's FlashProve v0.20.0 [1] brought end-to-end Maverick (400B / 17B) and Nemotron 3 Super (120.7B / 12.2B) proofs to practical throughput on 8x H100 (up to 3,680 tok/s/GPU in 10-bit integer and 852 tok/s/GPU in BF16 for Maverick, with 23 to 24 MB proofs at 1K context and Lean-verified Rust verification). NemoFlash extends that open-source FlashProve stack to 549.3B committed parameters and 55.0B active parameters per token in native BF16.

Table 1 separates the two 8-slot proofs checked by the client verifier from the 8-slot and 112-slot timing runs checked only by the prover.

**Table 1. End-to-end and partial cryptographic inference systems as of 28 December 2026.**

| System | Date | Model & precision | Total / active params | Full end-to-end proof? | Public proof / open source? | Measured proving speed | Proof size & CPU verify |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| **NemoFlash verified proofs** | Dec 24 & 27, 2026 | NVIDIA Nemotron 3 Ultra (BF16, 0.27% rescaled) | **549.3B / 55.0B** (560.5B stored) | Yes, 60 FlashProve layers, 1K, one token per request. One secret key and one `--published` key | Yes, in Discussion #71 | 8x H200, 200.7 s / 192 s per proving command including load | 18.43 to 18.44 MB, ~25 s CPU with Lean on Lucid hosts after key derivation and build |
| **NemoFlash throughput runs** | Dec 27, 2026 | NVIDIA Nemotron 3 Ultra (BF16, 0.27% rescaled) | 549.3B / 55.0B | Prover self-check only, 501 prompt + 500 supplied reply tokens | Timing logs yes. All 30 proof binaries excluded | 8x H200, 363 tok/s (45/GPU, 48.9x) at 8 slots and 541 tok/s (68/GPU, 32.8x) at 112 slots* | ~18.43 / ~28.70 MB, no client verification |
| Anthropic FlashProve v0.20.0 [1] | Dec 17, 2026 | Llama 4 Maverick (10/12-bit int, BF16); Nemotron 3 Super (12-bit int, BF16) | 400B / 17B; 120.7B / 12.2B | Yes (1K to 256K ctx) | Yes (Apache-2.0) | 8x H100 (per GPU): 3,680 tok/s (10-bit), 2,900 tok/s (12-bit hiding), 852 tok/s (BF16 Maverick), 627 tok/s (BF16 Super) | 23 to 24 MB (1K); 0.3 to 0.6 s 1-core |
| VerInf [7] | Jul 23, 2026 | Llama 4 Maverick (int model proving FP inference) | 400B / 17B | Yes (1,000-token pass) | Yes | 1x DGX Spark: ~0.02 tok/s (14.3 hours) | 93.6 GB; 17.7 h (20 cores) |
| Attestable (commercial) [2] | Dec 4, 2026 | Modified GLM-5.3 (int, 78 layers); Llama 4 Maverick (int) | Unreported for the modified model, 400B / 17B for Maverick | Claimed (up to 1M ctx on GLM-5.3; 1K on Maverick) | No (closed-source; no public code, verifier, or proof) | 8x H200: GLM-5.3 131 tok/s/GPU at 64K to 42 at 1M (table; prose ~150 at 128K, ~40 at 1M); Maverick ~1,200 tok/s/GPU (~9,500/node) at 1K | GLM-5.3: ~3.5 MB, ~200 ms 1-thread CPU; Maverick: 2.77 MB, 40 ms |
| FlashProve-Next [8] | Nov/Dec 2026 | Qwen3-30B-A3B-FP8, Qwen3-4B | 30B / 3B | Partial (spot-checked sampled circuit) | Yes (Qwen3-4B proof shipped) | 1x GPU: 50 to 114 s prove stage | 8.39 MB container; 283 to 391 ms |
| ZK-DeepSeek [9] | Nov 2025 | DeepSeek-V3 submodules (o1js/Kimchi) | *(671B / 37B target)* | No (8 isolated components only) | Code/weights; no full proof | CPU: 2,447 to 204,138 s per component (56.7 h for one `24x7168x512` GeMM) | 32 to 36 KB per component |

*Table 1 footnote: NemoFlash steady-state ratios (`32.8x` at 112 slots, `48.9x` at 8 slots) compare BF16 proving against an `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, `disable_custom_all_reduce=True` BF16 vLLM 0.35.0 prefill baseline on Machine-A (see Table 9 for full dispersion and baseline handicaps). Anthropic's 12 to 22x BF16 ratio [1] compares Maverick on H100s against FP8-expert vLLM. Attestable's 4 December 2026 post [2] supersedes its earlier 17 August 2026 benchmark on Google Gemma 4 31B [10].*

Compared with Meta Llama 4 Maverick (400B / 17B active) in VerInf [7] and FlashProve [1], Nemotron 3 Ultra is 1.37x as large by backbone count and 3.2x as large by active count. The ratios are 4.55x and 4.49x for Nemotron 3 Super (120.7B / 12.2B active). Attestable’s 4 December 2026 report [2] claims a longer context (up to 1M tokens) for its modified GLM-5.3. It gives no total or active parameter count for that variant and supplies no public proof artifacts, open verifier binaries, public formal proofs or native BF16 benchmark [web].

Software-only cryptographic proofs sit alongside three non-ZK verifiable-inference paradigms with different cost and trust trade-offs. Hardware Trusted Execution Environments (TEEs) such as NVIDIA Confidential Computing on Hopper/Blackwell, Intel TDX, and AMD's SEV-SNP run large models with under 10% overhead on Hopper GPUs [11] and cover the full serving runtime synchronously, trusting silicon vendors and firmware rather than math. Optimistic ML (`opML`) [12] uses economic stakes, public re-execution, and interactive fraud-proof challenge windows, trading synchronous finality and weight hiding for low steady-state cost. Activation-hash spot checks (`TOPLOC`) [13] verify locality-sensitive hashes of activations across open-weight validator GPUs, tolerating cross-hardware floating-point differences while requiring open weights and validator re-execution.

**Table 2. Operational cost-trust comparison across verifiable-inference paradigms.**

| Paradigm | Trust root | Serving overhead | Finality latency | Runtime & guardrail scope | Cross-GPU float tolerance | Weight hiding vs open-weight attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Hardware TEEs (NVIDIA CC, Intel TDX, AMD's SEV-SNP) [11] | Silicon manufacturer, firmware, physical security | Low (<10% on Hopper [11]) | Synchronous (real time) | Whole runtime, guardrails, and serving stack inside enclave | Exact native GPU execution | Hides weights inside enclave; remote attestation binds binary + loaded weights directly |
| Optimistic ML (`opML`) [12] | Economic bonds + >=1 honest watchdog | Near 1x unchallenged | Delayed (challenge window) | Deterministic re-executed model/runtime | Requires deterministic tie-breaking or fault-proof tolerance | Cannot hide weights from challengers; open attribution is native |
| Activation hashing (`TOPLOC`) [13] | Validator re-execution + statistical LSH | Low on server; validator GPU cost | Asynchronous spot checks | Open-weight forward activations | High (LSH tolerates FP variation across GPU types) | Requires open weights; no cryptographic weight hiding |
| Cryptographic IOP proofs (FlashProve / NemoFlash) [1] | BLAKE2b in ROM + Lean-verified verifier + commitment voucher | High (32.8x to 48.9x vs eager BF16 vLLM here; ~3 to 7x int on H100 [1]) | Asynchronous (batched) | Committed model + committed safeguard circuit only (excludes external API filters) | Strict: bound to defined exact-sums arithmetic (and H100 BF16 MMA for long BF16) | Weight-hiding mode, secret key. Checking the `--published` commitment independently would require about 1.1 TB of weights |

*Table 2 footnote: Hybrid architectures can combine these layers. A provider can run one-time weight commitment (`setup.py`) inside a hardware TEE to attest that NVIDIA's checkpoint produced the secret-PRF commitment hash, while relying on software-only cryptographic proofs for ongoing inference so a later TEE compromise cannot forge execution proofs.*

## What FlashProve actually proves (and leaves out)

FlashProve does not prove that a serving stack ran PyTorch or vLLM bit for bit. It proves a graded score measuring how far a batch of served reply tokens lies from the choices of committed model weights and committed safeguards under FlashProve's defined arithmetic function.

### Public statement, private witness, and proof modes

Formally, each batch proof certifies an NP relation whose public statement consists of the verifier key (`vk`), the cryptographic commitments to model weights and safeguard weights, the tokenizer digest, the batch of prompt token IDs and served reply token IDs, the sampling parameters (seed, temperature, token limit), the claimed 42-grade score tuple `(G, K, E)`, and the 8 revealed safeguard bits per request. Proof 1 (`one-reply`, model commitment `2c410b66...`) used FlashProve’s weight-hiding mode with a secret random PRF key. The private witness holds model and safeguard weights, intermediate activations and encoding randomness. FlashProve’s hiding theorem covers the prover defined in Lean. It does not establish that the GPU implementation hid the weights [up: `upstream:guide/known-limits.md:25`]. Under `--published` (Proof 2, `eight-replies`, model commitment `49179085...`), FlashProve fixes the master PRF key deterministically from a public constant (`seeds.H(9, b"published")`), removing weight hiding so the run becomes a public-weight succinct validity proof where weights, prompts, and replies are all public. Neither mode embeds a checkpoint name inside the proof; attributing a commitment hash to NVIDIA's Hugging Face release requires either trusting a voucher who observed setup or independently recomputing the commitment under `--published`.

### Cryptographic stack and anchored ROM soundness

The proof system is a public-coin IOP [14] compiled into non-interactive proofs via BCS-style Fiat-Shamir [15, 16, 17] with BLAKE2b proof-of-work. Masked sum-checks [3] carry a running claim backward from outputs to inputs, backed by Reed-Solomon proximity tests in the Johnson regime [18] under BLAKE2b Merkle commitments, while the verifier's own sparse linear algebra is delegated to a committed circuit in the Spark/Spartan style [19].

FlashProve's `prime128_binary128` parameter set uses two finite fields. `prime128` is the 128-bit prime field $\mathbb{F}_p$ with $p = 2^{128} - 9 \cdot 2^{32} + 1$ (16-byte elements), used for arithmetic running claims, weight and sheet Reed-Solomon oracles, and sum-checks. `binary128` is the binary extension field $\mathbb{F}_{2^{128}}$ (a quadratic extension of $\mathbb{F}_{2^{64}}$), used for 64-row Reed-Solomon binary roots evaluated at 4 to 5 extension points to fingerprint hashed bit-tables cheaply. To enforce exact BF16 inner products without quantizing weights to integers, Lean bounds every unreduced dyadic integer sum below $2^{272}$ (for example, `MixExpertsTotal.total.size`), and the protocol draws a late random 126-bit prime $q' < 2^{126}$ to check equality modulo $q'$ via batched remainders. Any nonzero integer discrepancy bounded by $2^{272}$ has at most $\lfloor 272 / 125 \rfloor = 2$ distinct 126-bit prime factors, bounding per-check soundness error near $2 / 2^{125}$. Alongside every batch proof (`given/proof`), the verifier must also check two one-time commitment proofs (`keep/weights.proof`, ~8.23 MB, and `keep/safeguard.proof`, ~0.63 MB), which prove that committed model and safeguard elements lie in valid BF16 format sets and tie the active commitment copy's outside-point openings to the master first table.

In the random-oracle model (ROM), upstream's compiled BCS soundness theorem (`spec/SECURITY.md:193`, `README.md:45`) bounds the forging probability of an adversary making $Q$ hash queries by roughly $Q \cdot \varepsilon_{\text{round}} + \varepsilon_{\text{total}} + O(Q^2 / 2^{256})$ (about $Q / 2^{128} + 2^{-119.4}$ per kept request). On our 8-slot key (`run/ultra-1k-8.par`, `security = 128`, `work = 23`), the audit log (`records/key-machine-C.log`) reports worst-round worked error $2^{-129.99}$ (combining field/folding error with per-round proof-of-work, which allows single-round error to drop below $2^{-128}$ over a 128-bit field), total worked error across all 8 programs (`proof`, `ranges`, `guard`, `link`, `guard-link`, and 3 indexes) of $2^{-120.93}$ (verified by `klv keep` at $2^{-121.23}$, within its $2^{-120}$ acceptance ceiling; the 7.07-bit shortfall below the 128-bit parameter target comes from union-bounding across programs and rounds), unworked error $2^{-101.72}$, hiding distance within $2^{-187.0}$ (threshold $2^{-180}$), and `klq` batch-hash confirmation `hashes a batch up to 2^48: YES`.

The aggregate work gain is `19.21` bits (`120.93 - 101.72`), rather than `23.00`, because `work = 23` sets 23 bits of BLAKE2b proof-of-work on batch query openings (`open`, `bitopen`), whereas other rounds carry smaller auto-selected work (10 bits on sum-check rounds, 18 bits on binary-fold rounds, 21 bits on chain/client rounds, and 0 bits on standing fixed-matrix distance errors).

A separate domain constraint ties hiding directly to card count. Although $p - 1 = 2^{32}(2^{96} - 9)$ has 2-adicity $v_2(p - 1) = 32$, FlashProve chooses outside points as $z = 3 r^2$ (`spec/MACHINE.md:56`). Because 3 is a quadratic non-residue mod $p$ and squares cover the multiplicative subgroup of order $n$ whenever $n \le 2^{31}$, outside points are guaranteed to miss the Reed-Solomon evaluation domain only up to $2^{31}$ points (`spec/SECURITY.md:199`). Since card $k$'s row $r$ uses interleaved index $\text{cards} \cdot r + k$, the evaluation domain scales with `cards` and caps hiding proofs at 8 cards.

### Practitioner glossary: scoring, safeguards, rotation, and formal terms

FlashProve expresses reply closeness through a 42-grade score tuple `(G, K, E)` (`spec/ENDS.md:44-51`). Logits, Gumbel sampling noise, and per-token logit gaps are measured in $2^{-10}$-nat units and clipped at `clip = 2816` ($2.75$ nats). For an $m$-token reply, `G` upper-bounds the sum of clipped gaps across 7 levels (`0`, `(m + 128)/256`, ..., `(m + 128)/16` nats, or `"any"`), `K` upper-bounds the count of gaps exceeding $2.75$ nats across 3 levels (`0`, `1 + floor(m / 1024)`, or `"any"`), and `E` $\in \{0, 1\}$ (2 levels) indicates whether generation ended on a stop token with gap below $0.5$ nat ($7 \times 3 \times 2 = 42$ grades). Only at `G = 0, K = 0, E = 0` is every proved token the exact argmax of the committed weights under FlashProve's defined BF16 exact-sums arithmetic (`E = 0` on both of our proofs because generation stopped at `limit = 1` rather than an end-of-sequence token).

GPU serving kernels (PyTorch, vLLM, FlashInfer) round per operation and accumulation tile, whereas FlashProve accumulates exact inner products before applying defined BF16 rounding, squared-ReLU floors ($2^{-20}$ steps below $2^{-13}$) and clamps ($2^{15}$), and a 24-octave Mamba-2 decay cutoff. Identical weights can therefore produce different argmax tokens in vLLM versus FlashProve on close logits, and multi-token stochastic transcripts (`temp > 0`) generally receive non-zero grades (`G > 0`). Every verifier verdict prints that boundary: `state space drops old tokens, and floors and clamps go untold`. Separating honest Ultra traffic from quantized or substituted models (NVFP4, FP8, Super-as-Ultra, or fine-tuned weights) on multi-token non-greedy replies requires calibrating honest pass rates and adversarial detection AUC across 30-reply batches under [RFC 0013](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md), which has not yet run.

Weight-fidelity auditing is also separate from safety-guardrail compliance. Each request reveals 8 safeguard bits (`probe_0`, `unclear`, `reserved`, `pattern_{0,1}_{prompt,output}`, `piece`); `bits: none set` confirms none fired, which gives zero safety assurance here because our runs use FlashProve's stand-in placeholder safeguard (`clear = 3775`, `question = 23`, detects nothing).

The parameter `proofs = 17000` sets an operational rotation ceiling: a single commitment copy (`keep/`) may serve at most 17,000 batch proofs, trials, and ties (`key-machine-C.log` audits `batches a copy 17408, links 7972`) before the provider must generate a fresh copy (`link`) with fresh encoding randomness so opened Reed-Solomon columns never exhaust per-row masking randomness. That counter is enforced by provider operational accounting, not by the verifier.

Because FlashProve's Python planner is unproved with documented faults (`spec/LIMITS.md:93`) and its GPU prover and converters are only tested, Lean 4 [20] formal verification keeps those components out of soundness: `lean/KL` proves the Lean verifier (`klv`) sound in the ROM, and `proved/` proves that the pure-Rust fast verifier (`fv`, translated from Lean via Aeneas and invoked by the client orchestrator `road`) accepts only what Lean's verifier accepts. Upstream's glossary fixes three terms of art. A key is `kept` once Lean's `klv` checks the planner's constraint program and schedules against `KL/Eval*`, removing planner and prover from soundness. Listing goes further: a `listed` key appears in `client/kits.txt`, `run/plans.sums`, and `run/lean.sums` with client code emitted from `readable/`, and upstream claims its Rust-verifier equivalence theorem only for listed keys and builds. Saying a checkpoint `fits` (`FITS` versus `REFUSED`) means only that it passes structural bounds and format checks, not that runtime activations avoid clamps. Our 8-slot Ultra key is `kept` by our fork's Lean build and `unlisted`.

## Why a 550B hybrid Mamba-2 and MoE model breaks upstream limits

NVIDIA Nemotron 3 Ultra (`nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`, revision `77df655d5e9f8362164ed14dd8b48f8bce657498`, OpenMDW-1.1) [21] is the only open-weight model above 400B whose every block kind already exists in FlashProve v0.20.0. Anthropic built `functions/hybrid` for Nemotron 3 Super (120.7B / 12.2B active) [22], covering Mamba-2 state-space layers, NoPE grouped-query attention (GQA), and Latent Mixture-of-Experts (MoE) with non-gated squared-ReLU experts and a sigmoid router with FP32 selection bias. Upstream even cited Nemotron 3 Ultra in `THIRD_PARTY.md:18` as a possible source of 17 constants and the 8-octave scan window bucket. Larger open models such as DeepSeek-V3/V4, Kimi K3, Qwen3.5/3.8, and GLM-5 rely on multi-head latent attention (MLA), Gated DeltaNet, Kimi Delta Attention (KDA), sparse indexers, or native MXFP4, none of which exist in FlashProve.

We chose the BF16 hybrid route (`functions/hybrid`) over FlashProve's faster 12-bit integer route (`functions/super`) because the integer route hard-codes Super's dimensions into Lean variable tops (`lean/KL/NemBase.lean`: `d = 4096`, `latent = 1024`, `head = 16`) and CUDA format headers (`functions/super/format.h`). On the BF16 hybrid route, Ultra uses the exact same block kinds and breaks five size bounds.

**Table 3. Nemotron 3 Super versus Nemotron 3 Ultra against upstream FlashProve v0.20.0 BF16 hybrid limits.**

| Dimension | Nemotron 3 Super (120B-A12B) | Nemotron 3 Ultra (550B-A55B) | Upstream BF16 hybrid limit |
| --- | ---: | ---: | --- |
| Backbone params (committed; MTP excluded) | 120.67B | 549.31B (`1,098.62 GB` raw BF16) | 51 x 26.1B (1.33T) |
| Active params / token | 12.23B | 54.99B | fits |
| Blocks (Mamba-2 / MoE / NoPE Attn) | 88 (40 / 40 / 8) | 108 (48 / 48 / 12) | grouped into FlashProve layers |
| FlashProve layers (mixer + optional half)* | 48 | 60 (36 `ME`, 12 `M`, 12 `*E`) | `<= 48` (Python; Lean allows 96) |
| `d_model` / vocab (untied) | 4,096 / 131,072 | 8,192 / 131,072 | `< 2^14` / `2^17` |
| Attention Q heads / KV heads / `head_dim` | 32 / 2 / 128 (NoPE) | 64 / 2 / 128 (NoPE) | fits |
| Mamba-2 heads x `head_dim` (`d_inner`) | 128 x 64 (8,192) | 256 x 64 (`16,384 = 2^14`) | `heads < 256`; `d_inner < 2^14` (Python, Lean, CUDA) |
| Mamba-2 groups / heads per group | 8 / 16 | 8 / 32 (group-norm width 2,048) | `<= 16` / group (Python, Lean `cards`, `Dsl.sized`, CUDA) |
| Routed experts / top-k / latent | 512 / 22 / 1,024 | 512 / 22 / 2,048 | `<= 1,024` / `<= 32` / `<= 2^11` (edge) |
| Expert hidden / per-card expert rows | 2,688 / 172,032 | 5,120 / 327,680 (64 experts/card) | `<= 2^13` / `<= 2^18` (262,144) (Python, Lean `cards`) |
| Shared expert hidden (`relu2`) | 5,376 | 10,240 | `<= 2^13` (8,192) (Python, Lean) |

*Table 3 footnote: A FlashProve layer pairs one mixer with an optional feed-forward half: `ME` denotes Mamba-2 followed by MoE, `M` denotes standalone Mamba-2, and `*E` denotes NoPE Attention followed by MoE. Ultra's 11,215,609,856-parameter multi-token prediction (`*E`) head is excluded from commitment. Exact parameter counts are computed from NVIDIA's pinned `config.json` via `tools/nemotron_params.py`.*

Routed experts make up 515,396,075,520 parameters, or 93.83% of Ultra's backbone. Split across 8 cards (64 experts per card), routed expert weights occupy 2.68 GB per card per MoE layer, or 128.8 GB per card across 48 MoE layers. They cannot sit in HBM beside activations, so FlashProve streams weights layer by layer from host RAM on every batch. Moving from 8x H100 (80 GB) to 8x H200 (140.40 GiB / 150.75 GB ECC-enabled total per card) keeps Hopper's `sm_90a` instruction set intact so FlashProve's ~1,450 CUTLASS kernels compile unchanged while providing enough per-card HBM for 1K batches (up to 112 slots, 14 per card) and future 8K slots.

Both archived proofs used a fork built from 27 patches across 13 RFCs on upstream `c0b9013` (fork commit `23533063368f5e9a627ba44c50f2dce65a63660d`, tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`). Only the setup for Proof 2 applied the extra one-word `verify/published.patch`. See [fork/README.md](../../fork/README.md) and [docs/SPEC.md](../SPEC.md).

### Widening the five size bounds (B1 to B5) and two-pass CUDA `addStates`

Depth (B1, patch `0008`, [RFC 0007](../../rfcs/0007-depth-beyond-48.md)) was a Python-only guard: Lean already allowed 96 layers, and only `functions/hybrid/takes.py:33` stopped at 48, so we lifted Python's cap to 64.

Mamba-2 width (B2, patches `0009` and `0011`, [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md)) required Lean proof changes and a kernel fix. Ultra's 256 heads of 64 channels place `d_inner` at exactly `2^14 = 16,384` against a strict `< 2^14` bound in Python (`functions/hybrid/scan.py:43`) and Lean (`lean/KL/MixScanRules.lean:22`, `MixScanTop.lean:15`). Our code audit ([research/05-mamba-spike.md](../research/05-mamba-spike.md)) checked `scan*.py`, `scan*.cu`, and `scan*.cuh` for 14-bit channel packing (`WHOLE = 14` bounds B/C state magnitudes, not channels; `seat` already reached top 511 from 193 heads upward; 32-bit `u32` indices in `joinAndGate` and conv stay below $2^{32}$ while per-card tokens stay under $2^{18}$ at 256 heads), confirming that no 14-bit channel sentinel sat behind `< 2^14`. We widened `Scan.ok` to `heads ≤ 256 ∧ members < 256`, relaxed internal lemma `MixScanTop.wide`'s third conjunct from `< 2^14` to `≤ 2^14` (its sole consumer `total.size` already used `.le`), and updated 8 dependent proof files (`MixScanTop`, `MixScanFill`, `MixLine`, `SaysHoused`, and `MemberBf16*`). On the GPU side, an internal soundness review caught a refusal in `functions/hybrid/scan_steps.cu` (`REQUIRE(heads < 256)`), which would have launched 288 threads against `__launch_bounds__(256)`; at 256 heads, the 512 seats fit exactly into one 256-thread block with no padding.

Mamba-2 group size (B3, patches `0010` and `0011`, [RFC 0005](../../rfcs/0005-mamba2-wide-heads.md)) hit a CUDA shared-memory tiling wall in `addStates` (`functions/hybrid/scan_folds.cu:12,56`). Upstream tiles `OWN = 4` members across `TEAMS = 4` warps (`WINDOWS = 3`, `Weighed = 48 B`, `longlong2 = 16 B`) in static shared memory: `keys[16][32]` (`24,576 B`) + `b[32][32]` (`4,096 B`) + `partial[4][4][2][32]` (`16,384 B`) = `45,056 B` (`44.0 KiB`), sitting under Hopper's 48 KiB default static smem limit. Doubling `TEAMS` from 4 to 8 scales `partial[TEAMS][TEAMS][2][32]` quadratically to `65,536 B` (4x larger), plus `keys[32][32]` (`49,152 B`) + `b` (`4,096 B`) = `118,784 B` (`116.0 KiB`) of dynamic smem. On Hopper `sm_90a` (227 KiB usable dynamic smem per SM), $\lfloor 227 / 116 \rfloor = 1$ block/SM, halving occupancy relative to at least 2 blocks/SM at 44 KiB while also doubling the members summed into `i64` limb accumulators without an existing overflow bound. We also rejected splitting 8 groups of 32 into 16 groups of 16 with duplicated B/C rows because FlashProve ties Mamba's gated group-RMSNorm width to `members * 64`, which would alter norm semantics and force rewriting norm theorems.

Instead, patch `0010` runs `addStates` in two 16-member passes serialized on the same CUDA stream (`c.stream`), which guarantees implicit global-memory visibility between passes without cross-CTA barriers. Before the loop, inactive group outputs are zeroed via `memset`; pass 0 (`base == 0`) overwrites `out[idx] = joined(words)`, pass 1 (`base == 16`) adds `joined(words)` modulo the drawn prime $q$ in `Fe`, and out-of-range tail members load zeros into `keys`. Because each pass sums at most 16 members into `i64 sums[OWN][WINDOWS][4]`, the signed-carry invariant (`high >> 64 < 2^32`, far inside `reduceSigned`'s $2^{58}$ ceiling) and `44.0 KiB` static smem stay identical to upstream, and modular addition in `Fe` makes two passes algebraically identical to one 32-member pass. On testing, `tests/ultra_scan.py` (patch `0024`) verified CPU input generation at 256 live heads and two-pass `addStates` ran end to end inside our Lean-verified 8-slot proofs (where all scan claims passed `klv` and `fv`). Standalone differential GPU runs of `tests/scan_calls.py` across `OWN` $\in \{2, 4, 16, 18, 30, 32\}$, `compute-sanitizer` racecheck/memcheck runs, and isolated 1-pass versus 2-pass latency benchmarks have not yet been executed (unrecorded).

Shared expert width (B4, patches `0012` and `0013`, [RFC 0006](../../rfcs/0006-latent-moe-at-ultra-widths.md)) widened `Experts.ok` (`lean/KL/MixExperts.lean:14`) from `shared ≤ 2^13` to `shared ≤ 2^14`. Its sole arithmetic theorem consumer is `MixExpertsTotal.total.size`, which bounds the MoE layer update by $2^{272}$. The latent routed sum dominates at $2^{11} \cdot 2^{128} \cdot 2^{128} = 2^{267}$, while raising `shared` from $2^{13}$ to $2^{14}$ moves the shared-expert summand from $2^{227}$ to $2^{228}$. The resulting sum $2^{267} + 2^{228} < 2^{268} \le 2^{272}$ retains 4 bits of overall headroom against $2^{272}$, while the shared-expert summand itself sits 39 bits below the latent term (44 bits below $2^{272}$), allowing `norm_num` to re-close unchanged. By contrast, `picked ≤ 2^13` sits tight against a $2^{251}$ budget, and Ultra's 5,120 stays within it.

Per-card expert rows (B5, patches `0014` and `0015`, [RFC 0006](../../rfcs/0006-latent-moe-at-ultra-widths.md)) reach 327,680 on Ultra (64 experts per card x 5,120 hidden rows) against the `2^18` (262,144) cap. Our code audit ([research/06-b5-spike.md](../research/06-b5-spike.md)) checked `plan/`, `functions/`, and `prover/`, confirming 64-bit `i64` indexing across `findUnits`, `makeResidues`, and `expertAt`, 32-bit buffer offsets safely below $2^{32}$ ($6.7 \times 10^8$ entries per card), and only non-refusing path-selection thresholds at `2^19` (`gram.cu`, `product.cu`, `sumcheck.cu`, `foldrows.cu`, `varying.cu`). We lifted the Python and non-theorem Lean `cards` checks to `2^19` rows per card (`pool * max <= 2^22`) and added `ULTRA_WIDE`.

### Complete Lean 4 edit inventory and top-level soundness invariance

Across all 27 patches, exactly 6 patches touch `.lean` files (`0009`, `0010`, `0011`, `0012`, `0014`, and `0025`), editing 12 files under `lean/KL/` and 2 files under `proved/FV/`. Table 4 lists every modified Lean definition, lemma, `cards` guard, and checksum binding alongside its theorem-read status and proof polarity.

**Table 4. Complete diff of all `.lean` edits across the 27-patch fork relative to upstream `c0b9013`.**

| Patch | File & line | Symbol | Before (`c0b9013`) | After (fork `2353306`) | Read by soundness theorem? | Proof polarity / effect |
| --- | --- | --- | --- | --- | --- | --- |
| `0009` | `lean/KL/MixScanRules.lean:22` | `Scan.ok` | `... ∧ K.heads < 256` | `... ∧ K.heads ≤ 256 ∧ K.members < 256` | Yes (`DslWalkFloats.limits`) | Precondition widening (admits `heads = 256` iff `groups >= 2`) |
| `0009` | `lean/KL/MixScanTop.lean:15` | `theorem wide` (3rd conjunct) | `K.groups * K.frame.width < 2 ^ 14` | `K.groups * K.frame.width ≤ 2 ^ 14` | Yes (internal helper; `total.size` already used `.le`) | Internal lemma weakening (`8 * 2048 = 2^14`; `total.size` unchanged) |
| `0009` | 8 proof files (`MixScanTop`, `MixScanFill`, `MixLine`, `SaysHoused`, `MemberBf16*`) | Proof projections | Projected 4th conjunct `K.heads < 256` | Project 5th conjunct `K.members < 256` | Proof terms only | No theorem statement change |
| `0010` | `lean/KL/DslWalkFloats.lean:109` | `cards` check (B3) | `S.heads ≤ 16 * S.groups` | `S.heads ≤ 32 * S.groups` | No (`Walk.lean:34`: "No theorem reads it.") | Non-theorem `kld check` / `cards` guard widening |
| `0011` | `lean/KL/DslMember.lean:66` | `Dsl.sized` | `n "heads" ≤ 16 * n "groups"` | `n "heads" ≤ (if scheme = .bf16 then 32 else 16) * n "groups"` | Yes (`Model.concrete` / class membership) | Class-membership predicate widening for `bf16` classes only |
| `0012` | `lean/KL/MixExperts.lean:14` | `Experts.ok` | `E.shared ≤ 2 ^ 13` | `E.shared ≤ 2 ^ 14` | Yes (`MixExpertsTotal.total.size`) | Precondition widening (re-closed by `norm_num`) |
| `0014` | `lean/KL/DslWalkFloats.lean:110` | `cards` check (B5) | `S.pool / 8 * S.picked ≤ 2 ^ 18` | `S.pool / 8 * S.picked ≤ 2 ^ 19` | No (`Walk.lean:34`: "No theorem reads it.") | Non-theorem `kld check` / `cards` guard widening |
| `0025` | `proved/FV/Exe/Lower.lean:16`, `Sources.lean:4` | `FV.Note.{mark,twinMark}`, `FV.sources` | Upstream KL checksums & source hash | Fork KL checksums & source hash | Build-binding `rfl` marks | `FV.lower`, `FV.lowerTwin`, `FV.lowerJudge` checksums byte-identical |

*Table 4 footnote: Zero files in `lean/Library/`, `lean/KL/Final*.lean`, `lean/KL/Keyed*.lean`, `lean/KL/Arch*.lean`, `lean/KL/Request*.lean`, `lean/KL/Eval*.lean`, or `lean-spec/` were modified.*

Every top-level soundness theorem statement in `lean/KL/FinalTop.lean` (`isPreprocessingArgument`, `soundOnDigests`, `key_carriesItsSpec`, and variants), `lean/Library/Face/Final/BareCompiled.lean` (`compilerSoundWithoutCredit`), and `lean-spec/` (`flashProveBindsAndIsSound`, `exactScoreGivesModelOutput`, `iopMatchesSpec`) is byte-for-byte identical to upstream `c0b9013`, and all three lowering functions (`FV.lower`, `FV.lowerTwin`, `FV.lowerJudge`) retain identical checksums. Semantically, because `klv keep` checks a key against the widened `Scan.ok`, `Experts.ok`, and `Dsl.sized`, those unchanged top-level theorems now cover keys in Ultra's wider parameter domain.

On 22 December 2026, we ran `lean/tools/check.sh` from scratch on two separate Linux x86-64 machines (jobs `14049` on commit `c1f0619` and `14267` on commit `8910397`, taking 64 and 65 minutes):

```text
check.sh: passed: text, build, axioms, replay of 3428 files, built from nothing, on Lean (version 4.33.1, x86_64-unknown-linux-gnu, commit 819816b2e0a3bf405af45ae5c7af2491d8f5bee6, Release); sum 61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55; 64 min
```

Both builds produced the exact same sum across 3,428 files and 121,409 theorems (upstream `c0b9013` held 121,410), with zero `sorry` and only Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Patch `0027` touches nothing under `lean/`, so this sum matches the fork tree behind both proofs.

Two companion formal suites remain incomplete. First, `readable/` is a separate human-readable Lean formalization used by `emit` to certify listed keys without running `klv keep` on schedules; two files (`readable/Mixed/ScanShape.lean:42` and `FormatWords.lean:41`) still assume the old 4-conjunct `Scan.ok` (`heads < 256`), so `readable/check.sh` is expected to fail until adapted. Because our 8-slot key is unlisted and kept directly by `klv keep`, `readable/` does not participate in checking either proof. Second, `proved/check.sh` (job `14124`) passed all 428 proof files, axiom checks, replay, and unit tests before stopping at `FAILED: builds: not all are in ../SUMS` (upstream's unmodified build list); its trailing steps and `python3 start.py test` have not yet run on the fork.

**Table 5. Complete 27+1 patch inventory and trusted computing base (TCB) impact.**

| Patches | Series / RFC | Summary | Subsystem | TCB / soundness impact |
| --- | --- | --- | --- | --- |
| `0001` to `0002` | S1 / RFC 0002 | `NEMOFLASH.md` series index and fork CI lint/workflows | Docs / CI | None |
| `0003` to `0007` | S2 / RFC 0004 | NemotronH `layers_block_type` normalizer, `nemotron-ultra.model`, `setup.py --pinned`, stub-safetensors tests | Config / setup | None (adds operator pin guard) |
| `0008` | S3 / RFC 0007 | B1: hybrid depth cap 48 to 64 in `takes.py` | Python planner | None (Lean already allowed 96) |
| `0009` to `0011` | S4 / RFC 0005 | B2/B3: `Scan.ok` / `MixScanTop.wide` / 8 proofs, two-pass `addStates`, `scan_steps.cu`, `Dsl.sized` (`<= 32` bf16), `cards` | Lean `KL/` + CUDA + Python | **TCB (`0009`, `0011`)**: widens `Scan.ok` and `Dsl.sized`; re-proved (`cards` not theorem-read) |
| `0012` to `0015` | S5 / RFC 0006 | B4/B5: `Experts.ok` (`shared <= 2^14`), `2^19` expert rows/card (`cards` + Python), `ULTRA_WIDE` shape | Lean `KL/` + Python | **TCB (`0012`)**: widens `Experts.ok`; re-proved (`cards` not theorem-read) |
| `0016` to `0019` | S6 / RFC 0009 | Card-aware H200 memory rooms (`NEMOFLASH_CARD_BYTES`), H200 launch acceptance, `kept_gib` past $2^{34}$ | Planner / prover / setup | None (memory/disk placement) |
| `0020` | S7 / RFC 0008 | `run/setup.py --gains FILE` custom gain loader | Setup / converter | None |
| `0021` | S8 / RFC 0012 | 8 GiB/card KV cache cap for Ultra in vLLM writer | Writer | None |
| `0022` to `0023` | S9 / RFC 0010 | `ultra-bf16` 1K/8K texts and full-width `tests/unseen/ultra` | Spec texts / tests | None |
| `0024` | S10 / RFC 0014 | `tests/ultra_scan.py` CPU scan input test at 256 live heads | Tests | None |
| `0025` | S11 / RFC 0011 | Bind `proved/FV` lowerer marks (`FV.Note.{mark,twinMark}`, `FV.sources`) to fork `KL` | Proved lowerer | **TCB binding**: binds `fv` program lowering to fork Lean; `FV.lower*` unchanged |
| `0026` | S12 / RFC 0018 | `run/ultra_ingest.py` reversible 0.27% rescaling + 8-slot `run/ultra-1k-8.par` | Ingest / params | **Member identity change** (0.27% rescaled weights); zero protocol/Lean change |
| `0027` | S13 / RFC 0019 | `run/ultra_files.py` (`--ultra-files`) materializing 949 direct BF16 views | Provider layout | None (identical weight bits; provider completeness only) |
| `+1` (`verify/published.patch`) | 27 Dec (proof bundle) | Adds `"--published"` to `run/ultra_files.py:202` allowlist (outside PR #69) | Setup flag | **Drops weight hiding** for `eight-replies`; zero verifier/proof-check change |

*To reproduce Table 5, check out NemoFlash [`7edea68`](https://github.com/Lucid-Computing/NemoFlash/tree/7edea68fb7ae092c4d25ed5c42e3917a63711c1e/fork/patches) before running `python3 tools/fork.py materialize DIR`. The command replays the patches in that checkout. A later queue can produce a different fork commit.*

### The 1.061 TB host-memory trap (`--ultra-files`, RFC 0019, patch `0027`)

After the Lean suite and CUDA kernels compiled, Ultra still failed to launch on Machine-A (2,011.09 GiB / 2,159.39 GB physical RAM; 1,984.00 GiB cgroup limit). FlashProve's default setup writes 714 transposed expert binaries (`1,040,442,245,072 B`) and symlinks the original 232-shard checkpoint directory (`1,121,078,233,729 B`) so the prover can map the remaining 949 direct BF16 views (`60,309,569,536 B` across 58 shards) from source shards. Before proving starts, FlashProve's OS page-cache walker (`run/cache.py:41,68`, walking with `followlinks=True`) sums `st_blocks * 512` across every reachable file and refuses launch if the total exceeds available host memory. Walking both trees summed to `2,161,749,893,120 B` (`2,013.29 GiB` / `2.162 TB`), overflowing our host before any prover buffer was allocated.

Patch `0027` ([RFC 0019](../../rfcs/0019-ultra-weight-files.md), `--ultra-files`) materializes those 949 direct BF16 views as regular files beside the 714 transposed binaries and removes the checkpoint symlink. The resulting cache walk (`job 17438`, `natdense-17438/cache-fresh.json`) totals exactly `1,670` files occupying `1,100,981,129,216 B` (`1,025.37 GiB` / `1.101 TB`) allocated, saving `1,060,768,763,904 B` (`987.92 GiB` / `1.061 TB`). Those 1,670 files reconcile cleanly: 714 transposed binaries (`1,040,442,245,072 B`) + 949 direct BF16 views (`60,309,569,536 B`) = 1,663 binaries (`1,100,751,814,608 B` logical), plus 1 layout descriptor (`weights/private.json`, `525,883 B`; `1,100,754,100,224 B` 4 KiB-rounded across 1,664 regular files), plus 6 verifier circuit tape files reached via `weights/tape` and `weights/tapes` symlinks (`227,028,992 B` allocated; exact individual tape filenames are unrecorded outside the private run archive).

To verify byte equivalence, `run/ultra_files.py` hashes all 949 materialized files, 714 converted binaries, and 3 text files against independent raw-shard ranges (`job 17438` on 128-CPU tmpfs: `--ahead --ultra-files` fresh took `36 min 41.91 s`, resume `3 min 6.06 s`, and two independent payload audits `5 min 59.25 s` and `5 min 58.49 s`; on Machine-A NVMe during Proof 1 full setup, the full `== weights` conversion and audit stage took `9,626 s`). A direct commitment-hash comparison against the default linked layout could not run on Machine-A because the 2.162 TB linked tree exceeds host RAM.

## The real blocker: three expert layers and an impossible exponent constraint

With all five size bounds widened, Lean passing, and host memory under budget, FlashProve's unmodified weight converter (`functions/hybrid/experts_frame.py:53-68`) immediately stopped on NVIDIA's pinned BF16 checkpoint:

```text
layer0/rest/latent_gain: floor or clamp would change this model
```

Inside `experts_frame.py`, FlashProve selects one layer-wide binary gain exponent $e \in [-24, 24]$ for each MoE layer's routed experts. For checkpoint block $b$, let $g_{\text{norm}} \in \mathbb{R}^{8192}$ be the layer RMSNorm weight, $W_{\text{fc1}} \in \mathbb{R}^{2048 \times 8192}$ be `fc1_latent_proj.weight`, and $U_e \in \mathbb{R}^{5120 \times 2048}$ and $D_e \in \mathbb{R}^{2048 \times 5120}$ be expert $e$'s up- and down-projection matrices ($e \in \{0, \dots, 511\}$). Evaluated in FP64, the converter defines the layer input scale and per-neuron effective norms:

$$\text{scale} = \sqrt{\frac{1}{2048} \sum_{r=0}^{2047} \left\| W_{\text{fc1}}[r,:] \odot g_{\text{norm}} \right\|_2^2}, \qquad s_{e,j} = \text{scale} \cdot \| U_e[j,:] \|_2, \qquad d_{e,j} = \| D_e[:,j] \|_2$$

With $\text{reach} = 1.01 \sqrt{2048 \times 8192} = 4136.96$ and per-neuron weight terms $\text{terms}_{e,j} = s_{e,j}^2 d_{e,j}$, the converter picks $e_{\text{def}} = \operatorname{clamp}(\operatorname{frexp}(\max_{e,j} s_{e,j}).\text{exponent}, -24, 24)$ (using `frexp` convention $x = m \cdot 2^k$, $0.5 \le |m| < 1$) and enforces two opposing inequalities:

$$\max_{e,j} s_{e,j} \cdot \text{reach} < 2^e \cdot 2^{15}, \qquad \text{faint} = \max_e \sum_{j:\; s_{e,j} < 2^e / 2^{11}} \text{terms}_{e,j} \;\le\; \frac{\text{usual}}{2^{12}}$$

where $\text{usual}$ is the 25th percentile across the 512 experts of the sum of the bottom $15/16$ (4,800 of 5,120) sorted neuron terms. The first inequality prevents squared-ReLU clamp saturation at $2^{15}$ and pushes $e$ upward; the second limits rounding-floor loss below $2^{-13}$ (in $2^{-20}$ steps) and pushes $e$ downward, because raising $e$ can only add nonnegative terms to $\text{faint}$ while $\text{usual}$ stays fixed.

In 45 of Ultra's 48 MoE layers, a valid exponent exists. In three early expert layers (checkpoint blocks 1, 3, and 5; FlashProve frame layers 0, 1, and 2), the interval of valid exponents is empty ([RFC 0018](../../rfcs/0018-reversible-ultra-ingest.md)).

**Table 6. Converter exponent conflict and squared-ReLU rescaling schedule for blocks 1, 3, and 5.**

| Block | Frame layer | Original $e_{\text{def}}$ | Lowest clamp-safe $e$ | Faint total there | Max allowed ($\text{usual} / 2^{12}$) | Target & post-rescaling $e_{\text{new}}$* | $q$ range (`-2q` range) | Shifted pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 0 | -7 | -10 | `1.23617e-16` | `1.91977e-27` | `-23` (`e_new = -23`) | `{-16,-12,-8,-4,0}` (`[0,+32]`) | 7,570 |
| 3 | 1 | -4 | -7 | `5.60334e-14` | `1.16927e-24` | `-20` (`e_new = -20`) | `{-16,-12,-8,-4,0}` (`[0,+32]`) | 72,094 |
| 5 | 2 | -3 | -6 | `1.56427e-12` | `5.25936e-15` | `-11` (`e_new = -11`) | `{-8,-4,0}` (`[0,+16]`) | 256,504 |

*Table 6 footnote: `e_new == target` is verified directly by exact `<i2` byte assertions in `run/ultra_ingest.py:249-253` on `weights/layer{0,1,2}/rest/latent_gain` (`gain / 2^target`). Total shifted pairs = 336,168 of 125,829,120 routed expert neurons (0.27%).*

In block 1, any exponent below `-10` violates the clamp bound, while at `-10` the faint total already exceeds the allowed ceiling by 11 orders of magnitude (`1.23617e-16` versus `1.91977e-27`). Passing a custom gain via `--gains` cannot solve an empty interval. We could weaken FlashProve's converter rule or widen the squared-ReLU floor and clamp in Lean and CUDA, changing the proved arithmetic itself, or we could exploit an exact mathematical symmetry of the model.

### Squared-ReLU gauge invariance (RFC 0018, patch `0026`)

Ultra's routed experts use a non-gated squared-ReLU MLP in the 2,048-wide latent space. Each expert neuron $j$ with incoming row $U_j \in \mathbb{R}^{2048}$ and paired outgoing column $D_j \in \mathbb{R}^{2048}$ computes:

$$f_j(x) = \max(U_j \cdot x,\, 0)^2 \, D_j$$

Because $\text{ReLU}^2(z) = \max(z, 0)^2$ is positively homogeneous of degree 2 ($\max(cz, 0)^2 = c^2 \max(z, 0)^2$ for $c > 0$), scaling $U_j \mapsto 2^q U_j$ and $D_j \mapsto 2^{-2q} D_j$ for any integer $q \in \mathbb{Z}$ cancels identically in real arithmetic:

$$\max\big((2^q U_j) \cdot x,\, 0\big)^2 \cdot (2^{-2q} D_j) = 2^{2q} \max(U_j \cdot x,\, 0)^2 \cdot 2^{-2q} D_j = \max(U_j \cdot x,\, 0)^2 \, D_j$$

Plain ReLU weight equalization (Nagel et al., 2019 [23]) pairs $c$ on $U_j$ with $c^{-1}$ on $D_j$; squared ReLU doubles the outgoing exponent to $c^{-2}$. Gated activations such as SwiGLU or GeGLU lack this exact cancellation because the sigmoid or GELU gate is not homogeneous. Restricting $c = 2^q$ to pure powers of two preserves every 7-bit BF16 mantissa untouched in normal floating-point range, shifting only the 8-bit exponent field.

In `run/ultra_ingest.py` (patch `0026`), normal neurons stay untouched and outlier neurons in blocks 1, 3, and 5 receive a non-positive multiple-of-4 exponent shift:

$$q = \min\!\left(0,\; 4 \left\lfloor \frac{\text{target} - \operatorname{frexp}(s_{e,j}).\text{exponent}}{4} \right\rfloor\right)$$

with $q = 0$ for $s_{e,j} = 0$. Targets `(-23, -20, -11)` were selected empirically in CPU experiment `job 12249` (not in the public archive) and confirmed across all 96 gain checks in `job 12344`. Neither `rfcs/0018` nor patch `0026` records an analytical optimization objective for those targets or for stride 4 beyond the code comment `"Only decrease magnitudes. Use multiples of four binary exponents."`; in practice, `target - old` is an exact multiple of 4 in all three blocks (`-16`, `-16`, `-8`), capping `|-2q| <= 32` while landing $\operatorname{frexp}(\max \tilde{s}).\text{exponent}$ exactly on `target`.

### Non-homogeneous FlashProve semantics, reversibility, and empirical checks

Real and unclamped-BF16 homogeneity does **not** guarantee identical execution under FlashProve's fixed-floor and fixed-clamp operator $\Phi_e(z)$, which rounds sums below $2^{-13}$ in $2^{-20}$ steps and clamps at $2^{15}$ after scaling by $2^{-e}$. Lowering the layer gain from $e_{\text{def}}$ to $e_{\text{new}}$ (by 16 octaves in blocks 1 and 3, and 8 octaves in block 5) changes the operator asymmetrically across neurons:

- For an unshifted neuron ($q = 0$), the effective floor drops by $2^{e_{\text{new}} - e_{\text{def}}}$ (improving low-magnitude resolution by 8 to 16 octaves), while the effective clamp threshold also drops from $2^{e_{\text{def}} + 15}$ to $2^{e_{\text{new}} + 15}$, so an outlier activation on an unshifted neuron clamps earlier than it would have under $e_{\text{def}}$.
- For a shifted neuron ($q < 0$), $2^q U_j \cdot x$ enters $\Phi_{e_{\text{new}}}$ scaled by $2^{q - e_{\text{new}}}$, shifting its effective floor and clamp by $e_{\text{new}} - q$ (between $e_{\text{new}}$ and $e_{\text{def}}$). Any floor quantization residual $\delta$ inside $\Phi$ (up to $2^{-20}$ in squared scaled units) is multiplied by $2^{-2q}$ (up to $2^{32}$ at $q = -16$) via $2^{-2q} D_j$, counterbalanced by the layer output factor $2^{2 e_{\text{new}}}$, so net residual scales as $2^{2(e_{\text{new}} - q)} \delta \le 2^{2 e_{\text{def}}} \delta$.
- On BF16 dynamic range, normal BF16 magnitudes bottom out at $2^{-126}$, so shifting $U_j$ down by $q = -16$ stays normal without mantissa loss only for weights with $|U_{j,k}| \ge 2^{-110}$ (and subnormal-exact only down to $2^{-117}$ when trailing mantissa bits are zero). Exact extremal post-rescaling exponents (`min |2^q U_j|`, `max |2^{-2q} D_j|`) were not logged (unrecorded), though `rescale()` asserts `torch.isfinite(result).all() and torch.equal(result.double(), scaled)` and bit-identical inverse recovery on every single element.

We therefore restrict "bit-exact" and "reversible" strictly to stored-weight shard round-trip and unclamped BF16 arithmetic, backed by three checks. First, across Ultra's 125,829,120 routed expert neurons, the schedule rewrites 336,168 pairs (0.27%), or `1,376,944,128` BF16 words across 15 of the 232 safetensors shards (`74,790,087,896 B`, `69.65 GiB`), symlinking the other 217 shards unmodified. Although `rescale()` preserves `+0.0` and `-0.0` bit-for-bit (unit-tested in `tests/ultra_ingest.py`), `rewrite()` asserts on this specific NVIDIA release that every element in all 336,168 shifted pairs changed (`before.view(int16) != after.view(int16)`), proving empirically that zero exact-zero weights existed among the 1.377B rescaled words. Applying inverse shifts $(-q, +2q)$ in memory (`natconvert-14102`) reproduced NVIDIA's published Hugging Face SHA-256 checksums on all 15 shards, headers included (source 232-file manifest SHA-256: `ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8`; derived manifest SHA-256: `d3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847`).

Second, stock `Filler.fill()` and the unmodified `experts_frame.py` check run with zero edits and pass all 96 gain checks across all 108 blocks (`job 12344`).

Third, empirical output checks have clear, narrow coverage today. In a separate unclamped PyTorch BF16 evaluator (BF16 products with an FP32 residual stream between blocks across all 108 blocks, `job 17935`), original and derived checkpoints produced 0 bit differences across 4,097 prompts x 131,072 vocabulary = 537,001,984 next-token logits. That check does not exercise FlashProve's $\Phi$ operator, 4,096 of its 4,097 prompts came from 12 synthetic templates spanning only 20 distinct argmax tokens, and the fraction of the 336,168 shifted neurons positively activated ($U_j \cdot x > 0$) during that sweep is unrecorded. In FlashProve's own Python reference (`reference/bf16_mixed.py`, `job 12344`), we checked only 1 prompt (the 30-token `one-reply` prompt) against original weights forced through the refused exponent: all 131,072 final logits matched with 0 differences, while inside block 1, 1,385,209 of 3,379,200 (40.99%) squared values differed before rounding (all below the rounding floor, 0 after rounding). Reference diffs for blocks 3 and 5, as well as `bf16_mixed.py` checks across `eight-replies` and a diverse multilingual corpus, remain unrecorded and sit under [RFC 0008](../../rfcs/0008-numerics-calibration.md).

### Commitment attribution under `--published` and `ultra_ingest.py` in the audit TCB

The conversion starts from a derived checkpoint (`d3fd8314...`) that differs from NVIDIA’s release in 15 shards. The commitment binds the converted weights. Recreating Proof 1’s `2c410b66...` commitment would require its secret PRF key. For Proof 2 (`eight-replies`), the archived `verify/published.patch` adds `--published` to the setup allowlist. That selects a known weight key, so another operator with the same converted files and prover key should obtain `49179085...`.

The client verdict alone does not distinguish the two modes. To check the second commitment, review `run/ultra_ingest.py` and the shift schedule for 336,168 neurons. Then follow the [Tier 3 operator procedure](#independently-check-the-eight-reply-weight-commitment-tier-3). Budget about 2 TiB of host RAM and over 3,216 GiB for the site alone, plus input and derived files, keys and working space. Independent reproduction remains outstanding. The safeguard commitment (`4e38a7ae...`) uses a fresh secret key and is expected to differ.

## Two verified proofs and internal cross-host replay

Both proofs in Discussion #71 share the same unlisted 8-slot, 1,024-token verifier key (`run/ultra-1k-8.par`, `start_token = 10`, an unused token ID in Ultra's chat template):

- Verifier key (`vk`): `fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409`
- Spec digest: `2d20c031c3f822821e561ff1cd8a62a1f555a3eef9d2731bd62fb6af86442da4`
- Tokenizer digest: `24315125453b63788c8ff12abc23d13b3fbd21b6f0dd3f5b72b5fcd821e09cf9`

All four machines below (Machine-A, Machine-B, Machine-C, and an arm64 Mac) are operated by Lucid; this constitutes internal cross-host replay across distinct hardware and software builds, not an independent third-party audit.

**Table 7. Side-by-side record of the two published 8-slot Nemotron 3 Ultra proofs.**

| Metric | Proof 1: `one-reply` (24 Dec 2026) | Proof 2: `eight-replies` (27 Dec 2026) |
| --- | --- | --- |
| Fork code | 27-patch fork (`23533063...`, tree `2c5cfee5...`) | Same 27-patch fork + `verify/published.patch` (1 word in `ultra_files.py:202`) |
| Proof mode & weight key | Weight-hiding mode, secret key | Public-weight succinct validity (`--published`; does not hide weights) |
| Requests in 8-slot batch | 1 real request + 7 filler slots | 8 real requests (0 filler slots) |
| Prompts | `"What is 2 + 2? Reply with just the digit."` (30 tok in) | 8 cut-off multilingual (EN/JA/PL) question runs (989 to 991 tok each; 7,923 tok in) |
| Proved reply tokens (`limit = 1, temp = 0`) | `"4"` (ID `1052`) | `"omp"`, `"no"`, `" a"`, `"ork"`, `" explain"`, `" the"`, `" "`, `"ください"` (8 tokens) |
| Score & safeguard bits | `G = 0, K = 0, E = 0` (`1 exact`); `bits: none set` | `G = 0, K = 0, E = 0` on all 8 (`8 exact`); `bits: none set` |
| `model` commitment | `2c410b667e88b45195588ccba06f43155ea713484acfd74901073ab13fe7ff7f` | `49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a` |
| `safeguards` commitment | `d6a813ca7cbf2819ed62acd2c9b6202368fcdcea641397879982de93e21c2af6` | `4e38a7ae7b9aa01aef9dfd28d1897ba66128be02389044f6caaae10d351c7dc6` |
| Batch proof (`given/proof`) & SHA-256 | `18,435,474 B` (`17.58 MiB` / `18.44 MB`); `00a9437ce99aafa991c2f6a3e2a63fa5b97ff7ff4cb37d735e28ceadb8c7243b` | `18,433,394 B` (`17.58 MiB` / `18.43 MB`); `49915a808d76629d2a17d4f66e4b5e569ce88ce46bc020f0bee4cc1167ca783d` |
| Commitment proofs + receipts (`given/` total) | `8,226,626 B` weights + `634,474 B` guard + `1,373 B` receipts (`27,300,323 B` / `27.30 MB`) | `8,226,402 B` weights + `635,978 B` guard + `60,186 B` receipts (`27,358,336 B` / `27.36 MB`) |
| One-time setup wall time* | `13,820.782 s` (3 h 50 m; fresh conversion + audit) | `3,726 s` (1 h 02 m; reused pre-converted weights) |
| Prove wall time (Machine-A 8x H200, incl. load) | `200.673 s` process (`203.1 s` op wall) | `192 s` |
| Prove peak host RSS / peak HBM (`nvidia-smi`) | `1,112.25 GiB` (`1,194.27 GB`) / `139.68 GiB` (`149.98 GB`)/card | unrecorded (no sampler in `ask-write-prove-verify.log`) |
| CPU verify wall time, host, threads, peak RSS | Machine-B (`without fast/`): `25.648 s` process (`28.0 s` op), 64 CPUs, `2.07 GiB` (`2.22 GB`) RSS | Machine-A (`without fast/`): `25 s`; RSS & thread count unrecorded |
| Machine-C cross-host Lean verify (27 Dec) | `23 s` combined for both proofs + 4 negative controls (`17:29:35Z` to `17:29:58Z`, `with fast/`); per-proof time & verify RSS unrecorded | (included in same `23 s` combined run) |

*Table 7 footnote: Proof 1 setup (`13,820.782 s`) reconciles as `9,626 s` (`weights`) + `1,468 s` (`keep`) + `2,169 s` (`walked`) = `13,263 s`, plus `414 s` of other critical-path logged stages (`unchecked 282 s`, `first 91 s`, `kit 20 s`, `text 8 s`, `index 8 s`, `programs 3 s`, `checked 2 s`) and `~144 s` of pre-step `--pinned` 232-shard SHA-256 and `ultra_files.admit()` checks (`served 327 s` overlapped concurrently in a background thread). Proof 2 setup (`3,726 s`) = `320 s` pre-step `--pinned`/`resume` checks + `3,407 s` critical-path stages (`keep 1,103`, `index 8`, `unchecked 244`, `kit 20`, `first 123`, `walked 1,908`, `checked 1`).*

**CPU accounting correction.** [measured] For the CPU check in `JOB-2`, `records/one-reply/verify.json` reports a 28.0 s operation and 192 host CPUs. `operator-client.json` records 64 allocated CPUs. [est] Using the allocation gives `28.0 × 64 / 3600 ≈ 0.498` allocated CPU-hours, compared with the archived 1.493. This estimate uses wall time, not measured CPU utilization. It leaves the original record and the 25.648 s verifier process time in `verify.timing.json` unchanged.

### Reconciling H200 HBM figures and Machine-B versus Machine-C builds

Both proofs ran on Machine-A (8x NVIDIA H200 with ECC on, driver `580.196.07`, CUDA `13.4`, Intel Xeon Platinum 8568Y+ with 192 host cores, `2,011.09 GiB` / `2,159.39 GB` physical RAM, `1,984.00 GiB` cgroup limit, zero swap). On 24 December, the proving command exited `0` and released the proof (`is released: YES: 18435474 bytes`), while the Slurm job wrapper exited `1` because container teardown exceeded 45 seconds; a follow-up card health test passed immediately afterward with exit `0` (`card-test-after.log`, clearing `148.2 GB`/card).

All five H200 HBM figures across this report reconcile to the single byte. NVIDIA's `"141 GB"` label is a marketing rounding of `140.40 GiB` (`143,771 MiB` = `150,754,820,096 B` reported by `nvidia-smi memory.total` with ECC on). Subtracting `616 MiB` (`645,922,816 B`) of driver/ECC reservation leaves `NEMOFLASH_CARD_BYTES = 139.80 GiB` (`143,155 MiB` = `150,108,897,280 B`). During unfitted 8-slot Proof 1, `nvidia-smi memory.used` peaked at `139.68 GiB` (`143,028 MiB` = `149,975,728,128 B` = `149.98 GB`, 99.91% of usable HBM) because the prover's arena allocator (`--room 143.4 GB`) plus CUDA context and pinners claimed the available card room. By contrast, the 112-slot `143.7 GB` (`143,745,310,703 B` = `133.87 GiB`) figure reported in Section 6 is `run/long/fit.py:249-256`'s pre-launch `cudaMemGetInfo` free-HBM requirement (`arena 135.54 + outside 4.77 + pinners 0.74 + unseen/limbs 0.70 + spare 2.00 GB`), which excludes CUDA context (`550 MB`) and the `616 MiB` driver reserve rather than measuring live `memory.used`.

Machine-B (CPU-only Intel Xeon Platinum 8568Y+, 64 allocated CPUs, `736.00 GiB` RAM) verified `one-reply` in `25.648 s` (`2.07 GiB` / `2.22 GB` peak RSS, exit `0`). Both Machine-B on `one-reply` and Machine-A on `eight-replies` printed:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)
```

Machine-C (a separate Lucid x86_64-v4 Linux CPU server, 96 threads) derived the verifier key from scratch directly from the three source texts and index seals in `1 h 57 m 14 s` (`7,034 s` wall; `32,757.96 s` user, `5,373.35 s` sys), peaking at `48,213,616 KiB` = `45.98 GiB` (`49.37 GB`) RAM via `/usr/bin/time -v` and `13 GB` disk (`13 MiB` verifier key), reproducing `vk = fbb40e66...` byte for byte. Machine-C then verified both `one-reply` and `eight-replies` with Lean in `23 s` combined (including all four negative controls) and printed:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, its fast build in part unproved, tokens, seed and limit as given, one by one)
```

Why Machine-C printed `"its fast build in part unproved"` while Machine-B did not comes down to one build switch (`proved/build.sh`). Machine-A and Machine-B built `fv` with `proved/build.sh plain` (`fv 48b5b6c94f97508a`, `without fast/`), compiling only the Aeneas-translated pure-Rust core (`src/*.rs`, `-F unsafe-code`). Machine-C ran `proved/build.sh native` on AVX-512 (`fv fd3b8dd731156c43`, `with fast/`), substituting three unproved performance files (`fast/simd.rs`, `fast/simd_clmul.rs`, `fast/par.rs`) into `src/`, which causes `client/src/road/proved.rs:67` to append that caveat (`lean/GAPS.md:25`: *"its fast builds' vectors, threads and heap are trusted"*). Machine-C also printed `"tokens, seed and limit as given"` because `recheck.py` read externally supplied request files from the bundle rather than local client `ask` state.

At runtime under `--kept --lean needed`, unproved Python `check.py` invokes unproved Rust `road`, which runs **both** `fv` (Rust verifier) **and** compiled Lean 4 `klv` (`klv pair`) on every proof and enforces score agreement (`spec/ENDS.md:73`). Table 8 maps the exact TCB across all four verification modes.

**Table 8. Per-mode verification TCB matrix.**

| Verification mode | Binaries executed | Key provenance | What is verified cryptographically | Residual TCB beyond Lean 4 & BLAKE2b ROM |
| --- | --- | --- | --- | --- |
| `--quick` (arm64 Mac Docker, unmodified `c0b9013`) | `road` + unproved `verifier/` (`thin`) only (skips `klv` and `fv`) | Trusted from `$PKG/proofs/*/key` | Generic IOP transcript well-formedness against the bundle's untrusted `vk` only | Prover-supplied `vk`, circuit-to-Ultra correspondence, B1 to B5 Lean invariants, `verifier/`, `road`, voucher |
| Machine-B (`one-reply`, `without fast/`) | `check.py` + `road` + `fv` (pure Aeneas `src/*.rs`) + compiled Lean `klv` | Kept key built by our fork (`klv keep`) | Batch & commit proofs checked by both `fv` and `klv` against kept Ultra schedule | Fork Lean edits (unaudited outside Lucid), `check.py`/`road`, unlisted key outside upstream `proved/` theorem, voucher |
| Machine-C (both proofs, `with fast/`) | `check.py` + `road` + `fv` (`fast/{simd,simd_clmul,par}.rs`) + compiled Lean `klv` | Derived from scratch on Machine-C (`1 h 57 m`, `45.98 GiB`) | Same as Machine-B, plus from-scratch `vk` reproduction from source texts + index seals | Fork Lean edits, `fast/` SIMD/threading files in `fv` (though `klv` still cross-checks), `check.py`/`road`, voucher |
| Hardened full-repro script (Section 7) | `lean/tools/check.sh` + `check.py` + `road` + `fv` (`plain`) + `klv` | Derived from scratch after replaying all 3,428 Lean files | Full Lean replay + from-scratch `vk` + `klv` + `fv` across both proof keys | Auditor's inspection of `git diff c0b9013..HEAD -- lean/ examples/`, `check.py`/`road`, voucher (or `--published` recomputation + `ultra_ingest.py` audit) |

*Table 8 footnote: Passing `--quick` on unmodified Anthropic `c0b9013` listed builds (`fv 9673b7238af9fd09, road 5f2368218216cfc2, verifier a4b99926fb200736`) takes ~3 min to build and seconds to run, and rejected both negative controls with exit code 1, without certifying Ultra's architecture or B1 to B5 Lean invariants.*

Machine-C ran two negative controls on both proofs: mutating a reply token failed with exit code `1` (`NO: of the batch the verifier says NO: a path does not lead to its root`, `src/tree_paths.rs:80:9`), and flipping a single proof byte failed with exit code `1` (`NO: of the batch the verifier says NO: a proof of work fails`, `src/steps.rs:60:5`). Both controls test outer Merkle-path and proof-of-work envelope checks; deeper negative controls testing verifier-key mismatch, commitment mismatch, and tampered witness values inside widened B2 to B5 layers have not yet been run.

## Dissecting overhead: cold-load illusions vs steady-state throughput

On 24 December, Machine-A took `120.632 s` to generate the unproved control reply, `118.569 s` to generate the reply to prove and `200.673 s` to prove it. The ratio `(118.569 + 200.673) / 120.632` is `2.646x` for these cold commands. Each loaded the weights from disk. The control and writer spent 5.3 to 5.4 seconds generating the reply and about 113 to 115 seconds on everything else, which includes loading weights and the safeguard's own pass. This ratio cannot isolate the cost of proving. The separate throughput comparison below uses supplied tokens and excludes loading.

On 27 December, we measured steady-state throughput on Machine-A using FlashProve's benchmarking protocol (`overhead/code/report.py`, fully recomputable from archived logs). For the unproved baseline, we swept 11 vLLM 0.35.0 [24] BF16 prefill runs (`vllm-first-five.jsonl` and `vllm-six-more.jsonl`; 8 succeeded, 3 ran out of memory at `steps = 12288` and `16384`). A separate startup attempt with NVLS enabled failed in all five configurations (`vllm-failed-start.jsonl`). Those failures are outside the 11-run sweep. Each valid run executed 1 warmup round plus 3 timed rounds of `128 prompts x 1,024 tokens = 131,072 tokens`. Across the 8 valid runs, median throughput spanned `10,371.05 tok/s` (`steps = 10240`) to `17,724.73 tok/s` (Run 6: `steps = 8192`, `safe = True`, plain communication, TP=8, EP on, `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, `disable_custom_all_reduce=True`; 3 timed rounds `7.3812 s`, `7.3949 s`, `7.4131 s`, median `17,724.73`, IQR `38.23`, mean `17,721.09`, SD `38.36`).

For the prover, we ran, at each size, 15 consecutive full batches (`0..14`) plus 1 closing drain trial (`batch 15`, excluded because opened columns lag by one batch) at 8 slots (`8,008` request tokens/batch) and 112 slots (`112,112` request tokens/batch), with `1,001` request tokens per 1,024-token slot (`501` prompt + `500` given non-Ultra reply tokens; `23` safeguard question tokens excluded). Matching upstream FlashProve's `RESULTS.md` protocol, `report.py` confirms weight pinning finishes before batch 1 (`all is pinned after 292.7 s` at 112 slots, immediately after batch 0), averages batches `1..9`, and cross-checks batches `1..13`. Table 9 reports matched summary statistics (`mean ± SD` and `median [IQR]`) for `1..9` and all `0..14`. Across these windows the sample standard deviation divided by the mean is below 0.8%. The ratios `mean/mean` (`32.75x`, `48.87x`), `median/median` (`32.73x`, `48.86x`), and `report.py`'s mixed `median(vLLM) / mean(prover 1..9)` (`32.75x -> 32.8x`, `48.88x -> 48.9x`) agree within `0.06x`.

To estimate how much Machine-A's disabled NVLS slowed vLLM, `overhead/code/traffic.py` re-ran vLLM Run 6 with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL` across 393,216 tokens, counted every `(kind, byte_size)` NCCL collective identically across all 8 ranks (dominated by 4,905 `AllReduce` calls of 134,217,728 B at `709.64 µs` idle median, plus 436 at 16.8 MB, 218 at 117.4 MB, 109 at 100.7 MB, and 52 `AllGather` calls), microbenchmarked each size on 8 idle GPUs (40 runs, median of last 30), summed `3.7359 s` (`t_comm = 9.5009 µs/tok`), and subtracted 100% of communication time:

$$R_{\text{traffic-free}} = \left(\frac{1}{17724.73} - 9.5009 \times 10^{-6}\right)^{-1} = 21,314.01\text{ tok/s} \quad (1.2025\times)$$

This yields rough traffic-free slowdown estimates of `39.38x` (~`39x`) at 112 slots and `58.78x` (~`59x`) at 8 slots. As `traffic.py` notes, subtracting 100% of idle collective latency is an approximation rather than a physical NVLS bound, because real execution can overlap collectives with compute.

**Table 9. Matched steady-state throughput and slowdown statistics on Machine-A (8x H200).**

| Workload & batch window | `n` | Mean time ± SD (s) | Median time `[IQR]` (s) | Mean rate (tok/s; /GPU) | Proof size min / max (B) | Slowdown (`mean/mean` ; `med/med`) | Traffic-free `[est]` |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| vLLM 0.35.0 BF16 prefill (Run 6, `steps = 8192`, eager, NVLS off)* | 3 rounds | `7.3964 ± 0.0160` | `7.3949 [0.0160]` | `17,721.1` (`2,215.1`) | none | `1.0x` | `1.0x` (`21,314 tok/s`) |
| Prover 112-slot, batches `1..9` (`report.py`)** | 9 | `207.16 ± 0.43` | `207.02 [0.69]` | `541.17` (`67.65`) | `28,688,690` / `28,706,866` | `32.75x` ; `32.73x` (`32.8x`) | ~`39x` |
| Prover 112-slot, all batches `0..14`** | 15 | `207.15 ± 0.37` | `207.16 [0.60]` | `541.22` (`67.65`) | `28,688,690` / `28,706,866` | `32.74x` ; `32.75x` | ~`39x` |
| Prover 8-slot, batches `1..9` (`report.py`)** | 9 | `22.08 ± 0.16` | `22.08 [0.24]` | `362.60` (`45.32`) | `18,425,554` / `18,436,226` | `48.87x` ; `48.86x` (`48.9x`) | ~`59x` |
| Prover 8-slot, all batches `0..14`** | 15 | `22.07 ± 0.15` | `22.05 [0.25]` | `362.91` (`45.36`) | `18,422,034` / `18,438,354` | `48.83x` ; `48.80x` | ~`59x` |

*Table 9 footnote: (*) vLLM ran with `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, and `disable_custom_all_reduce=True` (no CUDA-graph or healthy-NVLS ablation ran on Machine-A), biasing measured ratios downward relative to healthy BF16 or FP8/NVFP4 serving. (**) Prover runs used 501 prompt + 500 given non-Ultra reply tokens (1,001 req tokens/slot; counting all 1,024 tokens incl. 23 safeguard tokens reduces ratios by 2.2%); closing drain batch 15 (`28.69 s` 8-slot, `213.84 s` 112-slot) is excluded. Timing logs (`prove-8.log`, `prove-112.log`, `fit-112.json`, `traffic.json`, `vllm-*.jsonl`) are archived in `$PKG/overhead/`, whereas the 30 batch proof binaries are excluded and passed only the prover's unproved self-check; no 112-slot proof has been checked by the client verifier.*

At 112 requests per proof, startup took `292.7 s` (`placed after 8.7 s`, `loaded in 85.5 s`, `all is pinned after 292.7 s`). The `1,350 GB` (`1,349,910,530,768 B`) host-RAM requirement in `fit-112.json` and `prover/long/needs.cpp:17,72-75` reconciles to the exact byte: `weights` (`1,098,989,389,776 B` = `1,098.99 GB`) + `pinned` working buffers (`64,940,000,000 B` = `64.94 GB`) + `own` unpinned process RSS (`24,919,867,392 B` = `24.92 GB`) + `RESERVE` (`150 GiB` = `161,061,273,600 B` = `161.06 GB` kept free by `park.cu` whenever `1.5 * pinned > 100 GB`) = `1,349.91 GB`. Batching 112 requests instead of 8 amortizes streaming 1.1 TB of BF16 weights per batch, lifting throughput 1.49x (363 to 541 tok/s) while growing proof size from 18.43 MB to 28.70 MB.

Three benchmark limits apply beyond the eager/NVLS-off vLLM baseline and unverified 112-slot self-checks. First, `32.8x` is not directly comparable to Anthropic's `12 to 22x` BF16 range [1], which benchmarked Llama 4 Maverick (400B / 17B active) on H100s against FP8-expert vLLM. Second, whether natural Ultra-generated replies shift MoE expert-routing skew and prover batch latency relative to synthetic `501 + 500` inputs has not been measured (though FlashProve's padded batch circuit bounds worst-case routing shape). Third, one-time setup, model loading, reply generation, and client verification all sit outside these steady-state numbers.

## Threat model, honest boundaries, stakeholder costs, and verification workflow

### Consolidated threat model and multi-tenant privacy

We inherit FlashProve's malicious-provider threat model: a provider may substitute a smaller, quantized, or fine-tuned model, skip layers, alter outputs, or selectively run honest weights only on audited requests, while bounded to polynomial queries ($Q$) to BLAKE2b in the ROM.

```text
[NVIDIA HF Checkpoint 77df655d (232 shards, 1.121 TB)]
        |  (Audit TCB for --published attribution)
        v
[run/ultra_ingest.py: 0.27% ReLU^2 rescaling -> 15 rewritten shards, d3fd8314]
        |
        v
[run/setup.py --ultra-files: Weight-hiding mode, secret key OR --published (public-weight)]
        |--> keep/{weights,safeguard}.proof + commitment hash
        v
[8x H200 GPU Prover (UNTRUSTED for soundness) -> given/proof (18.4 MB)]
        |
        +--> Tier 1 (--quick): laptop Docker, unmodified c0b9013 thin verifier
        |      (trusts bundle vk + voucher; generic IOP check only)
        +--> Tier 2 (Full Lean): lean/tools/check.sh + from-scratch vk + klv + fv
        |      (eliminates prover/planner/vk trust; still trusts voucher for weights)
        +--> Tier 3 (--published attribution): 1.1 TB download + ultra_ingest.py
               + 8x H200 setup to recompute 49179085... (could replace voucher trust after a match)
```

For multi-tenant deployments using 112-request batches, FlashProve's Merkle receipt structure lets an individual user verify their own prompt-reply receipt against the batch root without seeing other tenants' prompts. However, asynchronous proving requires retaining prompt and reply transcripts until a batch closes (~207 s at 112 slots), creating friction with strict zero-data-retention, HIPAA, or GDPR policies, and post-hoc proof verification detects cheating after tokens are already served rather than preventing bad replies inline.

### Three-tier verifier cost-trust cliff

Describing verification purely as a 25-second weight-free CPU check obscures the sharp cost cliff between amortized per-proof checking and trustless setup or attribution. Table 10 separates the three verifier tiers and states the voucher assumptions required for lightweight users.

**Table 10. Stakeholder cost-trust tiers for verifying NemoFlash proofs.**

| Tier & stakeholder | One-time hardware & compute | Amortized per-proof check | Eliminated trust | Residual trust assumptions |
| --- | --- | --- | --- | --- |
| Tier 1: Lightweight end user (`--quick`) | Laptop, 8 GB RAM, ~3 min Docker build | Seconds on CPU | Malformed IOP transcript under given `vk` | Trusts publisher/prover for `vk`, Lean soundness, circuit identity, and weight voucher |
| Tier 2: Formal-methods / key auditor | x86-64 Linux, 46 to 96 threads, `45.98 GiB` RAM, ~70 GB disk; FlashProve reports ~3 h on 46 cores for the Lean build [up: `upstream:run/README.md:154`]. Our `vk` derivation took `1 h 57 m` on 96 threads | ~25 s CPU (`2.07 GiB` RSS, `klv` + `fv`) | GPU prover, Python planner, prover-supplied `vk` | Trusts own inspection of 6 Lean patches (`git diff c0b9013`) + trusted voucher for model identity |
| Tier 3, published model commitment | Tier 2 plus 1.121 TB input, 8x H200, about 2 TiB RAM and over 3,216 GiB for the site alone. Fresh reproduction time unknown | Reuses Tier 2 | Could replace the operator’s weight attribution for Proof 2 after a match | Requires independent setup, conversion review and the fork review in Tier 2 |

*Table 10 footnote: End users without 8x H200 nodes or 96-core servers rely on institutional vouchers (for example, an open registry or TEE-attested commitment log) to publish verified `vk` and `model` commitment digests, making lightweight assurance comparable in trust structure to a committee-attested commitment registry paired with software-only inference proofs.*

### Archive and job provenance manifest

Table 11 maps every job ID and log file referenced in this report to its location inside `nemoflash-ultra-proofs.tar.gz` or our private run archive (`START-HERE.md` anonymizes raw Slurm job IDs to `JOB-1..9`).

**Table 11. Provenance manifest for all cited runs, logs, and missing 24 December files.**

| Job ID / artifact | Run description | Location in `nemoflash-ultra-proofs.tar.gz` |
| --- | --- | --- |
| `job 21101` (`JOB-1`) | 24 Dec Proof 1 setup, control, run, prove on Machine-A | `records/one-reply/{setup,prove}.{log,json,timing.json}`, `{control,run}.{json,timing.json}`, `report.json`, `proofs/one-reply/` |
| `JOB-2` | 24 Dec Proof 1 `take` + CPU verify on Machine-B | `records/one-reply/verify.{log,json,timing.json}`, `take.{json,timing.json}` |
| `control`, `run`, `take` raw logs (24 Dec) | Raw stdout logs from 24 Dec Proof 1 writer/take steps | Not preserved (excluded; JSON manifests, exit codes, and timings are in `records/one-reply/`) |
| `job 21950` (`JOB-4`) | Post-Proof-1 GPU card health check (`148.2 GB`/card cleared) | `records/one-reply/card-test-after.log` |
| `job 19762` (`JOB-9`) & `job 21949` | 23 Dec Machine-C `vk` derivation + 24 & 27 Dec Lean rechecks | `records/key-machine-C.log`, `records/one-reply/recheck-machine-C.log`, `records/recheck-both-machine-C.log` |
| 27 Dec `eight-replies` run | Proof 2 `--published` setup + prove + verify on Machine-A | `records/eight-replies/{setup,ask-write-prove-verify}.log`, `proofs/eight-replies/` |
| 27 Dec overhead runs | 8-slot & 112-slot prover logs + 11 vLLM runs + `traffic.json` | `overhead/{prove-8,prove-112}.log`, `fit-112.json`, `traffic.json`, `vllm-*.jsonl`, `report-output.txt`, `code/` |
| 27 Dec arm64 `--quick` check | Unmodified upstream `c0b9013` Docker check on arm64 Mac | `records/quick-check-arm64.log`, `verify/{Dockerfile,recheck.py,published.patch}` |
| `job 14049`, `job 14267`, `job 14124` | 22 Dec `lean/tools/check.sh` (64 & 65 min) and `proved/check.sh` | Private run archive only (summarized in [fork/README.md](../../fork/README.md)) |
| `job 12249`, `12344`, `natconvert-14102`, `17935`, `17438` | Rescaling search, 96-gain & `bf16_mixed.py` replay, full derivation, 4,097-prompt PyTorch check, `--ultra-files` tmpfs walk | Private run archive only (summarized in [RFC 0018](../../rfcs/0018-reversible-ultra-ingest.md) and [RFC 0019](../../rfcs/0019-ultra-weight-files.md)) |

### Reassembling and verifying from Discussion #71

The [archive thread in Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71#discussioncomment-20834057) holds the four parts. Open its replies to find parts 2–4. The first three chunks each contain 20,000,000 bytes. The last contains 11,854,631 bytes. Each ZIP adds 170 bytes.

**Table 12. Split proof archive files and SHA-256 digests in Discussion #71.**

| File | Exact bytes | SHA-256 |
| --- | ---: | --- |
| `nemoflash-ultra-proofs.tar.gz.part01.zip` | 20,000,170 | `975cd057ed69c500345912bcad5379e2f80bdbc3bbf373c3e149771955480609` |
| `nemoflash-ultra-proofs.tar.gz.part02.zip` | 20,000,170 | `09d0b98972389ba19821ef737c691e2160682d82f4336ce982dcbd0849239511` |
| `nemoflash-ultra-proofs.tar.gz.part03.zip` | 20,000,170 | `99d26f028c55c308d9967530205b1775fa3602a22e1c2ee0da2515c39b4e7c96` |
| `nemoflash-ultra-proofs.tar.gz.part04.zip` | 11,854,801 | `b7555df47122e7182d28bd4466f4e6194459c3959dd6e401f344b00675d8dc13` |
| Reassembled `nemoflash-ultra-proofs.tar.gz` | 71,854,631 | `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3` |

Save the four downloads in an empty directory. Run this there with `unzip` and `tar` installed. The loop also accepts raw parts if your browser has already extracted them. Continue in the same shell only if the archive and all 130 files pass. Confirm the archive hash against a trusted copy of Table 12 before running any code from it.

```sh reassemble-archive
export PKG="$PWD/nemoflash-ultra-proofs"
(
set -eu
archive=nemoflash-ultra-proofs.tar.gz
test ! -e "$PKG" && test ! -e "$archive" || { echo "Use a fresh directory" >&2; exit 1; }
for n in 01 02 03 04; do
  part="$archive.part$n"
  if test -f "$part.zip"; then
    unzip -p "$part.zip" "$part"
  else
    cat "$part"
  fi
done > "$archive"
verify_sha256() {
  if command -v sha256sum >/dev/null; then sha256sum -c "$1"; else shasum -a 256 -c "$1"; fi
}
echo "769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3  $archive" | verify_sha256 -
tar -xzf "$archive"
cd "$PKG"
verify_sha256 SHA256SUMS
)
```

### Quick check on unmodified Anthropic FlashProve (`--quick`, Tier 1)

The quick check uses Git and Docker with 8 GB of RAM. It trusts the bundle’s verifier key and checks generic IOP consistency with Anthropic’s unchanged binaries. It skips Lean and the proved verifier. We ran this path on an arm64 Mac. The Dockerfile fetches `python:3.12-slim` and Rust tooling over the network. For a reproducible build, pin those dependencies too.

```sh quick-check
(
set -eu
unset CDPATH
PKG=$(cd "$PKG" && pwd -P)
cd "$PKG"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
W=$(mktemp -d)
cd "$W"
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

Look for two `RECHECKED WITHOUT LEAN, ON THE KEY FROM THE BUNDLE` lines and a final `ALL DONE`. The quick check alone does not establish that the key describes Ultra.

### Full check with Lean and from-scratch key derivation

Use an ordinary account on x86-64 Linux. The NemoFlash repository is public. Install Git, Python 3.12 with `venv` and pip, `g++` 13, `make`, `xz`, `rustup` and `elan`. Set `TMPDIR` to an absolute, executable path with about 70 GB free. Allow memory above the 45.98 GiB peak measured on Machine-C. FlashProve reports about three hours on 46 cores to build Lean’s tools [up: `upstream:run/README.md:154`]. We took about two hours on 96 threads to derive the verifier key. These are one-time costs.

The commands below supersede the full-check snippets in the frozen `START-HERE.md` and Discussion #71. NemoFlash `7edea68` and PR #69’s `05bde2f` both produce the same 27-patch fork. Review the printed changes to the Lean and model sources. The check compares a complete model, constraints and parameter set for each proof against the fork’s eight-slot, 1,024-token configuration. `examples/ultra-bf16.par` is for 112 slots and must fail this comparison.

`run/ultra_build.sh` requires a clean checkout. It calls `run/lean.py`, which fetches the Mathlib cache and runs the full `lean/tools/check.sh` replay internally. Running that replay separately here would leave `lean/.lake/build` behind and stop the build. The early `sum` call reads source files only. The toolchain pin in `lean/lean-toolchain` selects Lean 4.33.1 (commit `819816b2e0a3bf405af45ae5c7af2491d8f5bee6`).

```sh full-lean-check
(
set -eu
unset CDPATH
test "$(id -u)" -ne 0 || { echo "Run as an ordinary user" >&2; exit 1; }
PKG=$(cd "$PKG" && pwd -P)
(cd "$PKG" && sha256sum -c SHA256SUMS)
W=$(mktemp -d)
cd "$W"
W=$(pwd -P)
echo "Work directory: $W"
git clone https://github.com/Lucid-Computing/NemoFlash
cd NemoFlash
git checkout 7edea68fb7ae092c4d25ed5c42e3917a63711c1e
unset GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL  # they would change the fork's commit ID
python3 tools/fork.py materialize "$W/fork"
cd "$W/fork"
test "$(git rev-parse HEAD)" = 23533063368f5e9a627ba44c50f2dce65a63660d
test "$(git rev-parse 'HEAD^{tree}')" = 2c5cfee58cfa3f1f63b626e98c81454be6913895
git --no-pager diff c0b901329435f3060a9b98720529ef1d5575ae69..HEAD -- lean/ proved/FV/ examples/ultra-bf16.model examples/ultra-bf16.constraints run/ultra-1k-8.par
test "$(bash lean/tools/check.sh sum)" = 61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55

python3 -m venv "$W/venv"
export PATH="$W/venv/bin:$PATH"
grep '^numpy==' requirements.txt > "$W/numpy.txt"
python3 -m pip install --only-binary=:all: --require-hashes -r "$W/numpy.txt"

./fp digest examples/ultra-bf16.model examples/ultra-bf16.constraints run/ultra-1k-8.par > "$W/expected.digest"
test -s "$W/expected.digest"
for p in one-reply eight-replies; do
  K="$PKG/proofs/$p/key"
  ./fp digest "$K/model" "$K/constraints" "$K/par" > "$W/$p.digest"
  cmp "$W/expected.digest" "$W/$p.digest"
  echo "$p source digests match"
done

ELAN_TOOLCHAIN=$(cat lean/lean-toolchain)
export ELAN_TOOLCHAIN
lean --version
./build.sh fetch
sh proved/build.sh plain
./build.sh road verifier proved
FV_VERSION=$(proved/out/fv --version)
echo "$FV_VERSION" | grep -F 'without fast/'
export KL="$W/KL" NEMOFLASH_CARD_BYTES=150108897280 PLANNERS=4
# run/lean.py runs the full Lean replay inside this build.
bash run/ultra_build.sh
for p in one-reply eight-replies; do
  python3 -I -B "$PKG/verify/recheck.py" "$PKG/proofs/$p" "$W/fork" "$W/work"
done
echo ALL DONE
)
```

The two `source digests match` lines establish source agreement only. The first `recheck.py` call derives the verifier key in a new directory. The second uses that key. For **each** bundle require `PASSED` with Lean and the proved verifier, two refusals (changed reply and changed proof byte), and `RECHECKED with Lean`. The last line must be `ALL DONE`. This build uses `fv` without `fast/`. The archived Machine-C transcript used a different build and an already derived key. Neither check identifies NVIDIA’s weights from a commitment alone.

### Independently check the eight-reply weight commitment (Tier 3)

**Operator procedure, still untested end to end by an independent team.** This is separate from verifying both proofs. Only the eight-reply run used the published weight key. Its model commitment should be reproducible with the same converted files and prover key. The safeguard still uses a secret key. The one-reply weight commitment also uses a secret key.

Use your own fresh provider checkout of the same 27-patch fork and your own build of Tier 2’s tools. Keep the verifier checkout unchanged. Review the archived `verify/published.patch`, which adds one setup flag to the allowlist. The first block below applies it once. These steps assume an operator has already met the requirements in the fork’s `run/README.md` and `guide/provider.md` and [RFC 0019](../../rfcs/0019-ultra-weight-files.md), including CUDA 13.4, CUTLASS 4.5, the GPU prover build (`make -j CUTLASS=/path/to/cutlass build/prove`), the writer, Python 3.12 with PyTorch 2.9.1 and NumPy 2.3.5, eight H200s, about 2 TiB of host RAM and swap disabled. The verifier’s NumPy-only environment is insufficient.

Start at the provider fork root. Set all paths explicitly. Tier 2 runs in a subshell.

- `PKG` is the checked archive, `REPO` is the pinned NemoFlash checkout, and `KL` holds the provider’s own Lean tools.
- `ORIGINAL` contains the NVIDIA checkpoint at `77df655d5e9f8362164ed14dd8b48f8bce657498`. Use fresh destinations for `DERIVED`, `KEYS` and `SITE`. Budget over 3,216 GiB of free space for the site alone, plus input files, the derived checkpoint, keys and working space. The 1 h 02 m setup reused converted weights. The 3 h 50 m setup included conversion for a different, secret-key run. Neither times a fresh independent reproduction.
- Keep `SITE` on private, encrypted, sync-capable storage without backups or snapshots. Put `MARKS` on a separate disk and `OFFHOST_LOG` on an independently protected off-host filesystem. Follow the provider’s state and restart rules. Never copy or restore private state.
- Before the first setup of a new site, create its own empty log as the service account in a directory no other account can change. Run `(umask 077; set -C; : > "$OFFHOST_LOG")` once. Never replace, truncate or recreate an existing site’s log [up: `upstream:run/README.md:60`].

```sh provider-setup
(
set -eu
umask 077
test -f "$OFFHOST_LOG"
test -r "$OFFHOST_LOG"
test -w "$OFFHOST_LOG"
export KL NEMOFLASH_CARD_BYTES=150108897280 PLANNERS=4
test -x "$KL/klv"
test -x build/prove
test "$(git rev-parse HEAD)" = 23533063368f5e9a627ba44c50f2dce65a63660d
test "$(sha256sum < "$PKG/verify/published.patch" | cut -d' ' -f1)" = 8736eb79cb0fb9cb3faa2e99086acf6c9732a5e6da9449fd750746d889d1defd
git diff --exit-code HEAD
git apply "$PKG/verify/published.patch"

pins="$REPO/configs/ultra-checkpoint.sha256"
test "$(sha256sum < "$pins" | cut -d' ' -f1)" = ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8
python3 -I -B -u run/ultra_ingest.py derive "$ORIGINAL" "$pins" "$DERIVED"
test "$(sha256sum < "$DERIVED/derived.sha256" | cut -d' ' -f1)" = d3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847

python3 run/index.py examples/ultra-bf16.model examples/ultra-bf16.constraints \
  run/ultra-1k-8.par "$KEYS" --kept --hiding --cards
python3 run/setup.py "$DERIVED/checkpoint" "$KEYS/prover" "$SITE" \
  --pinned "$DERIVED/derived.sha256" --ultra-files --published --mark "$MARKS" --log "$OFFHOST_LOG"
)
```

The provider’s `--cards` belongs to `run/index.py`. The `--hiding` check on the key does not hide weights committed under `--published`. After a successful setup of this unlinked plan, compare only its public weight ID. `run/setup.py` writes `public/ids.json`. The `fp` wrapper maps `weights` to `model` in the client record.

```sh compare-weight-id
python3 -I - "$SITE/public/ids.json" "$PKG/proofs/eight-replies/commitments.json" <<'PY'
import json, sys
from pathlib import Path
ids, bundle = (json.loads(Path(p).read_bytes()) for p in sys.argv[1:])
expected = "49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a"
if ids["weights"] != expected or bundle["model"] != expected:
    sys.exit("Model commitment mismatch")
print("Eight-reply model commitment matches")
PY
```

A match checks the model ID for the files you converted. It does not check the proof or the conversion procedure. Review the conversion separately and retain the Tier 2 checks.

### Reproduce the archived overhead table

Use the original, checksummed logs and the bundled Python reporter. This reproduces the separate timing experiment without a GPU. The archived reporter trusts its inputs, so verify their checksums before running it. Require `SAME`.

```sh overhead-check
(
set -eu
cd "$PKG"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
cd overhead
result=$(mktemp)
trap 'rm -f "$result"' 0
python3 -I code/report.py vllm-first-five.jsonl,vllm-six-more.jsonl traffic.json \
  8=prove-8.log 112=prove-112.log > "$result"
diff -u report-output.txt "$result"
echo SAME
)
```

## Roadmap: immediate completion gates and longer-horizon systems challenges

Taking FlashProve to 550B demonstrated that the core IOP and `lean/KL` formal library scale past 400B without modifying the cryptographic protocol, while leaving client-side formal closure and full evaluation open. We separate immediate Ultra-on-H200 completion gates from longer-horizon ecosystem problems ([RFC 0017](../../rfcs/0017-beyond-phase-one.md)).

### Immediate Ultra-on-H200 completion gates

Before Ultra proofs satisfy our Phase 1 acceptance specification ([docs/SPEC.md](../SPEC.md)), four concrete engineering and audit gates remain:

- Adapt `readable/Mixed/{ScanShape,FormatWords}.lean` to 256 heads, align `proved/check.sh` build sums, run `python3 start.py test` and standalone differential GPU / `compute-sanitizer` checks on two-pass `addStates`, and complete an external third-party audit of the 27-patch fork and published proofs.
- Generate, archive, and verify with the Lean-backed CPU client verifier a real 112-slot proof on at least 30 Ultra-generated multi-token replies (SPEC S1), replacing synthetic-token self-checks with verified artifacts.
- Run [RFC 0008](../../rfcs/0008-numerics-calibration.md)'s 2,000-text multilingual calibration corpus, including `reference/bf16_mixed.py` original-versus-derived divergence across blocks 1, 3, and 5 and shifted-neuron activation coverage.
- Run [RFC 0013](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md)'s honest-versus-adversarial score evaluation across NVFP4, FP8, Super-as-Ultra, and fine-tuned servers, replace the stand-in safeguard placeholder, and validate 8K-context keys.

### Open-weights architecture diversity, non-transferability, and the `int_hybrid` roofline

Proving Ultra took 27 patches because FlashProve already had Mamba-2 and Latent MoE operators from Nemotron 3 Super. Other frontier open-weights families (DeepSeek-V3/V4, GLM-5, Qwen3.5/3.8, Kimi K3) rely on MLA, Gated DeltaNet, KDA linear attention, sparse indexers, and native MXFP4/MXFP8 training, requiring new arithmetic functions, CUDA kernels, and Lean evaluation theorems. Likewise, our reversible squared-ReLU rescaling relies on degree-2 positive homogeneity and does **not** transfer to gated-MLP (`SwiGLU`/`GeGLU`) models or non-Hopper hardware.

For Ultra itself, moving from exact BF16 to the calibrated 12-bit integer hybrid route (`int_hybrid`, RFC 0017 Track B) requires generalizing `NemF`/`NemBase` in Lean to symbolic widths and calibrating integer gains. Extrapolating Super's 3.6x H100 ratio (2,260 versus 627 tok/s/H100 [1]) suggests a 3 to 4x compute speedup `[est]`, subject to a host-to-GPU weight-streaming roofline: shrinking Ultra's weights from 16-bit BF16 (~1.10 TB) to 12-bit integer (~0.825 TB) cuts PCIe transfer volume by only ~1.33x, so achieving a 3 to 4x end-to-end gain depends on keeping 112-slot proving compute-bound rather than host-bandwidth-bound. Pushing past ~1.33T parameters or 8 GPUs hits a protocol ceiling: FlashProve's $2^{31}$ evaluation-domain hiding bound (`spec/SECURITY.md:199`) holds up to 8 cards, and the prover uses intra-node CUDA peer access with no multi-node collective transport.

### The Blackwell gap (`sm_100`), 8K amortization collapse, and key fragmentation

FlashProve builds for Hopper (`sm_90a`) only. Upstream notes that over 100 of its ~1,450 CUDA kernels compile to traps on Blackwell, and that long BF16 proofs rely on undocumented H100 BF16 MMA product-rounding behavior (`spec/LIMITS.md:125,132`). Porting those CUTLASS Sm90 collectives and testing `sm_100` rounding is required for B200/B300 deployment.

Even with a Blackwell port, long-context memory scaling stays steep. Under `tools/hbm_estimate.py`'s proportional room extrapolation across `1K / 2K / 4K / 8K` context lengths (`[est]`, fitted on smaller classes), Ultra moves from `15 / 7 / 3 / 1` slots per card on 141 GB H200 (`14 / 7 / 3 / 1` under RFC 0009's additive room rule, matching our 112-slot 1K fit) to `21 / 10 / 4 / 1` on 192 GB B200. At 8K context, capacity collapses to **1 slot per card (8 requests/batch)** even on 192 GB B200s (`8 x 8,192 = 65,536` positions/batch versus `114,688` at 112 slots x 1K), raising weight-streaming bytes per token by ~1.75x while 16K to 128K contexts do not fit the BF16 hybrid route at all. At 112 slots on H200, only `2.0 GB` spare HBM remains per card, so replacing the stand-in safeguard with a real safety classifier will likely require dropping batch size below 112 slots. Finally, if Blackwell's BF16 MMA instruction rounds differently from Hopper's, heterogeneous Hopper/Blackwell fleets would fragment into hardware-specific verifier keys unless fleets standardize on a hardware-independent integer arithmetic route (`int_hybrid`) or software-emulated rounding.

### Disaggregated verifiable inference and commit-before-sample auditing

Modern LLM serving already disaggregates compute-bound prefill from memory-bandwidth-bound decode across separate GPU pools (DistServe [25]). Cryptographic proving adds a third workload with a distinct hardware envelope: on Ultra, our 112-slot prover streams 1.1 TB of BF16 weights from host RAM every batch, requires `133.87 GiB` (`143.7 GB`) free HBM per card and `1,350 GB` host RAM, runs `207.2 s` offline batches at `541 tok/s`, and outputs ~28.7 MB proof artifacts (prover self-check only; client verification at 112 slots remains unmeasured). Co-locating serving and proving on a 2 TiB host breaks down because vLLM cannot sleep beside the prover without forcing a full 1.1 TB reload every turn.

Separating latency-critical serving from asynchronous proving pools raises two open architectural constraints. First, serving on Blackwell FP8/NVFP4 pools while auditing asynchronously with exact-BF16 proving is an **uncalibrated open hypothesis contingent on RFC 0013**: if RFC 0013 confirms that BF16 scoring rejects honest FP8/NVFP4 serving as quantized substitution (its intended adversarial-detection role), disaggregated fleets must either serve in BF16 or align both serving and proving on a shared calibrated integer specification (`int_hybrid`). Second, using audit sampling rate as a cost lever requires a **commit-before-sample protocol**: to stop a malicious provider from running honest weights only on selected requests, the serving tier must sign and commit every prompt-reply transcript (to a client receipt or append-only log) before an unbiasable public randomness source (such as a VRF or public drand round) selects which transcripts enter the proving queue. On unit economics, our measured `32.8x` (`~39x` traffic-free `[est]`) ratio uses an eager, NVLS-disabled BF16 H200 prefill baseline; relative to CUDA-graph NVLS BF16 or FP8/NVFP4 Blackwell serving, the raw 100%-proving GPU-hour multiplier will be substantially higher, making selective commit-before-sample auditing and `int_hybrid` throughput gains essential for production cost control.

## Conclusion

NemoFlash extends FlashProve to a 549.3B-parameter hybrid state-space MoE model on a single 8x H200 node without modifying the core cryptographic IOP or any top-level Lean soundness theorem statement. Resolving the two practical walls beyond size bounds required a 1.061 TB host page-cache layout fix (`--ultra-files`) and a shard-reversible 0.27% squared-ReLU power-of-two rescaling that satisfies the unmodified FlashProve converter across all 96 gain checks. Both 18.4 MB proofs have checksums and negative controls. Separate synthetic throughput experiments, without client verification, produced the timing logs (`541 tok/s` / `32.8x` at 112 slots and `363 tok/s` / `48.9x` at 8 slots against eager, NVLS-disabled BF16 vLLM prefill). Moving from these single-token 1K demonstrations to production auditing now rests on concrete open gates: client-verifying a real 112-slot multi-token proof, closing `readable/` and `proved/check.sh`, running RFC 0008 and RFC 0013 calibration with a real safeguard, and obtaining an external third-party audit.

## References

1. Anthropic (2026). *Progress on FlashProve* (17 Dec 2026) and *Provable Inference* (2 Nov 2026); FlashProve v0.20.0 repository at commit `c0b901329435f3060a9b98720529ef1d5575ae69`. https://www.anthropic.com/research/progress-on-flashprove, https://www.anthropic.com/research/provable-inference, https://github.com/anthropics/FlashProve (accessed 2026-12-28).
2. Attestable (2026). *Provable Security Is How We Survive ASI* (4 Dec 2026). https://attestable.com/blog/provable-security-survive (accessed 2026-12-31).
3. Lund, C., Fortnow, L., Karloff, H., and Nisan, N. (1992). *Algebraic Methods for Interactive Proof Systems*. Journal of the ACM, 39(4), 859-868. https://doi.org/10.1145/146585.146605
4. Goldwasser, S., Kalai, Y. T., and Rothblum, G. N. (2015). *Delegating Computation: Interactive Proofs for Muggles*. Journal of the ACM, 62(4), 1-64. https://doi.org/10.1145/2699436
5. Liu, T., Xie, X., and Zhang, Y. (2021). *zkCNN: Zero Knowledge Proofs for Convolutional Neural Network Predictions and Accuracy*. CCS 2021. https://doi.org/10.1145/3460120.3485379
6. Sun, H., Li, J., and Zhang, H. (2024). *zkLLM: Zero Knowledge Proofs for Large Language Models*. CCS 2024. https://doi.org/10.1145/3658644.3670334 (arXiv:2404.16109).
7. Kapelko, E., Neuwirth, L., and Petrie, J. (2026). *VerInf: zero-knowledge proofs of LLM inference* (companion draft by J. Petrie, *VerInf: Zero-Knowledge Proofs of Inference for Frontier-Scale Models on a Single Machine*, 23 July 2026). https://github.com/JamesPetrie/VerInf (accessed 2026-12-28).
8. Song, L. (2026). *FlashProve-Next*. arXiv:2611.33741. https://arxiv.org/abs/2611.33741
9. Wang, Y. (2025). *ZK-DeepSeek*. arXiv:2511.19902. https://arxiv.org/abs/2511.19902
10. Attestable (2026). *Proving LLMs at Scale* (17 Aug 2026). https://attestable.com/blog/proving-llms-scale (accessed 2026-12-28).
11. Zhu, J. et al. (2024). *Confidential Computing on NVIDIA Hopper GPUs: A Performance Benchmark Study*. arXiv:2409.03992. https://arxiv.org/abs/2409.03992
12. Conway, K. D. et al. (2024). *opML: Optimistic Machine Learning on Blockchain*. arXiv:2401.17555. https://arxiv.org/abs/2401.17555
13. Ong, J. M. et al. (2025). *TOPLOC: A Locality Sensitive Hashing Scheme for Trustless Verifiable Inference*. arXiv:2501.16007. https://arxiv.org/abs/2501.16007
14. Ben-Sasson, E., Chiesa, A., and Spooner, N. (2016). *Interactive Oracle Proofs*. TCC 2016-B. https://doi.org/10.1007/978-3-662-53644-5_2
15. Fiat, A. and Shamir, A. (1986). *How to Prove Yourself: Practical Solutions to Identification and Signature Problems*. CRYPTO 1986. https://doi.org/10.1007/3-540-47721-7_12
16. Canetti, R., Chen, Y., Holmgren, J., Lombardi, A., Rothblum, G. N., Rothblum, R. D., and Wichs, D. (2019). *Fiat-Shamir: From Practice to Theory*. STOC 2019. https://doi.org/10.1145/3313276.3316380
17. Chiesa, A. and Yogev, E. (2021). *Tight Security Bounds for Micali's SNARGs*. TCC 2021. https://doi.org/10.1007/978-3-030-90459-3_14
18. Ben-Sasson, E., Carmon, D., Ishai, Y., Kopparty, S., and Saraf, S. (2023). *Proximity Gaps for Reed-Solomon Codes*. Journal of the ACM, 70(5). https://doi.org/10.1145/3614423
19. Setty, S. (2020). *Spartan: Efficient and General-Purpose zkSNARKs Without Trusted Setup*. CRYPTO 2020. https://doi.org/10.1007/978-3-030-56877-1_25
20. de Moura, L. and Ullrich, S. (2021). *The Lean 4 Theorem Prover and Programming Language*. CADE 2021. https://doi.org/10.1007/978-3-030-79876-5_37
21. NVIDIA (2026). *NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16* (OpenMDW-1.1), pinned revision `77df655d5e9f8362164ed14dd8b48f8bce657498`. https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498 (accessed 2026-12-28).
22. NVIDIA (2026). *NVIDIA-Nemotron-3-Super-120B-A12B-BF16*. https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 (accessed 2026-12-28).
23. Nagel, M., van Baalen, M., Blankevoort, T., and Welling, M. (2019). *Data-Free Quantization Through Weight Equalization and Bias Correction*. arXiv:1906.04721. https://arxiv.org/abs/1906.04721
24. Kwon, W. et al. (2023-2026). *vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention* (vLLM 0.35.0 benchmarked here). https://github.com/vllm-project/vllm (accessed 2026-12-28).
25. Zhong, Y. et al. (2024). *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*. OSDI 2024, arXiv:2401.09670. https://arxiv.org/abs/2401.09670
26. Lucid Computing (2026). *NemoFlash Repository* (commit `7edea68fb7ae092c4d25ed5c42e3917a63711c1e`, PR #69) and *Proof Archive Discussion #71*. https://github.com/Lucid-Computing/NemoFlash, https://github.com/Lucid-Computing/NemoFlash/discussions/71 (accessed 2026-12-28).
