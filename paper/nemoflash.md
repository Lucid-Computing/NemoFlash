# NemoFlash: Formally verified zero-knowledge and public-weight inference proofs for a 550B-parameter hybrid Mamba-2 and Mixture-of-Experts model in native BF16

**Author:** Lucid Computing  
**Artifacts and correspondence:** https://github.com/Lucid-Computing/NemoFlash (Apache-2.0; weights and tokenizer under NVIDIA OpenMDW-1.1); public proof archive in Discussion #71 (`nemoflash-ultra-proofs.tar.gz`, 71,854,631 bytes, SHA-256 `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3`) [34].  
**Date:** 28 December 2026  
**Keywords:** verifiable inference, zero-knowledge proofs, interactive oracle proofs, Lean 4 formal verification, Mamba-2, Mixture-of-Experts, bfloat16, trusted computing base.

---

## Abstract

Cryptographic verifiable inference lets an untrusted provider prove served replies match committed weights without enclaves or client GPU re-execution. Prior open-source, publicly verifiable end-to-end systems peaked at 400B total and 17B active parameters/token on Llama 4 Maverick. We present NemoFlash, a 27-patch fork of Anthropic's Lean 4 verified FlashProve v0.20.0 scaling native-BF16 proofs to NVIDIA Nemotron 3 Ultra 550B-A55B (549.31B committed, 560.52B stored, 54.99B active/token) on one 8x H200 node with unchanged protocol and top-level soundness theorems.

Scaling clears three walls: (1) five formal bounds and a Hopper shared-memory cliff at 32 Mamba-2 heads/group, via two-pass modular `addStates` (44.0 vs. 116.0 KiB) and six Lean-touching patches replayed across 3,428 files and 121,409 theorems with zero `sorry`; (2) empty converter gain intervals in 3 of 48 Mixture-of-Experts layers, via shard-reversible squared-ReLU rescaling on 0.27% of routed neurons with exact stride-4 mid-range homogeneity, deterministic clamp exclusion, and pre-square floor error below $2^{-32}$; and (3) a 2.162 TB page-cache walk, cut by 1.061 TB via 949 direct BF16 views.

We archive and verify on Lucid hosts two 18.4 MB exact-score, 8-slot, 1K-context, single-token greedy proofs (~25 s CPU after ~5 to 6 h setup): one zero-knowledge proof (1 reply, 7 fillers) and one public-weight proof (`--published`, 8 replies). Both use an unlisted key and stand-in safeguard; mixed-precision checks covered one block-1 prompt, surrogate calibration is unrun, and 112-slot (541.2 tok/s, 32.8x) and 8-slot (362.6 tok/s, 48.9x) timings are unverified lower bounds against eager, NVLS-off BF16 vLLM.

---

## 1. Introduction

Hosted frontier large language models (LLMs) run behind closed application programming interfaces (APIs) where black-box output inspection cannot verify whether a provider executed full-precision frontier weights, substituted a quantized or distilled surrogate, reduced Mixture-of-Experts (MoE) capacity, or altered replies [46]. Hardware Trusted Execution Environments (TEEs) keep serving overhead below 7% for typical LLM queries on Hopper GPUs [22] and below 10% on CPU TEEs or 4 to 8% on a single H100 NVL GPU (while warning that multi-H100 NVLink lacks hardware protection and falls back to host routing) [47], yet anchor execution integrity in silicon vendors and enclave firmware. Software-only cryptographic verifiable inference removes hardware trust from inference integrity by binding served tokens to committed weights via a succinct proof checked against a formal arithmetic specification [12, 20, 29, 30, 33, 42, 43].

Open-source, publicly verifiable end-to-end cryptographic proofs previously peaked at 400B total and 17B active parameters per token on Meta Llama 4 Maverick in `VerInf` [29] and Anthropic's `FlashProve v0.20.0` [33], alongside 120.7B/12.2B NVIDIA Nemotron 3 Super [26]. Scaling a formally verified interactive oracle proof (IOP) prover past 400B in native `bfloat16` (BF16) hits coupled walls across Lean 4 predicate bounds, GPU shared-memory occupancy, floating-point converter feasibility, and operating-system (OS) host memory.

We investigate these walls on **NVIDIA Nemotron 3 Ultra 550B-A55B** [27], a 108-block hybrid Mamba-2 [19], no-positional-embedding (NoPE) grouped-query attention (GQA), and LatentMoE checkpoint with 549,308,968,960 committed backbone parameters (560,524,578,816 stored including its excluded 11.22B multi-token prediction, or MTP, head) and 54,985,076,736 active parameters per token. Every block family in Ultra exists in FlashProve's `functions/hybrid` BF16 route [33], letting us isolate scale barriers across four research questions:

1. RQ1 (Formal-verification scaling): Can a Lean 4 verified dual-field IOP prover scale past 400B to a 549.3B-parameter (55.0B active) hybrid Mamba-2 and LatentMoE model in native BF16 without changing the cryptographic protocol or weakening any top-level soundness theorem?
2. RQ2 (Squared-ReLU gauge invariance under non-homogeneous semantics): When a frontier BF16 checkpoint causes an empty gain-exponent interval in a stock fixed-floor, fixed-clamp converter, how does degree-2 homogeneity of squared rectified linear units ($\text{ReLU}^2$) [13] restore feasibility with bit-exact shard reversibility, what exact mid-range, clamp, and floor behavior holds under FlashProve's non-homogeneous operator $\Phi_e$, and how does rescaling affect commitment attribution?
3. RQ3 (Single-node 8x H200 systems and overhead regimes): What shared-memory, high-bandwidth memory (HBM3e), host page-cache, and batch-amortization walls govern native-BF16 proving of a 1.099 TB model on one 8x H200 server (2 TiB random-access memory, RAM), why do cold-load ratios (2.65x) distort steady-state overhead, and how do auxiliary steady-state batch timings scale?
4. RQ4 (Per-mode TCB, governance, and stakeholder economics): How do weight-hiding zero-knowledge (ZK) proofs (`one-reply`, secret pseudorandom function, PRF) and public-weight validity proofs (`eight-replies`, `--published`) differ in guarantees and trusted computing base (TCB), and what unit economics, data-retention lifecycles, and trust-registry governance govern practical deployment?

### Summary of contributions

We deliver five results backed by formal proofs, Lean builds, and archived artifacts [34]:

1. Surgical Lean 4 and CUDA scaling past 400B (Section 4, answering RQ1): Across a 27-patch fork (`2353306`), we lift bounds B1 to B5 via 6 `.lean`-touching patches (zero top-level theorem or `FV.lower*` changes, replayed across 3,428 files and 121,409 theorems with zero `sorry`), specify the three-layer formal theorem chain for unlisted keys, prove two-pass modular `addStates` exact at 44.0 KiB static shared memory (Proposition 1), and prove 4-bit coarse overall / 43.95-bit shared-term slack in `MixExpertsTotal.total.size` (Proposition 2).
2. Squared-ReLU gauge theory under non-homogeneous $\Phi_e$ (Section 5, answering RQ2): We resolve empty converter intervals in blocks 1, 3, and 5 across 336,168 pairs (0.27%, 15 shards), proving degree-2 real/unclamped-BF16 invariance, converter term invariance, and 15/15 shard reversibility (Theorem 1), plus exact stride-4 mid-range homogeneity on $[2^{-13}, 2^{15})$, deterministic Cauchy-Schwarz clamp exclusion ($\ge 7.92\times$ margin on all realizable post-RMSNorm inputs), and a pre-square floor residual bound below $2^{2 e_{\text{def}} - 32}\|D_{i,j}\|_2$ strictly on $[0, 2^{-13})$ (Proposition 3).
3. Single-node 8x H200 memory engineering (Sections 6.1 and 6.2, answering RQ3): Materializing 949 direct BF16 views (`--ultra-files`, patch `0027`) cuts the OS page-cache walk by 1.061 TB to 1.101 TB across 1,670 files, with byte-exact HBM3e, host RAM (`1,349.91 GB`), and setup timing reconciliations.
4. Two verified 8-slot proofs and auxiliary steady-state profiling (Sections 6.3 and 6.4, answering RQ3): We archive `one-reply` (secret-PRF ZK) and `eight-replies` (`--published`), verified on Lucid hosts with Lean (`klv`) and pure-Rust `fv` plus from-scratch key derivation and negative controls, and separate cold-load ratios (2.65x) from unverified auxiliary 15-batch steady-state lower-bound profiling (`541.2` / `362.6 tok/s`, linear fixed intercept `7.85 s` vs. `1.780 s/slot`).
5. Complete per-mode TCB, unit economics, and trust-registry governance (Section 7, answering RQ4): We formalize the open-weight provenance paradox, enumerate the full executable toolchain TCB, model 8x H200 GPU-hours per million tokens under commit-before-sample auditing, analyze transparency-log governance and TEE-setup feasibility, and map multi-tenant privacy, retention lifecycles, and stakeholder centralization risks.

This paper formalizes and extends Lucid Computing's companion NemoFlash engineering report (`docs/blog/proving-nemotron-3-ultra.md`); Mandatory Academic Disclosures enumerate the exact scholarly delta (formal definitions, theorems, proofs, literature synthesis, toolchain TCB, unit-economics, and governance analyses added over shared empirical logs).

### Qualified milestones and six upfront scope limits

As of 28 December 2026, Nemotron 3 Ultra (549.31B committed / 560.52B stored / 54.99B active) is: (a) the largest model with an open-source, publicly verifiable, full end-to-end cryptographic inference proof (1.37x total and 3.2x active over Llama 4 Maverick in VerInf [29] and FlashProve [33]); (b) the largest model publicly reported as proved end to end in native BF16 without quantization; and (c) at 55.0B active parameters/token, the highest active compute per token reported for an end-to-end cryptographic proof. We do not claim the unqualified largest model proved in zero knowledge: on 4 December 2026, Attestable published a closed-source report [32] claiming 78-layer proofs of a modified integer-quantized GLM-5.3 (754B-class, ~40B active, up to 1M context, ~3.5 MB proof, ~200 ms verify on 8x H200) and integer Maverick with zero public code, verifier binaries, formal proofs, or downloadable proof files.

Six explicit scope limits govern every claim: (1) both verified proofs cover single-token greedy continuations (`limit = 1, temp = 0`) in 8-slot 1K-context batches (`one-reply` ZK of 1 real prompt plus 7 fillers; `eight-replies` `--published` of 8 real prompts), leaving 112-slot multi-token proving and 8K context unverified; (2) committed weights apply a shard-reversible, unclamped-BF16-exact power-of-two rescaling to 0.27% of routed neurons whose non-homogeneous $\Phi_e$ behavior was empirically checked on one block-1 prompt in `bf16_mixed.py`, leaving multi-prompt Request for Comments (RFC) 0008 calibration across blocks 1, 3, and 5 open; (3) neither commitment embeds a model name, so NVIDIA attribution requires either trusting our run records or recomputing `49179085...` on 8x H200 under `--published` while auditing `run/ultra_ingest.py` and `run/ultra_files.py`; (4) `vk = fbb40e66...` is unlisted on upstream `client/kits.txt`, placing it outside `readable/Emit/Guarantee.lean` (listed keys only) and requiring our 27-patch fork for Lean checks; (5) `readable/` has 2 unadapted files, `proved/check.sh` stopped at upstream `../SUMS` after 428 passing proofs, `start.py test` and standalone GPU `scan_calls.py` / `compute-sanitizer` tests have not run, and all four replay hosts belonged to Lucid Computing with no external third-party audit yet; and (6) both verified proofs use FlashProve's stand-in safeguard placeholder (`detects nothing`), honest-vs-surrogate score calibration (RFC 0013) has not run, and all 30 steady-state overhead proofs passed only the prover's unproved self-check without client verification.

Binary International Electrotechnical Commission (IEC: `KiB`, `MiB`, `GiB`, `TiB`) and decimal International System of Units (SI: `KB`, `MB`, `GB`, `TB`) units appear beside exact byte counts and measurement tools (`nvidia-smi`, `cudaMemGetInfo`, `/usr/bin/time -v`, `st_blocks * 512`). Extrapolations carry `[est]`, and unmeasured values are marked explicitly as unrecorded. Sections 2 to 9 cover related work, formal semantics and threat model, B1 to B5 scaling, squared-ReLU rescaling, systems evaluation, TCB economics and governance, limitations and transferable lessons, and conclusions.

---

## 2. Background and related work

Cryptographic verifiable inference rests on algebraic interactive proofs: the sum-check protocol [1], layered circuit delegation (GKR) [4], and IOPs [5]. Transparent sublinear arguments combine Reed-Solomon proximity tests in the Johnson regime [16], fast Reed-Solomon IOPs of proximity (FRI) [40], binary-tower IOPs (Binius) [41], Ligero [6], and Spartan/Spark sparse linear algebra [9], compiled non-interactively in the random-oracle model (ROM) via the Ben-Sasson-Chiesa-Spooner (BCS) Fiat-Shamir transform [2, 5, 10] instantiated with BLAKE2b [3] (whereas standard-model correlation-intractable Fiat-Shamir instantiations [7] address soundness outside the ROM).

Formal verification of cryptographic proof systems and numerical arithmetic provides the assurance foundation for verifier TCBs. Prior mechanized efforts verified sum-check soundness in Isabelle/HOL [35], MPC-in-the-Head zero-knowledge proofs in EasyCrypt/Jasmin [36], elliptic-curve and symmetric primitives in Fiat-Crypto [37] and EverCrypt [38], and IEEE-754 floating-point reasoning in Coq via Flocq [39]. FlashProve [30, 33] adapts this lineage to Lean 4 [11] for compiled IOP soundness (`lean/KL`) and Aeneas [14] for functional translation of safe Rust verification code (`proved/FV`).

Applied to neural networks, `zkCNN` [12] brought GKR and sum-check to convolutional inference, `ZKML` [42] built an optimizing Halo2 compiler for quantized ML graphs, `zkLLM` [20] added `tlookup` and `zkAttn` for 13B integer LLaMA-2 (~2.5 tok/s on A100), and `zkGPT` [43] accelerated non-interactive GPT-2 inference proofs using Lasso lookups and sum-check. At frontier scale, `VerInf` [29] used a committed integer model via Ligero to prove floating-point inference of 400B/17B-active Meta Llama 4 Maverick by bounding unexplained output information without simulating floating point (14.3 h, 93.6 GB proofs on one NVIDIA DGX Spark). Anthropic's `FlashProve v0.20.0` [30, 33] (Apache-2.0, `c0b9013`) paired dual-field Reed-Solomon IOPs with Lean 4 and Aeneas, proving Maverick and NVIDIA Nemotron 3 Super (120.7B / 12.2B [26]) at high throughput on 8x H100 (Table 1).

Commercial closed-source reports and partial-circuit schemes sit in separate categories. Attestable reported closed-source benchmarks on Gemma 4 31B in August 2026 [28] and on modified integer-quantized GLM-5.3 (754B-class / ~40B active) and Maverick in December 2026 [32] with no public code, verifier, formal proofs, or downloadable proof files. `FlashProve-Next` [31] audits Qwen3-30B-A3B-FP8 via spot-checked sampled circuits rather than a full forward pass, while `ZK-DeepSeek` [24] benchmarks 8 isolated DeepSeek-V3 submodules in `o1js`/Kimchi on central processing units (CPUs) without a full 61-layer proof. Table 1 keeps NemoFlash's verified single-shot 8-slot deliverables strictly separate from its unverified auxiliary steady-state runs (both 8-slot and 112-slot), and Figure 1 plots total versus active parameter scaling across all categories.

**Table 1. End-to-end, commercial, and partial cryptographic LLM inference systems as of 28 December 2026.**

| System | Date | Model and precision | Total / active params | Full end-to-end proof? | Open source and public proofs? | Measured proving speed | Proof size and CPU verify |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| **NemoFlash: Verified 8-slot proofs** [34] | Dec 24 & 27, 2026 | NVIDIA Nemotron 3 Ultra (native BF16; 0.27% rescaled) | **549.3B / 55.0B** (560.5B stored) | Yes (all 60 FlashProve layers, 1K ctx, `limit = 1, temp = 0`; 1 ZK + 1 `--published`) | Yes (2 proofs in Discussion #71; 27 patches + `published.patch`) | 8x H200 single-shot cold-start: `200.7 s` (`one-reply`) / `192 s` (`eight-replies`) | 18.43 to 18.44 MB; `25.65 s` / `25 s` w/ Lean (Lucid hosts; ~5 h build + `vk`, ~6 h w/ `check.sh`) |
| **NemoFlash: Auxiliary steady-state runs (unverified)** [34] | Dec 27, 2026 | NVIDIA Nemotron 3 Ultra (native BF16; 0.27% rescaled) | 549.3B / 55.0B | Prover self-check only (synthetic 501+500 tok; 30 proofs never client-verified) | Timing logs archived; 30 proof binaries excluded | 8x H200 steady-state: 112-slot `541.2 tok/s` (`67.65`/GPU, $\ge 32.8\times$); 8-slot `362.6 tok/s` (`45.32`/GPU, $\ge 48.9\times$)* | 28.70 MB (112-slot) / 18.43 MB (8-slot); never client-verified |
| Anthropic FlashProve v0.20.0 [30, 33] | Dec 17, 2026 | Llama 4 Maverick (10/12-bit int, BF16); Nemotron 3 Super (12-bit int, BF16) | 400B / 17B; 120.7B / 12.2B | Yes (1K to 256K ctx) | Yes (Apache-2.0) | 8x H100 (per GPU): 3,680 (10-bit), 2,900 (12-bit hiding), 852 (BF16 Maverick), 627 (BF16 Super) | 23.2 to 24.7 MB (1K); 0.3 to 0.6 s 1-core |
| VerInf [29] | Jul 23, 2026 | Llama 4 Maverick (int model proving FP inference, Ligero) | 400B / 17B | Yes (1,000-token pass) | Yes | 1x DGX Spark: ~0.02 tok/s (14.3 hours) | 93.6 GB; 17.7 h (20 cores) |
| Attestable (commercial) [32] | Dec 4, 2026 | Modified GLM-5.3 (int, 78 layers); Llama 4 Maverick (int) | 754B-class / ~40B; 400B / 17B | Claimed (up to 1M ctx on GLM-5.3; 1K on Maverick) | No (closed-source; zero public code, verifier, or proof) | 8x H200: GLM-5.3 131 tok/s/GPU (64K) to 42 (1M); Maverick ~1,200 tok/s/GPU (~9,500/node) | GLM-5.3: ~3.5 MB, ~200 ms 1-thread; Maverick: 2.77 MB, 40 ms |
| Attestable (commercial) [28] | Aug 17, 2026 | Google Gemma 4 31B (dyn. 8-bit int linear + FP non-linear) | 31B / 31B | Claimed | No (closed-source) | 1x H100: 77.69 tok/s (4K, batch 4) | 5.55 MiB; 251.40 ms (all configs: 4.35 to 7.92 MiB; 157 to 648 ms) |
| FlashProve-Next [31] | Nov 2026 | Qwen3-30B-A3B-FP8, Qwen3-4B | 30B / 3B | Partial (spot-checked sampled circuit) | Yes (Qwen3-4B proof shipped) | 1x GPU: 50 to 114 s prove stage | 8.39 MB container; 283 to 391 ms |
| ZK-DeepSeek [24] | Nov 2025 | DeepSeek-V3 submodules (o1js/Kimchi) | *(671B / 37B target)* | No (8 isolated components only) | Code/weights; no full proof | CPU (i9-14900KF): 2,447 to 204,138 s/component (56.7 h for one $24 \times 7168 \times 512$ GeMM) | 32 to 36 KB/component |
| zkGPT [43] | Aug 2025 | GPT-2 (quantized) | 0.12B / 0.12B | Yes (non-interactive ZKP) | Yes | Multi-core CPU: <25 s/inference | Sub-MB; sub-second |
| zkLLM [20] | 2024 | LLaMA-2 13B (integer) | 13B / 13B | Yes | Yes | 1x A100: ~2.5 tok/s batched | ~0.2 MB |

*Table 1 footnote: (*) NemoFlash auxiliary steady-state ratios compare unverified native-BF16 proving against an `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, `disable_custom_all_reduce=True` BF16 vLLM 0.35.0 prefill baseline (Section 6.4) and are lower bounds relative to healthy BF16 or FP8/NVFP4 serving; Anthropic's 12 to 22x BF16 ratio [33] compares Maverick on H100 against FP8-expert vLLM.*

![Figure 1: Verifiable Frontier LLM Inference Scaling Landscape as of 28 December 2026](figures/fig1_landscape_scaling.pdf)

**Figure 1.** *Verifiable frontier LLM scaling (total vs. active parameters per token, log-log, as of 28 December 2026). Open-source full end-to-end systems (`zkLLM` [20], `FlashProve` [33], `VerInf` [29], NemoFlash [34] annotated with its exact verified 8-slot 1K single-token scope vs. unverified 112-slot profiling) are separated from closed-source commercial announcements (`Attestable` [28, 32]) and partial/component-only benchmarks (`FlashProve-Next` [31], `ZK-DeepSeek` [24]).*

Three non-ZK paradigms occupy distinct cost-trust points (Table 2): hardware TEEs (NVIDIA Confidential Computing on Hopper/Blackwell, Intel Trust Domain Extensions [TDX], and AMD Secure Encrypted Virtualization-Secure Nested Paging [SEV-SNP] [22, 47]), optimistic fraud proofs (`opML` [18]), and locality-sensitive activation hashing (`TOPLOC` [23]).

**Table 2. Operational cost-trust comparison and threat-model selection criteria across verifiable-inference paradigms.**

| Paradigm | Trust root | Serving overhead | Finality latency | Runtime and guardrail scope | Silicon portability and float tolerance | Weight hiding vs. open-weight attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Hardware TEEs (NVIDIA CC, Intel TDX, AMD SEV-SNP) [22, 47] | Silicon vendor, enclave firmware, physical isolation | Low (<7% single-GPU Hopper [22]; <10% CPU TEEs and 4 to 8% single H100 NVL, with unprotected multi-H100 NVLink requiring host routing [47]) | Synchronous (real time) | Whole runtime, guardrails, and serving stack | Native GPU execution; vendor-locked attestation | Hides weights; attestation binds binary and weights directly |
| Optimistic ML (`opML`) [18] | Economic bonds and $\ge 1$ honest watchdog | Near 1x unchallenged | Delayed (challenge window) | Deterministic re-executed runtime | Requires deterministic tie-breaking or fault tolerance | Public weights required; open attribution is native |
| Activation hashing (`TOPLOC`) [23] | Validator GPU re-execution and statistical LSH | Low on server; validator GPU cost | Asynchronous spot checks | Open-weight forward activations | High (LSH tolerates cross-GPU FP drift) | Open weights required; zero cryptographic weight hiding |
| Cryptographic IOP proofs (FlashProve / NemoFlash) [33, 34] | BLAKE2b ROM, Lean-verified verifier, commitment voucher | High ($\ge 32.8\times$ to $48.9\times$ vs. eager BF16 vLLM; ~3 to 7x int on H100 [33]) | Asynchronous (batched) | Committed model and safeguard circuit only | Strict exact-sums spec; Hopper `sm_90a` BF16 MMA lock-in for long proofs | Open-weight provenance paradox: secret PRF blocks attribution; `--published` enables attribution at 1.1 TB setup cost |

*Table 2 footnote: Cross-paradigm threat-model selection criterion: choose hardware TEEs [22, 47] when real-time latency, full serving-stack/guardrail attestation, and prompt confidentiality dominate and silicon-vendor trust is acceptable; choose `opML` [18] or `TOPLOC` [23] when weights are public, synchronous/cheap spot-checking is needed, and economic or validator re-execution assumptions hold; choose cryptographic IOPs [33, 34] only when the threat model explicitly excludes silicon-vendor trust (or requires portable, non-interactive mathematical evidence surviving enclave compromise) and tolerates asynchronous batching or commit-before-sample auditing. BF16 IOPs migrate silicon lock-in from enclave attestation to Hopper `sm_90a` matrix multiply-accumulate (MMA) rounding portability (`spec/LIMITS.md:125,132`) unless fleets standardize on integer `int_hybrid` or software rounding.*

NVIDIA's Nemotron 3 family [25, 26, 27] pairs Mamba-2 structured state-space blocks [19] with NoPE GQA and LatentMoE layers using non-gated $\text{ReLU}^2$ [13] experts and a sigmoid router with FP32 bias. Because FlashProve v0.20.0 built `functions/hybrid` for Nemotron 3 Super [26, 33], Nemotron 3 Ultra (`77df655d` [27]) is the largest open model whose every block kind already has a Lean-verified BF16 specification, unlike multi-head latent attention (MLA), Gated DeltaNet, Kimi Delta Attention (KDA), or microscaling FP4 (MXFP4) checkpoints (DeepSeek-V3/V4, Kimi K3, GLM-5, Qwen3.5/3.8). Choosing the BF16 route over FlashProve's 12-bit integer `functions/super` route avoided rewriting Super-hardcoded symbolic widths in `lean/KL/NemBase.lean` (`d = 4096`, `latent = 1024`) while testing exact BF16 semantics first.

---

## 3. Formal model, semantics, and threat model

FlashProve does not prove bit-for-bit identity with PyTorch, vLLM [17], or FlashAttention [15], which round per fused tile. It proves a 42-grade closeness score comparing served tokens against committed weights under a formally specified BF16 exact-sums function $F_{\text{FP}}$. Table 3 decodes the FlashProve-specific operational terms and verbatim verifier caveats used throughout this paper.

**Table 3. Practitioner glossary of FlashProve operational terms and verbatim verifier caveats.**

| Term or caveat | Plain-language operational meaning |
| --- | --- |
| `kept` key vs. `listed` key | A `kept` key (`klv keep`) passes Lean's compiled soundness-error accountant for an arbitrary fork/model configuration. A `listed` key is a `kept` key compiled directly by Anthropic's `emit` pipeline into upstream `client/kits.txt` and `proved/programs.sums`, bringing it under `readable/Emit/Guarantee.lean`. Ultra's `vk` is kept on our fork, unlisted upstream. |
| `index seals` | Cryptographic BLAKE2b digests (`*.seal`) generated during key indexing (`run/index.py`) that bind fixed sparse-matrix representations of the model circuit into `vk` so Tier-2 auditors can re-derive `vk` from source texts without 8x H200 GPUs. |
| `readable/` | Upstream Lean specification layer connecting high-level human-readable model descriptions (`emit`) to `FV.lower` and `fv` for **listed** keys only (`readable/Emit/Guarantee.lean:18-111`). |
| `cards` guards | Operational filter predicates in `lean/KL/DslWalkFloats.lean` consumed solely by `def carded` (`kld check`) to reject model shapes the prover cannot execute; `Walk.lean:34-35` states no theorem reads them. |
| `walked` trial proofs | Setup self-test stage (`faults.py:482-532,770-787`) running 5 separate cold prover startups (including 1 unoptimized `SLOW` fallback route), 1 full weight-copy renewal (`renew`) with link proof, and 10 trial batches (`2,169 s` / `1,908 s` total). |
| `"state space drops old tokens"` | Verbatim `road` caveat (`client/src/road/main.rs:405`): Mamba-2 exact-sums specification (`EvalBf16Mixed.lean:51,74-76,125`) zeroes past token contributions once cumulative head decay exceeds `decay_cutoff = 24` octaves ($J_t - J_j \ge 3$). |
| `"floors and clamps go untold"` | Verbatim `road` caveat (`client/src/road/main.rs:405`, `guide/safeguards.md:20`): the `saturated` safeguard bit is reserved and never set in `hidden-bf16`, so internal `relu2`/Mamba-2 floor or clamp hits leave zero observable signal in the proof verdict. |

### Preliminaries and notation

Let $\mathbb{F}_p$ be FlashProve's `prime128` field with $p = 2^{128} - 9 \cdot 2^{32} + 1$ ($v_2(p-1) = 32$), and let $\mathbb{F}_{2^{128}}$ be the quadratic extension of $\mathbb{F}_{2^{64}}$ (`binary128`). Let $\mathbb{B}_{16} \subset \mathbb{R} \cup \{\pm\infty, \text{NaN}\}$ be IEEE-754-aligned `bfloat16`: 1 sign bit, 8-bit biased exponent (bias 127; normal exponents $E \in [-126, 127]$, subnormal exponent $-126$ with step $2^{-133}$), and 7 explicit significand bits, so every finite nonzero normal equals $(-1)^s (1 + m \cdot 2^{-7}) 2^E$. For $x \in \mathbb{R}_{>0}$, write $\operatorname{frexp}(x) = (\mu, k)$ with $\mu \in [0.5, 1)$ and $x = \mu \cdot 2^k$.

### Definition 1: FlashProve graded verifiable-inference NP relation

Fix a kept verifier key $\mathsf{vk}$ encoding model specification digest $h_{\text{spec}}$ (architecture, layer kinds, exact-sums function $F_{\text{FP}}$, and 42-grade scoring rules), tokenizer digest $h_{\text{tok}}$, batch capacity $B \in \{8, 112\}$ slots of length $L = 1024$ tokens ($1001$ request tokens plus $23$ safeguard question tokens), and mode $\mathsf{mode} \in \{\mathsf{zk}, \mathsf{pub}\}$. The nondeterministic polynomial-time (NP) relation $\mathcal{R}_{\text{FP}}(\mathsf{vk}, \mathsf{mode})$ consists of public statements $\mathsf{x}$ and private witnesses $\mathsf{w}$ (`upstream:spec/ENDS.md:18-56`):

- Public statement: $\mathsf{x} = (\mathsf{vk},\; C_M,\; C_S,\; h_{\text{tok}},\; R_{\text{batch}})$, where $C_M, C_S$ are BLAKE2b Merkle commitments to Reed-Solomon-encoded model weights $W_M$ and safeguard weights $W_S$, and $R_{\text{batch}}$ is the BLAKE2b Merkle root over the $B$ batch slot leaves. For each slot $i \in \{1,\dots,B\}$, a secret per-batch stream `("proof", salt)` derives blocks $A, B, C = (C_0, C_1)$ yielding `own` $= A_{:40} \| \text{masks}_i$, `reply` $= B_{:40} \| 0^{20}$, `read` $= C_1 \| \text{verdicts}_i$, `seal` $= \mathsf{H}(\text{own} \| \mathsf{H}(\text{reply}; 23) \| \text{req\_bytes}_i; 6)$ (where $\text{req\_bytes}_i$ encodes prompt/reply token IDs $(P_i, Y_i)$, temperature $\tau_i$, token limit $\ell_i$, Gumbel seed $\sigma_i$, and 42-grade score tuple $\mathbf{g}_i = (G_i, K_i, E_i) \in \{0,\dots,6\} \times \{0,1,2\} \times \{0,1\}$), `name` $= \mathsf{H}(C_0 \| 0^{32}; 26)$, `lid` $= \mathsf{H}(\text{read}; 24)$ (or $0^{32}$ if unmasked), and leaf $\text{leaf}_i = \mathsf{H}(\text{seal} \| \text{name} \| \text{lid}; 22)$. A client **receipt** `(0, i, name, lid, own, reply, path)` authenticates $(P_i, Y_i, \tau_i, \ell_i, \sigma_i, \mathbf{g}_i)$ against $R_{\text{batch}}$ without revealing other slots' receipts, while an **opening** `(i, seal, name, read, path)` reveals the 8 safeguard bits $\mathbf{b}_i \in \{0,1\}^8$ inside $\text{verdicts}_i$.
- Private witness: $\mathsf{w} = (W_M, W_S, \rho_M, \rho_S, \text{salt}, \{(P_i, Y_i, \tau_i, \ell_i, \sigma_i, \mathbf{g}_i, \mathbf{b}_i)\}_{i=1}^{B}, \mathcal{A})$, holding weight tensors, PRF encoding seeds, batch receipt salt, slot payloads, and execution trace $\mathcal{A}$.
- Predicate: $(\mathsf{x}, \mathsf{w}) \in \mathcal{R}_{\text{FP}}(\mathsf{vk}, \mathsf{mode})$ holds iff: (1) $W_M \in \mathbb{B}_{16}^{N_M}$ and $W_S$ lie in valid representation sets with $C_M = \mathsf{Com}(W_M; \rho_M)$ and $C_S = \mathsf{Com}(W_S; \rho_S)$, where $\mathsf{mode} = \mathsf{pub}$ (`--published`) fixes the model PRF key deterministically to $K_{\text{pub}} = \mathsf{H}_{\text{seeds}}(9, \text{"published"}) \,\|\, \text{"keyed streams"}\cdot 0^*$ (`upstream:run/setup.py:501`) while $\mathsf{mode} = \mathsf{zk}$ samples $K_M$ uniformly at random ($K_S$ stays fresh in both modes); (2) the $B$ slot tuples hash to $R_{\text{batch}}$ under `salt`; and (3) $F_{\text{FP}}(W_M, W_S; P_i, Y_i)$ yields trace $\mathcal{A}$ whose per-token logit gaps
  $$\gamma_{i,t} = \max_{v}\!\Big(\text{logit}_{i,t}[v] - \text{logit}_{i,t}[y_{i,t}] + D(\sigma_i, \tau_i, t, v, y_{i,t})\Big), \quad D(\sigma_i, \tau_i, t, v, y_{i,t}) = N(\sigma_i, \tau_i, t, v) - N(\sigma_i, \tau_i, t, y_{i,t}) + \mathbf{1}[v < y_{i,t}]$$
  (in $2^{-10}$-nat units, clipped at `clip = 2816` $= 2.75$ nats, with $N$ drawn from 41-byte `BLAKE2b-512(seed | u32 t | u32 (v div 16) | byte 64)` via a 65,536-entry Gumbel table scaled by $\tau_i / 256$) satisfy $(G_i, K_i, E_i)$ and produce $\mathbf{b}_i$ for all $i$. The $+\mathbf{1}[v < y_{i,t}]$ term enforces strict lowest-token-ID tie-breaking, so exact gap `0` holds only for the lowest-ID argmax. For an $m$-token reply, $G_i$ bounds the sum of clipped gaps across 7 levels ($(m+128)\times\{0, 2^{-8}, \dots, 2^{-4}\}$ nats or unconstrained), $K_i$ bounds gaps exceeding $2.75$ nats across 3 levels ($\{0, 1+\lfloor m/1024 \rfloor, m\}$), and $E_i = 1$ iff the final token belongs to `stops` and has gap $< 0.5$ nat (`< 512` units), with $E_i = 0$ otherwise. At $\text{len}(Y_i) = \ell_i$ (as in both verified `limit = 1` proofs), $E_i = 0$ is valid (not truncated); a reply is marked `cut` iff $E_i = 0$ and $\text{len}(Y_i) < \ell_i$. At $G_i = K_i = E_i = 0$ with $\tau_i = 0$ and $\ell_i = 1$, every served token is the lowest-ID exact argmax of $F_{\text{FP}}(W_M; P_i)$.

Two semantic caveats built into $F_{\text{FP}}$ appear verbatim in every hybrid verifier `PASSED` output (`upstream:client/src/road/main.rs:405`):

1. State-space history truncation (`"state space drops old tokens"`): In `Mamba2.apply` (`upstream:lean/KL/EvalBf16Mixed.lean:42-76,125`), each Mamba-2 head tracks cumulative decay as $(R_t, J_t)$ starting from $R_0 = J_0 = 0$, updating $N = R_t + \operatorname{decayStep}(l_{t+1} + \lfloor 2^{20}\,\text{rate}\rfloor)$ (where $l_t$ is the head's logarithmic step `Mamba2.logSteps` and $\text{rate}$ is its binary log decay rate), $R_{t+1} = N \bmod 2^{51}$, and $J_{t+1} = J_t + \lfloor N / 2^{51} \rfloor$, so each unit of $J_t$ equals 8 octaves ($2^{51}/2^{48}$). Setting $r_t = \lfloor R_t / 2^{28}\rfloor$ and $w_j = l_j + r_j$, past position $j \le t$ contributes $2^{\lfloor w_j / 2^{20} \rfloor - 8(J_t - J_j)}\langle C_t, B_j \rangle$ when $J_t - J_j < 3$ and $0$ unconditionally when $J_t - J_j \ge 3$ (`decay_cutoff = 24` octaves). Keys decaying by 16 to 24 octaves are dropped regardless of value magnitude across both 1K and 8K context windows.
2. Silent internal floor and clamp excursions (`"floors and clamps go untold"`): In `hidden-bf16`, the `saturated` safeguard bit is reserved and never set (`upstream:guide/safeguards.md:20`, `functions/hybrid/FUNCTION.md:12,16,52`). Private `latent_gain`/`shared_gain` choices can push activations below `relu2`'s $2^{-13}$ floor or above its $2^{15}$ clamp (and Mamba-2 `dt_clamp = [-40, 32768]` or `g`/norm floors can clip) with zero signal emitted to the client verifier. Section 5 proves deterministic clamp exclusion for Ultra's rescaled `MixExperts` layers on all realizable post-RMSNorm inputs, whereas unverified gain choices on arbitrary models remain invisible to the verifier.

**Open-weight provenance paradox.** Neither $\mathsf{vk}$ nor $C_M$ embeds a checkpoint name. Secret-PRF $\mathsf{mode} = \mathsf{zk}$ hides weights, preventing external parties from linking $C_M$ to NVIDIA's checkpoint; `--published` drops weight hiding so an 8x H200 auditor can recompute $C_M$ from public weights.

### Dual-field IOP stack and anchored ROM soundness

FlashProve compiles a public-coin IOP [5] via BCS Fiat-Shamir [2, 5, 10] with BLAKE2b [3] proof-of-work, combining masked sum-checks [1], Johnson-regime Reed-Solomon proximity tests [16], and Spartan/Spark sparse linear-algebra delegation [9]. `prime128_binary128` pairs $\mathbb{F}_p$ (arithmetic sum-checks and weight sheets) with $\mathbb{F}_{2^{128}}$ (64-row binary roots fingerprinting bit-tables) and a late random 126-bit prime $q' \in (2^{125}, 2^{126})$ for exact dyadic BF16 remainder checks (`spec/PROTOCOL.md:5,53-55`, `spec/SECURITY.md:189`). Clients also verify two one-time commitment proofs (`keep/weights.proof`, ~8.23 MB; `keep/safeguard.proof`, ~0.63 MB) certifying valid BF16 formats and tying active copy openings to the master table.

In the ROM, upstream's Lean library proves two layered soundness inequalities. First, for an uncredited compiled BCS IOP with $q$ oracle queries, $s$ challenge draws, and $\text{proofs}$ submitted proofs, `FlashProve.Final.compilerSoundWithoutCredit` (`upstream:lean/Library/Face/Final/BareCompiled.lean:42-52`) bounds forging probability by
$$\varepsilon(s, q, \text{proofs}) = s \cdot \text{error.round} + \text{proofs} \cdot \text{error.total} + \text{error.string} + \mathrm{collisionError}\!\big(q + \text{proofs}\cdot(\text{queries} + 35n)\big).$$
Second, for the work-credited preprocessing argument over all five verifier schedules (`model`, `model-link`, `guard`, `guard-link`, `batch`) plus sampling error, `KL.Final.isPreprocessingArgument*` (`upstream:lean/KL/FinalTop.lean:126-220`) and `Cards.Thin.errorAt` (`upstream:lean/KL/Counted.lean:8-29`) bound $n$ proofs under $Q$ ROM queries by
$$\mathrm{indexedError}(Q) = \frac{Q}{2^{128}} + \frac{47}{2^{125}} + 2\cdot\mathrm{collisionError}(Q + 2^{55}) + \frac{1}{2^{250}} + \mathrm{setupError},$$
with per-proof work-credited schedule error `Cards.Thin.errorAt(total, q, n) = q / 2^128 + n * up(total) + collisionError(q + n * 2^49) + 2^-250 + stringError`. Acceptance of a kept key (`upstream:lean/KL/Entry.lean:162-163`) requires $\mathrm{credited}(R, T) \le 15 / 2^{124} \approx 2^{-120.093}$, where $\mathrm{credited}(R, T)$ adds $4 \cdot T.\mathrm{pair.sample}$ to the five work-credited schedule sums (each draw divided by $2^{\text{work}}$ and rounded up in $2^{-256}$ units) and adds $65 / 2^{132} \approx 2^{-125.98}$ when an index lookup is present.

On our audited 8-slot key (`run/ultra-1k-8.par`, `vk = fbb40e66...`, `security = 128`, `work = 23`), two independent accountants evaluate the same 8 programs (`proof`, `ranges`, `guard`, `link`, `guard-link`, and 3 indexes) with a 0.30-bit difference (`records/key-machine-C.log`):
- Lean `klv keep` computes exact per-move polynomial degrees `z.degrees` and exact `watchErr` sums, crediting each draw by $2^{\text{work}}$ and reporting `2^-121.23` (within the $2^{-120}$ acceptance threshold).
- Python `plan/audit` (`upstream:plan/audit/report.py:268`, `program.py:657-664`) reports worst-round worked error $2^{-129.99}$, combined worked error `2^-120.93`, and combined unworked error `2^-101.72` (summing raw round errors without $2^{-\text{bits}}$ work credit, giving a `19.21`-bit net work gain rather than `23.00` because `work = 23` applies to batch query openings while sum-check, binary-fold, chain, and fixed-matrix distance rounds carry 0 to 21 bits). Python `plan/audit` is intentionally 0.30 bits looser ($1.23\times$ larger error) than Lean `klv keep` because `plan/audit/sumchecks.py:52-58` adds `+1` degree padding (and `steep + steep // 2` on steep rounds), `plan/audit/messages.py:248` charges `12/9` client-value padding, and `plan/audit/program.py:660` adds `min(len(r.joins), 48)/coins` per round.

Evaluating concrete ROM security across composed proofs (`weights.proof`, `safeguard.proof`, optional `link`, and up to `proofs = 17,000` batches before copy rotation) using Lean's exact $\mathrm{collisionError}(n) \triangleq 8(n+1)(n+2)/2^{256}$ (`upstream:lean/Library/Face/TreeExtractor.lean:59`, doubled to $2\cdot\mathrm{collisionError}$ in $\mathrm{indexedError}$ at `lean/KL/PathsTight.lean:71`): at $Q = 2^{64}$ adversary oracle queries, the single-query grinding term is $Q / 2^{128} = 2^{-64}$, the per-proof work-credited sum is $17{,}000 \cdot 2^{-121.23} \approx 2^{-107.18}$, and the collision term is $\mathrm{collisionError}(2^{64} + 2^{55}) \approx 2^{-124.99}$ ($2\cdot\mathrm{collisionError} \approx 2^{-123.99}$); at $Q = 2^{80}$ queries, $Q/2^{128} = 2^{-48}$, $\mathrm{collisionError}(2^{80} + 2^{55}) \approx 2^{-93.00}$, and $2\cdot\mathrm{collisionError} \approx 2^{-92.00}$.

Secret-PRF weight hiding combines a **computational-ROM PRF hybrid** with an **idealized statistical-distance bound** (`upstream:lean/KL/CardsHide.lean:13-17`, `spec/SECURITY.md:189-202`). First, `klq` confirms `hashes a batch up to 2^48: YES` (`17,408` batches/copy, `7,972` links audited), verifying that honest proving executes at most $2^{48}$ oracle queries per batch. Plugging this cap into `KL.CardsHide.leak` bounds total weight-hiding leakage under domain-separated BLAKE2b PRF streams in the ROM by $\le 2^{-148}$ for `batches <= 2^15` and $Q \le 2^{64}$ (capturing the computational PRF-to-uniform hybrid advantage $O(Q \cdot (\text{roots} + \text{leaves}) / 2^{256})$). Second, conditioned on uniform masks, the IOP is perfectly zero-knowledge except for exact-constraint masking over the random 126-bit prime $q'$ (integer-vs-modular distance plus composite-$q'$ probability $< 2^{-193}$), audited by `plan/audit` at $\le 2^{-187.0}$ (threshold $2^{-180}$). Outside points $z = 3 r^2$ (`spec/SECURITY.md:199`) miss the multiplicative subgroup of squares up to evaluation-domain size $n \le 2^{31}$, capping hiding proofs at 8 interleaved cards (`cards * r + k`).

### Formal threat model, trust boundaries, and non-guarantees

A malicious provider $\mathcal{P}^*$ ($Q$ ROM queries) controls GPUs, vLLM, the Python planner, the CUDA prover, and network delivery, and may substitute quantized or smaller models, drop experts, alter outputs, or behave honestly only on anticipated audit requests. Figure 2 partitions the pipeline across three verification tiers.

![Figure 2: End-to-End NemoFlash Proving Pipeline and Three-Tier Trust Boundary Schematic](figures/fig2_architecture_tcb.pdf)

**Figure 2.** *End-to-end NemoFlash pipeline and three-tier trust boundaries. The converter and 8x H200 prover (B1 to B5, two-pass `addStates`) sit outside soundness. Tier-2 soundness rests on Lean 4 `klv`, pure-Rust Aeneas `fv`, and their executable compilers (`Lean-to-C/clang`, `rustc`, Charon/Aeneas MIR check), with Machine-B verification taking `25.65 s` after ~5 h build + `vk` (~6 h with Lean replay). Tier-3 `--published` attribution (`1.04 h` warm / `3.84 h` fresh setup) adds both `run/ultra_ingest.py` (patch `0026`) and untested `run/ultra_files.py` (patch `0027`) to the auditor's TCB.*

Five explicit non-guarantees bound this model: (1) no formal prompt-privacy theorem (`--published` hides neither weights nor prompts, and while Merkle receipts prevent direct inspection of co-tenant receipts, shared batch proofs carry no proved prompt-hiding guarantee); (2) no coverage of serving stacks, PyTorch/vLLM rounding, external guardrails (only the stand-in placeholder ran here), or silent internal floor/clamp/state-drop behavior beyond $F_{\text{FP}}$; (3) provider-enforced `proofs = 17,000` copy rotation (exceeding it weakens hiding, not soundness); (4) no cherry-picking protection without commit-before-sample transcript signing (Section 7); and (5) unlisted key status with pending `readable/`, `../SUMS`, and external third-party audits.

---

## 4. Scaling FlashProve past 400B: bounds B1 to B5, two-pass CUDA `addStates`, and Lean 4 re-proofs

Addressing **RQ1** (formal-verification scaling past 400B in native BF16), Ultra scales Super's exact block kinds by 4.55x in committed backbone parameters (549.31B vs. 120.67B) and 4.49x in active parameters (54.99B vs. 12.23B). Routed experts comprise 515.40B parameters (93.83% of the backbone, 128.8 GB/card across 48 MoE layers on 8 cards), forcing layer-by-layer host-RAM streaming on every batch. Table 4 maps all five upstream BF16 hybrid bounds (B1 to B5) broken by Ultra and their widenings across our 27-patch fork (`23533063368f5e9a627ba44c50f2dce65a63660d`, tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`; complete 27+1 list in Table A.1).

**Table 4. Nemotron 3 Super versus Ultra against upstream FlashProve v0.20.0 BF16 hybrid bounds and fork widenings (B1 to B5).**

| Dimension / bound | Super (120B-A12B) [26] | Ultra (550B-A55B) [27] | Upstream v0.20.0 limit [33] | Fork `UltraWide` limit [34] |
| --- | ---: | ---: | --- | --- |
| Backbone params (MTP excluded) | 120.67B | 549.31B (`1,098.62 GB` BF16) | $51 \times 26.1\text{B}$ ($1.33\text{T}$) | Unchanged |
| Active params / token | 12.23B | 54.99B | Fits | Unchanged |
| Blocks (Mamba-2 / MoE / NoPE Attn) | 88 (40 / 40 / 8) | 108 (48 / 48 / 12) | Grouped into layers | Unchanged |
| **B1:** FlashProve layers* | 48 | 60 (36 `ME`, 12 `M`, 12 `*E`) | $\le 48$ (Python; Lean 96) | $\le 64$ (patch `0008`, Python) |
| `d_model` / vocab (untied) | 4,096 / 131,072 | 8,192 / 131,072 | $< 2^{14}$ / $2^{17}$ | Unchanged |
| Attn Q / KV heads / `head_dim` | 32 / 2 / 128 (NoPE) | 64 / 2 / 128 (NoPE) | Fits | Unchanged |
| **B2:** Mamba-2 heads $\times$ `head_dim` | $128 \times 64$ (8,192) | $256 \times 64$ ($2^{14}$) | `heads < 256`; $d_{\text{inner}} < 2^{14}$ | `heads <= 256`, `members < 256`, $d_{\text{inner}} \le 2^{14}$ (`0009`, `0011`) |
| **B3:** Mamba-2 groups / heads per group | 8 / 16 | 8 / 32 (norm width 2,048) | $\le 16$ / group | $\le 32$ / group in bf16 (`0010`, `0011`) |
| Routed experts / top-$k$ / latent | 512 / 22 / 1,024 | 512 / 22 / 2,048 | $\le 1024$ / $\le 32$ / $\le 2^{11}$ | Unchanged |
| **B4:** Shared expert hidden (`relu2`) | 5,376 | 10,240 | $\le 2^{13}$ (8,192) | $\le 2^{14}$ (16,384; `0012`, `0013`) |
| **B5:** Expert hidden / rows per card | 2,688 / 172,032 | 5,120 / 327,680 (64/card) | $\le 2^{13}$ / $\le 2^{18}$ | $\le 2^{13}$ / $\le 2^{19}$ (524,288; `0014`, `0015`) |

*Table 4 footnote: (*) `ME` = Mamba-2 + MoE, `M` = standalone Mamba-2, `*E` = NoPE Attention + MoE. Ultra's 11,215,609,856-parameter MTP head is excluded. Computed from NVIDIA's pinned `config.json` [27] via `tools/nemotron_params.py` [34].*

### Lifting depth, Mamba-2 width, and expert row bounds (B1, B2, B5)

Depth (B1, patch `0008`) was a Python-only ceiling (`takes.py`, 48 to 64; Lean allowed 96). Per-card expert rows (B5, patches `0014` and `0015`) hit 327,680 against $2^{18}$; code audit confirmed 64-bit `i64` indexing in `functions/exact/product.cu`, 32-bit offsets under $2^{32}$ ($6.7 \times 10^8$/card), and only non-refusing heuristics at $2^{19}$, allowing Python and non-theorem `cards` guards to move to $2^{19}$ rows/card (`ULTRA_WIDE`).

For Mamba-2 width (B2, patches `0009` and `0011`), auditing `scan*.{py,cu,cuh}` showed no 14-bit channel sentinel sat behind $d_{\text{inner}} < 2^{14}$ (`WHOLE_BITS = 14` bounds B/C magnitudes; `seat` already reached 511 from 193 heads upward). In `functions/hybrid/scan_steps.cu`, `REQUIRE(s.heads < 256)` guarded `findSteps`, which has `__launch_bounds__(256)` and launched `heads / 32 * 32 + 32` threads (288 at 256 heads) only to pad seats past $2 \cdot \text{heads}$; since `roundUp(512, 128) = 512 = 2 * 256`, clamping the launch width to `std::min(s.heads / 32 * 32 + 32, 256)` covers all 256 heads cleanly. In Lean, patch `0009` widened `Scan.ok` to `K.heads <= 256 /\ K.members < 256`, relaxed internal helper `MixScanTop.wide` from `< 2^14` to `<= 2^14` (`total.size` already used `.le`), and updated 8 proof scripts to project `K.members < 256`.

### Two-pass modular `addStates` for 32 heads per group (B3)

Ultra's 32 heads per group broke `addStates` (`functions/hybrid/scan_folds.cu`, `own <= OWN * TEAMS = 16`). Splitting 8 groups of 32 into 16 groups of 16 was rejected because FlashProve ties Mamba's gated group-RMSNorm width to `members * 64`, which would alter norm semantics. Doubling `TEAMS` from 4 to 8 scales `partial[TEAMS][TEAMS][2][32]` quadratically and doubles per-pass signed accumulation. Patch `0010` instead launches two stream-serialized 16-member passes on `c.stream` with `blockDim = 32 * TEAMS = 128` threads per cooperative thread array (CTA, `__launch_bounds__(128)`) and `gridDim = (STATES/32, live, s.slots) = (4, live, s.slots)`.

#### Proposition 1 (Two-pass modular `addStates` exactness, limb safety, and Hopper static shared-memory feasibility)

*In `functions/hybrid/scan_folds.cu` (patch `0010`), let $M = \text{own} = \text{heads}/\text{groups} \in \{2, 4, \dots, 32\}$, let $q$ be the drawn prime modulus (`MOD_Q`), and fix $\text{OWN} = 4$, $\text{TEAMS} = 4$, $\text{PASSES} = 2$, $\text{WINDOWS} = 3$, launching `blockDim = 128` threads/CTA. For each active entry $(t, g, k)$ ($k \in \{0, \dots, 127\}$), let $A_m(t, g, k) = \sum_{r=0}^3 w_{m,r} 2^{32r} \in \mathbb{Z}$ be member $m$'s exact signed multi-word contribution (`scan_model.py:225-232`). Partition $\{0, \dots, M-1\} = I_0 \sqcup I_1$ with $I_0 = \{0, \dots, \min(16, M)-1\}$ and $I_1 = \{16, \dots, M-1\}$. Then two-pass stream-serialized `addStates` (`base` $\in \{0, 16\}$ on `c.stream`) satisfies:*

1. *(Exact equivalence modulo $q$)* *With $w_r^{(p)} = \sum_{m \in I_p} w_{m,r}$, zero-padded loads for `member >= s.own`, overwrite on pass 0 (`base == 0`), and $\mathbb{F}_q$ accumulation on pass 1 (`base == 16`),*
   $$\text{out}[t, g, k] \;=\; \text{joined}\!\big(w^{(0)}\big) +_{\mathbb{F}_q} \text{joined}\!\big(w^{(1)}\big) \;\equiv\; \sum_{m=0}^{M-1} A_m(t, g, k) \pmod q.$$
2. *(Signed `i64` carry headroom)* *Because $|I_p| \le 16$ per pass, every limb obeys upstream's $|w_r^{(p)}| \le 2^{63}-1$ bound, and the high carry word passed to `reduceSigned` (`prover/prime.h:59-63`) satisfies $|\text{high} \gg 64| \le 2^{31} + 1 < 2^{32} \ll 2^{58}$ (26 bits of margin).*
3. *(Hopper `sm_90a` static shared-memory feasibility)* *Two-pass `addStates` uses $45,056\text{ B} = 44.0\text{ KiB} \le 48\text{ KiB}$ static `__shared__` memory per CTA, fitting within Hopper's `48 KiB` default static shared-memory compilation and launch ceiling without dynamic-smem refactoring. Single-pass $\text{TEAMS} = 8$ scales `partial` $4\times$ to $118,784\text{ B} = 116.0\text{ KiB} > 48\text{ KiB}$, which fails static `__shared__` launch on Hopper unless refactored to `extern __shared__` with `cudaFuncSetAttribute`; even after dynamic-smem refactoring against Hopper's `227 KiB` usable smem per streaming multiprocessor (SM), `116.0 KiB` caps concurrency at $\lfloor 227/116 \rfloor = 1$ CTA/SM, whereas `44.0 KiB` yields a shared-memory-only theoretical upper bound of $\lfloor 227/44 \rfloor = 5$ CTAs/SM (actual achieved occupancy also depends on register usage, which is unrecorded).*

*Proof.* (1) Each member's key load depends solely on $(t, g, m)$ and $B$, with `int4{}` zeros for `member >= s.own`. Inside `joined` (`scan_folds.cu:50-53`), $\text{low} = \text{i128}(w_0) + (\text{i128}(w_1) \ll 32)$ and $\text{high} = \text{i128}(w_2) + (\text{i128}(w_3) \ll 32) + (\text{low} \gg 64)$, and `reduceSigned((u128)high << 64 | (u64)low, high >> 64)` computes $\big((\text{u64})\text{low} + (\text{u64})\text{high}\cdot 2^{64} + (\text{high}\gg 64)\cdot 2^{128}\big) \bmod q$. By exact base-$2^{64}$ two's-complement decomposition, $(\text{u64})\text{low} + (\text{low}\gg 64)\cdot 2^{64} = w_0 + w_1 2^{32}$ and $(\text{u64})\text{high} + (\text{high}\gg 64)\cdot 2^{64} = w_2 + w_3 2^{32} + (\text{low}\gg 64)$; multiplying the second by $2^{64}$ and adding cancels $(\text{low}\gg 64)\cdot 2^{64}$ identically, leaving $\sum_{r=0}^3 w_r 2^{32r}$. Stream serialization on `c.stream` guarantees inter-pass global-memory visibility (with inactive groups zeroed via `cudaMemsetAsync` beforehand), so linearity of $\pi_q : \mathbb{Z} \to \mathbb{F}_q$ yields $\pi_q(\sum_r w_r^{(0)} 2^{32r}) +_{\mathbb{F}_q} \pi_q(\sum_r w_r^{(1)} 2^{32r}) = \pi_q(\sum_{m=0}^{M-1} A_m(t, g, k))$.
(2) With $|w_r| \le 2^{63} - 1$, $|\text{low}| \le (2^{63} - 1)(1 + 2^{32}) < 2^{95} + 2^{63}$. Because signed two's-complement arithmetic right shift rounds negative integers toward $-\infty$ ($\lfloor \text{low}/2^{64} \rfloor$), $|\text{low} \gg 64| \le 2^{31} + 1$. Substituting into `high` gives $|\text{high}| \le (2^{63} - 1)(1 + 2^{32}) + 2^{31} + 1 < 2^{95} + 2^{64}$, whence $|\text{high} \gg 64| \le 2^{31} + 1 < 2^{32} \ll 2^{58}$.
(3) With `Weighed` $= 48\text{ B}$, `int` $= 4\text{ B}$, and `longlong2` $= 16\text{ B}$, $\text{Smem}(\text{TEAMS}) = (4\,\text{TEAMS})\cdot 32 \cdot 48 + 32 \cdot 32 \cdot 4 + \text{TEAMS}^2 \cdot 2 \cdot 32 \cdot 16 = 6144\,\text{TEAMS} + 4096 + 1024\,\text{TEAMS}^2\text{ B}$. Thus $\text{Smem}(4) = 24,576 + 4,096 + 16,384 = 45,056\text{ B} = 44.0\text{ KiB} \le 48\text{ KiB}$, whereas $\text{Smem}(8) = 49,152 + 4,096 + 65,536 = 118,784\text{ B} = 116.0\text{ KiB} > 48\text{ KiB}$, exceeding Hopper's static `__shared__` limit and capping dynamic-smem concurrency at $\lfloor 227/116 \rfloor = 1$ CTA/SM versus the `44.0 KiB` smem-only upper bound $\lfloor 227/44 \rfloor = 5$ CTAs/SM. $\square$

Patch `0024` (`tests/ultra_scan.py`) verified CPU scan inputs at 256 live heads. Empirical GPU coverage of two-pass `addStates` is currently restricted strictly to the `own = 32` path executed inside both Lean-verified 8-slot proofs; standalone GPU boundary tests (`tests/scan_calls.py` across `OWN` $\in \{2, 4, 16, 18, 30, 32\}$), `compute-sanitizer` racecheck/memcheck, `ptxas -v` register counts, achieved occupancy, and 1-pass vs. 2-pass latency benchmarks are unrecorded.

### Shared expert width and Lean dyadic budget slack (B4)

#### Proposition 2 (Lean 4 `MixExpertsTotal.total.size` bound preservation and slack)

*Let $E = (\text{pool}, \text{chosen}, \text{latent}, \text{picked}, \text{shared}) \in \mathbb{N}^5$ satisfy widened `Experts.ok` (`lean/KL/MixExperts.lean:14`, patch `0012`): $0 < \text{chosen} \le \text{pool} \le 1024$, $\text{chosen} \le 32$, $0 < \text{latent} \le 2^{11}$, $0 < \text{picked} \le 2^{13}$, $0 < \text{shared} \le 2^{14}$, $32 \mid \text{shared}$. For the exact unreduced MoE update $P.\text{update } w\, X\, t\, d \in \mathbb{Z}$ in `MixExpertsTotal.total.size` (`MixExpertsTotal.lean:163`), where $|\text{lift}| \le 2^{56}$, $|\text{square } y| \le 2^{30}$, and `Short` terms satisfy $|x| \le 2^{128}$:*

1. *(Dyadic ceiling preserved)*
   $$\big|P.\text{update } w\, X\, t\, d\big| \;\le\; \underbrace{\text{latent}\cdot 2^{256}}_{\le\, 2^{267}} \;+\; \underbrace{|\text{lift}|\cdot\text{shared}\cdot|\text{square}|\cdot 2^{128}}_{\le\, 2^{228}} \;=\; 2^{267} + 2^{228} \;<\; 2^{268} \;\le\; 2^{272}.$$
2. *(4-bit coarse overall and 43.95-bit shared-term slack)* *Against $2^{272}$, the coarse bound $2^{268}$ leaves $\log_2(2^{272}/2^{268}) = 4$ bits of headroom ($5 - \log_2(1 + 2^{-39}) \approx 5.0000$ bits exact). Holding the latent term at $2^{267}$, the remaining budget $B_{\text{rem}} = 2^{272} - 2^{267} = 31 \cdot 2^{267}$ exceeds the widened shared term $2^{228}$ by*
   $$\log_2\!\left(\frac{2^{272} - 2^{267}}{2^{228}}\right) \;=\; 39 + \log_2(31) \;\approx\; 43.9542\text{ bits}$$
   *(44.63 bits at Ultra's exact $\text{shared} = 10,240 = 5 \cdot 2^{11}$), while the shared term sits 39 bits below the latent term and 44 bits below $2^{272}$.*
3. *(Contrast with 0-bit `picked` slack and late-prime soundness)* *In `MixExpertsTotal.lean:115`, `picked` $\le 2^{13}$ saturates $2^5 \cdot 2^{75} \cdot 2^{13} \cdot 2^{30} \cdot 2^{128} = 2^{251}$ with 0 bits of slack (Ultra's 5,120 stays inside). Because any two bounded updates satisfy $|P.\text{update}| < 2^{268}$ (and $\le 2^{272}$ coarsely), their nonzero integer discrepancy $\Delta \ne 0$ satisfies $|\Delta| < 2^{269}$ (and $|\Delta| \le 2^{273}$ from the coarse ceiling), admitting at most $\lfloor 273/125 \rfloor = 2$ distinct prime divisors $q' \in (2^{125}, 2^{126})$ and preserving late random-prime remainder soundness identically.*

*Proof.* (1) By the triangle inequality on `P.update` (`MixExperts.lean:33`), $|P.\text{update}| \le 2^{11}\cdot 2^{128}\cdot 2^{128} + 2^{56}\cdot 2^{14}\cdot 2^{30}\cdot 2^{128} = 2^{267} + 2^{228} < 2^{268} \le 2^{272}$, so Lean's `norm_num` closes unchanged. (2) Direct base-2 logarithms: $\log_2(2^{272}/2^{268}) = 4$, $\log_2((2^{272}-2^{267})/2^{228}) = 39 + \log_2(31) = 43.954196\dots$; substituting $5 \cdot 2^{11}$ adds $\log_2(8/5) \approx 0.6781$ bits to reach $44.6323$ bits. (3) $5+75+13+30+128 = 251$. By Part 1, $|\Delta| = |u_1 - u_2| \le |u_1| + |u_2| < 2^{269}$ (and $\le 2^{273}$ coarsely). If three distinct primes $> 2^{125}$ divided $\Delta \ne 0$, then $|\Delta| > 2^{375} > 2^{273}$, contradiction. $\square$

### Formal theorem chain, Lean 4 diff inventory, and mechanical replay

FlashProve's mechanized guarantees span three distinct Lean 4 layers (Table 5). Separating these layers clarifies what unlisted-key status (`vk = fbb40e66...`) covers and excludes, as well as the exact scope of the `../SUMS` halt and MIR equivalence check.

**Table 5. Three-layer formal theorem chain for NemoFlash's unlisted key (`vk = fbb40e66...`).**

| Formal layer | Mechanized scope | Key theorems (`upstream:path:line`) | Coverage on fork `2353306` and unlisted `vk` |
| --- | --- | --- | --- |
| `lean/KL/` (3,428 files) | Compiled BCS IOP ROM soundness, binding, hiding, and Lean verifier `klv` | `compilerSoundWithoutCredit` (`BareCompiled.lean:42`), `isPreprocessingArgument*` (`FinalTop.lean:126-220`), `credited_ok` (`Counted.lean:11`), `CardsHide.leak` (`CardsHide.lean:17`) | **Closed on fork:** replayed from scratch on two x86-64 hosts (`61ae5ca6...`, 3,428 files, 121,409 theorems, 0 `sorry`, standard axioms only). |
| `proved/FV/` (428 files + Aeneas `FV/Gen`) | Safe Rust `fv` accepts $\implies$ Lean verifier (`klv`) accepts for any key kept by `klv keep` + `klv seal` + `FV.lower` | `FV.verify_sound`, `FV.steps_sound`, `FV.klv_agrees`, `FV.commit_agrees`, `FV.head_id`, `FV.setup_unique` (`proved/FV/Top.lean:64-123`) | **Partially closed:** covers unlisted kept keys in principle (`proved/README.md:9`); all 428 Lean proofs, axioms, replay, unit tests, and Charon/Aeneas MIR check (`alike.sh`, Table B.1) passed. Upstream's pre-built `FV` proof does not cover our fork (patch `0025` updates `FV.Note.{mark,twinMark}` and `FV.sources`), and `proved/check.sh:100-101` halted at upstream `../SUMS` right before final stored-toy tests because fork binary hashes are absent from upstream `../SUMS`. Under `native` (`with fast/`), `alike.sh` excludes `fast/{par,simd,simd_clmul}.rs`. |
| `readable/` (listed-key bridge) | Connects `emit` (generates/seals listed keys directly from readable specs without `klv keep`) through `FV.lower` to `fv` | `Readable.Room.In.rust`, `Readable.Room.In.keyed`, `Readable.Room.Twins.keyed`, `Readable.pins_tie` (`readable/Emit/Guarantee.lean:18-111`) | **Not applicable / open:** applies only to `emit`-listed keys (`client/kits.txt`, `proved/programs.sums`, `run/lean.sums`). Ultra's key is unlisted (`klv keep`), and `readable/Mixed/{ScanShape,FormatWords}.lean` still expect 4-conjunct `Scan.ok`. |

Exactly 6 of 27 patches touch `.lean` files (`0009` to `0012`, `0014`, `0025`), editing 12 files in `lean/KL/` and 2 files in `proved/FV/` (Table 6). Zero files in `lean/Library/`, `lean/KL/Final*.lean`, `lean/KL/Keyed*.lean`, `lean/KL/Arch*.lean`, `lean/KL/Request*.lean`, `lean/KL/Eval*.lean`, or `lean-spec/` changed. Every top-level soundness theorem statement in `FinalTop.lean`, `BareCompiled.lean`, and `lean-spec/` is byte-identical to `c0b9013`, and all three lowering checksums (`FV.lower = 16664874762803081054`, `FV.lowerTwin = 6520822400312837870`, `FV.lowerJudge = 8059052028861321635`) stay unchanged; patch `0025` updates `FV.Note.{mark,twinMark}` and `FV.sources` so the fork refuses mismatched upstream verifier programs.

**Table 6. Complete diff of all `.lean` edits across the 27-patch fork relative to upstream `c0b9013`.**

| Patch | File and line | Symbol | Upstream (`c0b9013`) | Fork (`2353306`) | Consumer / theorem-read? | Polarity and effect |
| --- | --- | --- | --- | --- | --- | --- |
| `0009` | `lean/KL/MixScanRules.lean:22` | `Scan.ok` | `... /\ K.heads < 256` | `... /\ K.heads <= 256 /\ K.members < 256` | Yes (`limits`) | Precondition widening (`heads = 256` iff `groups >= 2`) |
| `0009` | `lean/KL/MixScanTop.lean:15` | `theorem wide` | `K.groups * K.frame.width < 2 ^ 14` | `K.groups * K.frame.width <= 2 ^ 14` | Yes (helper) | Internal weakening (`total.size` already used `.le`) |
| `0009` | 8 proof files (`MixScan*`, `MixLine`, `SaysHoused`, `MemberBf16*`) | Projections | Projected 4th conjunct `heads < 256` | Project 5th conjunct `members < 256` | Proof scripts only | No statement change; simplified 3 tactic terms |
| `0010` | `lean/KL/DslWalkFloats.lean:109` | `cards` (B3) | `S.heads <= 16 * S.groups` | `S.heads <= 32 * S.groups` | `def carded` (`kld check`); no theorem (`Walk.lean:34`) | Operational filter widening only |
| `0011` | `lean/KL/DslMember.lean:66` | `Dsl.sized` | `n "heads" <= 16 * n "groups"` | `<= (if scheme = .bf16 then 32 else 16) * n "groups"` | Yes (`Model.concrete`) | Class-membership widening (`bf16` only) |
| `0012` | `lean/KL/MixExperts.lean:14` | `Experts.ok` | `E.shared <= 2 ^ 13` | `E.shared <= 2 ^ 14` | Yes (`total.size`) | Precondition widening (`norm_num`, Prop. 2) |
| `0014` | `lean/KL/DslWalkFloats.lean:110` | `cards` (B5) | `S.pool / 8 * S.picked <= 2 ^ 18` | `S.pool / 8 * S.picked <= 2 ^ 19` | `def carded` (`kld check`); no theorem (`Walk.lean:34`) | Operational filter widening only |
| `0025` | `proved/FV/Exe/Lower.lean:16`, `Sources.lean:4` | `FV.Note.*`, `FV.sources` | Upstream `KL` marks and source hash | Fork `KL` marks and source hash | `rfl` binding | `FV.lower{,Twin,Judge}` checksums identical |

On 22 December 2026, `lean/tools/check.sh` passed from nothing on two separate Linux x86-64 machines (64 and 65 min, identical sum `61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55`, unarchived private logs, Table B.1), checking 3,428 files and 121,409 theorems (upstream `lean/RUNS.md:222` reported 121,410) on Lean 4.33.1 (`819816b2e0a3bf405af45ae5c7af2491d8f5bee6`) with zero `sorry` and only Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Zero named `theorem` or `lemma` declarations were deleted across all five `lean/KL/` patches (`0009` to `0012`, `0014`); `lean/tools/Axioms.lean:72-73` counts every environment constant satisfying `c.isTheorem = true`, including Lean-elaborator-synthesized auxiliary proof constants (such as `omega`/`decide`/equation lemmas). Patch `0009` simplified three proof terms (removing `Nat.le_mul_of_pos_left` and `omega` steps in `MixScanTop.lean` and `MixScanFill.lean`) while widening predicate bodies, shifting the count of Lean-synthesized internal constants by `-1` (the exact synthesized constant name is unrecorded because raw `.lake/check/axioms.*` dumps were not retained outside cluster scratch).

The Charon/Aeneas mid-level intermediate representation (MIR) equivalence check (`proved/alike.sh`, unarchived private log, Table B.1) verified byte-identical normalized MIR for `proved/src/lib.rs` between Charon's pinned nightly compiler and production `rustc` targets (`plain`, `fast`, `web`), excluding `kind.rs` and, for `fast` builds only, `fast/{par,simd,simd_clmul}.rs`. Two formal-closure gates remain open: adapting `readable/Mixed/{ScanShape,FormatWords}.lean` (for listed keys) and aligning `proved/check.sh` `../SUMS` plus running `python3 start.py test`.

---

## 5. Squared-ReLU gauge invariance under non-homogeneous converter semantics

Addressing **RQ2** (squared-ReLU gauge invariance under non-homogeneous fixed-window semantics), lifting bounds B1 to B5 exposed a converter refusal on NVIDIA's pinned Ultra checkpoint (`77df655d`) at layer 0: `layer0/rest/latent_gain: floor or clamp would change this model` (`upstream:functions/hybrid/experts_frame.py:53-68`). Patch `0020` (`run/setup.py --gains FILE`) could not rescue Ultra because `experts_frame.py:lowered()` still enforces constraints `(C1)` to `(C3)` below, which yield an empty feasible exponent interval on blocks 1, 3, and 5; neither verified proof invoked `--gains`.

### Definition 2: Exact Lean operator $\Phi_e$ and converter feasibility

In LatentMoE layer $l$ (checkpoint block $b$), let $g_{\text{norm}} \in \mathbb{B}_{16}^{8192}$ be RMSNorm weight, $W_{\text{fc1}} \in \mathbb{B}_{16}^{2048 \times 8192}$ be `fc1_latent_proj.weight`, and for routed expert $i \in \{0,\dots,511\}$ and neuron $j \in \{0,\dots,5119\}$, let $U_{i,j} \in \mathbb{B}_{16}^{2048}$ and $D_{i,j} \in \mathbb{B}_{16}^{2048}$ be row $j$ of up-projection $U_i$ and column $j$ of down-projection $D_i$.

1. *(Exact Lean operator $\mathrm{relu2}$ and $\Phi_e$, `upstream:lean/KL/EvalBf16MixedScalars.lean:8-17`, `EvalBf16Scalars.lean:60-65`)* For layer-wide binary gain exponent $e \in [-24, 24]$, FlashProve scales exact pre-activation $z_{i,j} = U_{i,j} \cdot x$ by $2^{-e}$, applies $\mathrm{relu2}(a) = b(a)^2$, and rescales output by $2^{2e}$:
   $$b(a) = \begin{cases} 0 & a < 0, \\ \lfloor 2^{20} a \rfloor / 2^{20} & 0 \le a < 2^{-13}, \\ \operatorname{midpoint}\!\big(2\cdot\operatorname{binWidth}(2^{-21}, a),\, a\big) & 2^{-13} \le a < 2^{15}, \\ 32760 = 2^{15} - 8 & a \ge 2^{15}, \end{cases} \qquad \Phi_e(U_{i,j}, D_{i,j}; x) = 2^{2e}\,\mathrm{relu2}\!\big(2^{-e}(U_{i,j}\cdot x)\big)\,D_{i,j},$$
   where $\operatorname{midpoint}(\delta, a) = (\lfloor a/\delta \rfloor + \tfrac{1}{2})\delta$ and $\operatorname{binWidth}(u, a)$ returns the least power-of-16 multiple $\delta \in \{u, 16u, 16^2 u, \dots\}$ satisfying $-2^{12} \le a/\delta < 2^{12}$ (`EvalBf16Scalars.lean:60-65`). On $[2^{-13}, 2^{15})$, $\operatorname{binWidth}(2^{-21}, a)$ steps at exact power-of-16 boundaries $\{2^{-13}, 2^{-9}, 2^{-5}, 2^{-1}, 2^3, 2^7, 2^{11}, 2^{15}\}$.
2. *(Converter feasibility and exponent selection, `upstream:functions/hybrid/experts_frame.py:53-70,121-125`)* In FP64, set
   $$\text{scale} = \sqrt{\frac{1}{2048}\sum_{r=0}^{2047}\|W_{\text{fc1}}[r,:] \odot g_{\text{norm}}\|_2^2}, \qquad s_{i,j} = \text{scale}\cdot\|U_{i,j}\|_2, \qquad d_{i,j} = \|D_{i,j}\|_2, \qquad T_{i,j} = s_{i,j}^2 d_{i,j},$$
   $s_{\max} = \max_{i,j} s_{i,j}$, $\text{reach} = 1.01\sqrt{2048\cdot 8192} = 4136.96$, and $\text{usual} = Q_{0.25, i}\!\big(\sum_{t=0}^{4799} T_{i,(t)}\big)$ (25th percentile over $i$ of the bottom $15/16$ sorted terms). Define the default exponent $e_{\text{def}} \triangleq \operatorname{clip}(\operatorname{frexp}(s_{\max})[1], -24, 24)$ (so unclamped $2^{e_{\text{def}}-1} \le s_{\max} < 2^{e_{\text{def}}}$). The converter steps $k$ downward from $|e_{\text{def}}|$ toward $0$ to choose the largest magnitude exponent $e = \operatorname{sgn}(e_{\text{def}})\cdot k$ preserving $g_{\text{norm}}$ under `(C1)`, and accepts the layer iff $e$ satisfies:
   - (C1, exact norm scaling) $\operatorname{bf16}(\operatorname{bf16}(g_{\text{norm}} \cdot 2^{-e}) \cdot 2^e) = g_{\text{norm}}$,
   - (C2, clamp safety) $s_{\max} \cdot \text{reach} < 2^{e + 15}$, and
   - (C3, faint-floor safety) $\text{faint}(e) \triangleq \max_i \sum_{j : s_{i,j} < 2^{e - 11}} T_{i,j} \le \text{usual} \cdot 2^{-12}$.

Constraint (C2) enforces a lower bound $e \ge e_{\text{clamp}}$, whereas (C3) enforces an upper bound $e \le e_{\text{faint}}$ because $\text{faint}(e)$ is non-decreasing in $e$ while $\text{usual}$ is fixed. Across 45 of 48 MoE blocks the interval is non-empty; in blocks 1, 3, and 5 (frame layers 0, 1, and 2), outlier rows force $e_{\text{clamp}} > e_{\text{faint}}$ by $2.47$ to $10.81$ orders of magnitude (Table 7, Figure 3a).

**Table 7. Converter feasibility clash and RFC 0018 rescaling parameters in Ultra blocks 1, 3, and 5 (45 other MoE blocks untouched).**

| Block (layer) | Raw $e_{\text{def}}$ | $e_{\text{clamp}}$ | $\text{faint}(e_{\text{clamp}})$ | $\text{usual} \cdot 2^{-12}$ | Excess ($\log_{10}$) | Target $e_{\text{new}}$ | Shift $q$ (`-2q` max) | Shifted pairs (% of 2.62M) | Table SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Block 1 (L0) | $-7$ | $-10$ | $1.23617 \times 10^{-16}$ | $1.91977 \times 10^{-27}$ | $10.81$ | $-23$ | $[-16, 0]$ ($+32$) | 7,570 (0.29%) | `2bc236b9...` |
| Block 3 (L1) | $-4$ | $-7$ | $5.60334 \times 10^{-14}$ | $1.16927 \times 10^{-24}$ | $10.68$ | $-20$ | $[-16, 0]$ ($+32$) | 72,094 (2.75%) | `87f1439f...` |
| Block 5 (L2) | $-3$ | $-6$ | $1.56427 \times 10^{-12}$ | $5.25936 \times 10^{-15}$ | $2.47$ | $-11$ | $[-8, 0]$ ($+16$) | 256,504 (9.78%) | `21f40e5a...` |
| **Total (48 blocks)** | n/a | n/a | n/a | n/a | n/a | n/a | Stride 4 | **336,168 (0.27% of 125.8M)** | 15/232 shards (`74.79 GB`) |

*Table 7 footnote: Raw clash diagnostics and 96/96 passing gain checks are recorded in private archive logs (Table B.1) [34]. Post-rescaling $e_{\text{new}} = \text{target}$ is asserted byte-for-byte on `weights/layer{0,1,2}/rest/latent_gain` (`run/ultra_ingest.py`).*

![Figure 3: Converter Exponent Clash and RFC 0018 Rescaling Dynamics](figures/fig3_rescaling_dynamics.pdf)

**Figure 3.** *Converter exponent clash and RFC 0018 resolution across Ultra blocks 1, 3, and 5. (a) On raw NVIDIA weights, clamp safety ($e \ge e_{\text{clamp}}$) and faint-floor safety leave an empty feasible interval ($\varnothing$); RFC 0018 pulls $\operatorname{frexp}(\max_{i,j} \widetilde{s}_{i,j})[1]$ down by 8 to 16 octaves to $e_{\text{new}} \in \{-23, -20, -11\}$ (pass) while preserving every converter term $\widetilde{T}_{i,j} = T_{i,j}$. (b) Rescaled outlier neuron counts (336,168 pairs = 0.27% of 125.8M; 0 across the other 45 MoE blocks), per-block stride-4 shift regimes $q$, and Proposition 3's three exact guarantees: zero mid-range drift on $[2^{-13}, 2^{15})$, deterministic post-RMSNorm clamp exclusion ($\ge 7.92\times$), and pre-square floor residual $< 2^{2(e_{\text{new}}-q)-32}\|D_{i,j}\|_2 \le 2^{2 e_{\text{def}} - 32}\|D_{i,j}\|_2$ strictly on $[0, 2^{-13})$.*

### Theorem 1: Degree-2 gauge invariance and bit-exact shard reversibility

Adapting cross-layer weight equalization [8] to non-gated $\text{ReLU}^2$ [13], RFC 0018 (patch `0026`, `run/ultra_ingest.py`) applies paired power-of-two shifts $(2^{q_{i,j}}, 2^{-2 q_{i,j}})$ to outlier pairs only.

#### Theorem 1 (Squared-ReLU degree-2 real and BF16 gauge invariance, term preservation, and reversibility)

*Let $(U_{i,j}, D_{i,j}) \in \mathbb{B}_{16}^{2048} \times \mathbb{B}_{16}^{2048}$ and $q_{i,j} \in \mathbb{Z}$. Set $\widetilde{U}_{i,j}[k] = \operatorname{bf16}(2^{q_{i,j}} U_{i,j}[k])$ and $\widetilde{D}_{i,j}[k] = \operatorname{bf16}(2^{-2 q_{i,j}} D_{i,j}[k])$. Assume every nonzero element maps into exact BF16 without overflow or subnormal rounding (for $q_{i,j} \le 0$, $|U_{i,j}[k]| \in [2^{-126 - q_{i,j}}, 2^{127}]$ and $|D_{i,j}[k]| \in [2^{-126}, 2^{127 + 2 q_{i,j}})$ suffice). Then:*

1. *(Mantissa preservation and invertibility)* *$\widetilde{U}_{i,j}[k] = 2^{q_{i,j}} U_{i,j}[k]$ and $\widetilde{D}_{i,j}[k] = 2^{-2 q_{i,j}} D_{i,j}[k]$ hold identically in $\mathbb{R}$ with unchanged sign and 7-bit mantissa (including $\pm 0.0$); inverse shifts $(-q_{i,j}, +2 q_{i,j})$ recover every `int16` word bit-for-bit.*
2. *(Real and unclamped-BF16 functional invariance)* *For all $x \in \mathbb{R}^{2048}$,*
   $$\max\!\big(\widetilde{U}_{i,j} \cdot x,\; 0\big)^2 \, \widetilde{D}_{i,j} \;=\; \max\!\big(U_{i,j} \cdot x,\; 0\big)^2 \, D_{i,j}.$$
   *In unclamped BF16 or FP32-accumulated arithmetic within normal binary range, scaling by $(2^{q_{i,j}}, 2^{-2 q_{i,j}})$ shifts only intermediate exponents and causes zero rounding-bit discrepancy.*
3. *(Converter term invariance and target acceptance)* *Under RFC 0018's stride-4 schedule $q_{i,j} = 0$ if $s_{i,j} = 0$, else $\min\big(0,\, 4\lfloor (\text{target} - \operatorname{frexp}(s_{i,j})[1])/4 \rfloor\big)$ (`ultra_ingest.py:70-74`), $\widetilde{s}_{i,j} = 2^{q_{i,j}} s_{i,j}$, $\widetilde{d}_{i,j} = 2^{-2 q_{i,j}} d_{i,j}$, and $\widetilde{T}_{i,j} = T_{i,j}$ for all $(i, j)$, so $\widetilde{\text{usual}} = \text{usual}$ is invariant and $\operatorname{frexp}(\widetilde{s}_{i,j})[1] \le \text{target}$. Further assume `(C1)` exact norm scaling and `(C3)` faint-floor safety hold at `target` (verified empirically for all 3 blocks in Table 7) and $e_{\text{def}} - \text{target} \in 4\mathbb{Z}_{>0}$. Then $\operatorname{frexp}(\max_{i,j}\widetilde{s}_{i,j})[1] = \text{target}$, `(C2)` holds automatically because $\max_{i,j}\widetilde{s}_{i,j}\cdot\text{reach} < 2^{\text{target}}\cdot 4136.96 < 2^{\text{target}+15}$, and untouched `experts_frame.py` selects $e_{\text{new}} = \text{target}$.*

*Proof.* (1) Multiplying normal $v = (-1)^s (1 + m \cdot 2^{-7}) 2^E$ by $2^k$ yields $(-1)^s (1 + m \cdot 2^{-7}) 2^{E+k}$, which is exact in $\mathbb{B}_{16}$ whenever biased exponent $(E + 127) + k$ stays in the normal range $1$ through $254$, so $\operatorname{bf16}(2^{-k}\operatorname{bf16}(2^k v)) = v$ bitwise (`ldexp(±0.0, k) = ±0.0`). `ultra_ingest.py` asserts exact FP64 and `int16` inverse equality on every word.
(2) For $c = 2^{q_{i,j}} > 0$, $\max((c U_{i,j})\cdot x, 0)^2 (c^{-2} D_{i,j}) = c^2 c^{-2} \max(U_{i,j}\cdot x, 0)^2 D_{i,j}$. In base-2 floating point within normal range, $\operatorname{fl}(2^k a \circ 2^k b) = 2^k \operatorname{fl}(a \circ b)$ ($\circ \in \{+, -\}$) and $\operatorname{fl}((2^k a)\cdot b) = 2^k \operatorname{fl}(a \cdot b)$ because significand alignment and tie-breaking depend only on exponent differences and significands; induction across dot product, squaring, and output product cancels all exponent shifts identically.
(3) By (1) and 1-homogeneity of $\|\cdot\|_2$, $\widetilde{T}_{i,j} = 2^{2 q_{i,j}} 2^{-2 q_{i,j}} s_{i,j}^2 d_{i,j} = T_{i,j}$, preserving sorted terms and $\text{usual}$. Writing $\Delta = \operatorname{frexp}(s_{i,j})[1] - \text{target} = 4m + r$ ($r \in \{1, 2, 3, 4\}$) when $\Delta > 0$ gives $q_{i,j} = -4(m+1)$ and $\operatorname{frexp}(\widetilde{s}_{i,j})[1] = \text{target} - (4 - r) \le \text{target}$, with equality when $4 \mid \Delta$. Since the raw maximum attains $e_{\text{def}}$ and $e_{\text{def}} - \text{target} \in \{16, 16, 8\} \subset 4\mathbb{Z}_{>0}$, $\operatorname{frexp}(\max_{i,j}\widetilde{s}_{i,j})[1] = \text{target}$ and $\max_{i,j}\widetilde{s}_{i,j} < 2^{\text{target}}$, so $\max_{i,j}\widetilde{s}_{i,j}\cdot\text{reach} < 2^{\text{target}}\cdot 4136.96 < 2^{\text{target}+15}$, satisfying `(C2)`. Together with the hypothesized `(C1)` and `(C3)` feasibility at `target`, `experts_frame.py` selects $e_{\text{new}} = \text{target}$. $\square$

### Proposition 3: Stride-4 exact mid-range homogeneity, deterministic clamp exclusion, and pre-square floor residual under $\Phi_e$

Because FlashProve's $\Phi_e$ (Definition 2) applies a fixed pre-square floor below $2^{-13}$ and clamp at $2^{15}$, analyzing rescaling inside the proved circuit requires exact Lean operator semantics (`EvalBf16MixedScalars.lean:8-17`) alongside the upstream RMSNorm projection.

#### Proposition 3 (Exact stride-4 mid-range homogeneity, post-RMSNorm clamp exclusion, and pre-square floor residual under $\Phi_e$)

*Consider a rescaled MoE layer moving from raw $e_{\text{def}}$ to $e_{\text{new}} = \text{target} < e_{\text{def}}$ with $\Delta e \triangleq e_{\text{def}} - e_{\text{new}} \in 4\mathbb{Z}_{>0}$ and stride-4 shifts $q_{i,j} \in [-\Delta e, 0] \cap 4\mathbb{Z}$. Let $e_{\text{eff}}(q_{i,j}) \triangleq e_{\text{new}} - q_{i,j} \in [e_{\text{new}}, e_{\text{def}}]$, and for pre-activation $z = U_{i,j}\cdot u > 0$, write $a = 2^{-e_{\text{eff}}(q_{i,j})} z$. Then:*

1. *(Effective exponent and exact stride-4 mid-range homogeneity)* *$\Phi_{e_{\text{new}}}(\widetilde{U}_{i,j}, \widetilde{D}_{i,j}; u) = \Phi_{e_{\text{eff}}(q_{i,j})}(U_{i,j}, D_{i,j}; u)$. For every integer $m \in \mathbb{Z}$ and every $a \in [2^{-13}, 2^{15})$ such that $2^{4m} a \in [2^{-13}, 2^{15})$,*
   $$\mathrm{relu2}(2^{4m} a) \;=\; 2^{8m}\,\mathrm{relu2}(a).$$
   *Because both $\Delta e \in \{16, 16, 8\}$ and every $q_{i,j}$ are multiples of 4, $\Phi_{e_{\text{new}}}(\widetilde{U}_{i,j}, \widetilde{D}_{i,j}; u) = \Phi_{e_{\text{def}}}(U_{i,j}, D_{i,j}; u)$ holds **identically** whenever both $2^{-e_{\text{eff}}} z$ and $2^{-e_{\text{def}}} z$ lie in $[2^{-13}, 2^{15})$ (zero mid-range quantization drift).*
2. *(Deterministic clamp exclusion on all realizable post-RMSNorm inputs)* *In `MixExperts` (`upstream:lean/KL/EvalBf16Blocks.lean:27-30`, `EvalBf16Scalars.lean:24-28`, `EvalBf16Mixed.lean:110-115`), `RMSNorm.apply` multiplies any input $x \in \mathbb{R}^{8192}$ by $\rho = \operatorname{sqrtRatio}(8192, \|x\|_2^2 + \varepsilon/2^{64})$, which truncates strictly downward, before projecting through `fc1_latent_proj` (folded into `scale` in Definition 2) and rounding each coordinate to BF16 to form $u \in \mathbb{B}_{16}^{2048}$. Up to the negligible subnormal rounding term $2^{-e_{\text{new}}}\|\widetilde{U}_{i,j}\|_2 \cdot \sqrt{2048}\cdot 2^{-134}$ (from at most $2^{-134}$ per coordinate on $\|u\|_2$), every neuron (both unshifted $q_{i,j} = 0$ and shifted $q_{i,j} < 0$) satisfies*
   $$\big|\widetilde{U}_{i,j} \cdot (2^{-e_{\text{new}}} u)\big| \;\le\; 2^{-e_{\text{new}}}\|\widetilde{U}_{i,j}\|_2 \|u\|_2 \;<\; 2^{-e_{\text{new}}}\widetilde{s}_{i,j}\cdot\text{reach} \;<\; \text{reach} = 4136.96 \;<\; \frac{2^{15}}{7.92}.$$
   *Hence **no neuron can saturate the $2^{15}$ clamp on any realizable post-RMSNorm input** ($\ge 7.92\times$ margin). Only on unconstrained abstract vectors $u \in \mathbb{R}^{2048}$ does the algebraic clamp boundary of unshifted neurons shift down by $\Delta e$ octaves (16 in blocks 1 and 3; 8 in block 5).*
3. *(Pre-square floor residual strictly on $[0, 2^{-13})$)* *Whenever $0 \le a = 2^{-e_{\text{eff}}(q_{i,j})} z < 2^{-13}$, pre-square flooring satisfies $0 \le a^2 - \mathrm{relu2}(a) < 2^{-32}$, yielding the exact unscaled floor-zone error bound*
   $$\Big\|\Phi_{e_{\text{new}}}(\widetilde{U}_{i,j}, \widetilde{D}_{i,j}; u) - z^2 D_{i,j}\Big\|_2 \;<\; 2^{2(e_{\text{new}} - q_{i,j}) - 32}\|D_{i,j}\|_2 \;\le\; 2^{2 e_{\text{def}} - 32}\|D_{i,j}\|_2.$$
   *The layer output factor $2^{2 e_{\text{new}}}$ cancels the up to $2^{32}$ amplification from $\widetilde{D}_{i,j} = 2^{-2 q_{i,j}} D_{i,j}$, so worst-case floor-zone residual never exceeds that of the refused exponent $e_{\text{def}}$ (and for unshifted neurons drops by $2^{2\Delta e}$).*

*Proof.* (1) Substituting $\widetilde{U}_{i,j} = 2^{q_{i,j}} U_{i,j}$ and $\widetilde{D}_{i,j} = 2^{-2 q_{i,j}} D_{i,j}$ into Definition 2(1) gives $2^{2 e_{\text{new}}}\mathrm{relu2}(2^{-(e_{\text{new}}-q_{i,j})} z)(2^{-2 q_{i,j}} D_{i,j}) = \Phi_{e_{\text{eff}}(q_{i,j})}(U_{i,j}, D_{i,j}; u)$. On $[2^{-13}, 2^{15})$, $\operatorname{binWidth}(2^{-21}, a)$ equals the unique $2^{-21}\cdot 16^k$ satisfying $a \in [2^{4k-13}, 2^{4k-9})$ ($k \in \{0,\dots,6\}$). Multiplying $a$ by $2^{4m}$ shifts $k \mapsto k + m$ whenever $2^{4m} a \in [2^{-13}, 2^{15})$, so $\operatorname{binWidth}(2^{-21}, 2^{4m} a) = 2^{4m}\operatorname{binWidth}(2^{-21}, a)$. Writing $\delta = 2\operatorname{binWidth}(2^{-21}, a)$, we obtain $b(2^{4m} a) = (\lfloor (2^{4m} a)/(2^{4m}\delta) \rfloor + \tfrac{1}{2})(2^{4m}\delta) = 2^{4m} b(a)$, and squaring gives $\mathrm{relu2}(2^{4m} a) = 2^{8m}\mathrm{relu2}(a)$. Choosing $4m = e_{\text{def}} - e_{\text{eff}} \in 4\mathbb{Z}_{\ge 0}$ cancels all mid-range discrepancy.
(2) Because `sqrtRatio` rounds downward, $\rho \le \sqrt{8192}/\|x\|_2$ strictly, giving $\|x\rho\|_2 \le \sqrt{8192}$. By Cauchy-Schwarz on each row $r \in \{0,\dots,2047\}$ of the exact projection $\text{proj}_r = \langle W_{\text{fc1}}[r,:]\odot g_{\text{norm}}, x\rho \rangle$, $|\text{proj}_r| \le \|W_{\text{fc1}}[r,:]\odot g_{\text{norm}}\|_2\sqrt{8192}$, so $\|\text{proj}\|_2 \le \sqrt{2048\cdot 8192}\,\text{scale} = 4096\,\text{scale}$. Rounding each normal coordinate to BF16 multiplies magnitude by at most $1 + 2^{-8} = 1.00390625 < 1.01$ (subnormal rounding adds at most $2^{-134}$ per coordinate), yielding $\|u\|_2 < 1.01\cdot 4096\,\text{scale} = \text{reach}\cdot\text{scale}$ (up to $\sqrt{2048}\cdot 2^{-134}$). Applying Cauchy-Schwarz to any rescaled neuron $\widetilde{U}_{i,j}$ (where $\widetilde{s}_{i,j} = \text{scale}\cdot\|\widetilde{U}_{i,j}\|_2 < 2^{e_{\text{new}}}$ by Theorem 1(3)) yields $|\widetilde{U}_{i,j}\cdot(2^{-e_{\text{new}}} u)| < 2^{-e_{\text{new}}}\widetilde{s}_{i,j}\cdot\text{reach} < 4136.96 < 2^{15}/7.92$.
(3) For $0 \le a < 2^{-13}$, $b(a) = \lfloor 2^{20} a \rfloor / 2^{20}$ satisfies $0 \le a - b(a) < 2^{-20}$ and $a + b(a) \le 2a < 2^{-12}$, whence $0 \le a^2 - \mathrm{relu2}(a) = (a - b(a))(a + b(a)) < 2^{-20}\cdot 2^{-12} = 2^{-32}$ (`upstream:functions/hybrid/FUNCTION.md:16`). Scaling by $2^{2 e_{\text{eff}}} D_{i,j}$ and taking the Euclidean norm yields $2^{2(e_{\text{new}}-q_{i,j})}(a^2 - \mathrm{relu2}(a))\|D_{i,j}\|_2 < 2^{2(e_{\text{new}}-q_{i,j})-32}\|D_{i,j}\|_2 \le 2^{2 e_{\text{def}} - 32}\|D_{i,j}\|_2$. $\square$

Proposition 3 explains why RFC 0018's stride-4 schedule was mathematically sound beyond converter feasibility: stride 4 aligns shifted activations with `binWidth`'s power-of-16 bin lattice, guaranteeing zero mid-range quantization drift, while `(C2)` rules out clamp saturation deterministically on all realizable inputs. One residual risk remains analytically open for shifted neurons ($q_{i,j} < 0$): 15/15 bit-exact `int16` shard reversibility (Theorem 1(1)) already guarantees every modified weight stayed inside normal biased BF16 exponents $[1, 254]$ (so every shifted $\widetilde{D}_{i,j}$ word had pre-rescaling biased exponent $\le 254 + 2q_{i,j} \le 222$ in blocks 1 and 3 and $\le 238$ in block 5), yet $\widetilde{D}_{i,j}$ still scales up by up to $2^{32}$, so verifying intermediate BF16/FP32 exponent headroom in downstream accumulations requires the exact empirical min/max post-rescaling weight exponent histogram across the cluster-stored 15 derived shards (`1,376,944,128` modified words), which awaits RFC 0008. Because FlashProve emits `"floors and clamps go untold"` (Section 3), any floor crossings or hypothetical overflow inside the proved circuit remain invisible from proof verification alone.

### Empirical checks, coverage gaps, and attribution TCB

Across NVIDIA's 232-shard checkpoint (derived manifest `d3fd8314...`, unarchived private logs, Table B.1), `ultra_ingest.py` modified 336,168 pairs (`1,376,944,128` BF16 words across 15 shards, `74.79 GB`; 217 shards linked untouched) with zero exact-zero weights among shifted words, recovering NVIDIA's published SHA-256 on 15/15 shards including safetensors headers and passing all 96 gain checks. Unclamped PyTorch BF16 evaluation across 4,097 prompts $\times$ 131,072 vocab ($537,001,984$ logits, unarchived private log) showed 0 bit differences (consistent with Theorem 1(2) in normal range), though 4,096 prompts came from 12 synthetic templates spanning 20 distinct argmax tokens and shifted-neuron activation frequency is unrecorded. In FlashProve's actual `reference/bf16_mixed.py` (unarchived private log), empirical testing covered **only one 30-token prompt in block 1**: all 131,072 final logits matched (0 diffs), while 1,385,209 of 3,379,200 pre-rounding squared values in block 1 (40.99%) differed below the floor (0 post-rounding diffs). Blocks 3 and 5 pre-rounding diffs (holding 97.75% of shifted neurons), shifted-neuron activation coverage, the exact empirical min/max post-rescaling weight exponent histogram across the cluster-stored 15 derived shards (beyond the $[1, 254]$ normal-range bound guaranteed by 15/15 reversibility), and any automated optimization objective for `(-23, -20, -11)` are unrecorded, so empirical validation of `bf16_mixed.py` remains single-prompt (block 1 only) pending RFC 0008. Because 15 shards change before commitment, `run/ultra_ingest.py` enters the Tier-3 `--published` attribution TCB (Figure 2).

---

## 6. Single-node 8x H200 systems engineering and experimental evaluation

Addressing **RQ3** (single-node 8x H200 systems walls and overhead regimes), Table 8 records the verified hardware and software environment controls across all four Lucid Computing replay hosts, marking uncaptured OS, library, and device parameters explicitly as unrecorded.

**Table 8. Hardware and software environment controls across Lucid replay hosts.**

| Host role | GPUs and interconnect | CPU and host RAM | Software and build configuration | Unrecorded controls |
| --- | --- | --- | --- | --- |
| Machine-A (prover, vLLM, Proof 2 verify) | 8x NVIDIA H200 SXM (`150,754,820,096 B`/card, ECC on; NVLS disabled on vLLM) | Intel Xeon Platinum 8568Y+ (192 physical cores), `2,159.39 GB` (`2,011.09 GiB`) RAM, `1,984.00 GiB` Slurm cgroup, 0 swap, `/mnt/nvme{1,2}` | Driver `580.196.07`, CUDA `13.4`, Lean 4.33.1 (`819816b2`), vLLM `0.35.0` (`dtype=bfloat16`, `TP=8`, `EP=True`, `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, `max_model_len=2048`, `max_num_seqs=32`, `OMP_NUM_THREADS=6`), `fv` `without fast/` | Linux kernel, OS distro, PyTorch version, NCCL version, NVMe SKU/bandwidth, GPU clock/thermal logs |
| Machine-B (Proof 1 CPU verify) | None (CPU-only) | Intel Xeon Platinum 8568Y+ (192 physical cores; 64 CPUs / `736.00 GiB` cgroup allocated), `2,159.39 GB` RAM, 0 swap | Fork `2353306`, Lean `klv`, pure Aeneas `fv` (`48b5b6c94f97508a`, `without fast/`) | Linux kernel, OS distro, `rustc`/Lean-bundled `clang` patch versions |
| Machine-C (from-scratch `vk` & dual recheck) | None (CPU-only) | Linux `x86_64-v4` (96 threads allocated), 0 swap | Fork `2353306`, Lean `klv`, `fv` `with fast/` (`fd3b8dd731156c43`, AVX-512) | Exact CPU SKU, total physical RAM, kernel, OS distro |
| macOS arm64 (`--quick` check) | Apple Silicon (CPU) | Darwin `arm64` laptop | Unmodified upstream `c0b9013` Docker (`fv` `aarch64-aes`, `road` + unproved `verifier/` only) | Exact Apple Silicon SKU, macOS version, exact verify wall time |

### 6.1 The 1.061 TB host page-cache trap and `--ultra-files`

FlashProve's default setup writes 714 transposed expert binaries (`1,040,442,245,072 B`) and symlinks the 232-shard source checkpoint (`1,121,078,233,729 B`) to expose 949 direct BF16 views (`60,309,569,536 B` across 58 shards). Before launch, `run/cache.py:41,68` walks `weights/` with `followlinks=True` and sums `st_blocks * 512`, totaling `2,161,749,893,120 B` (`2,013.29 GiB` / `2.162 TB`) and overflowing Machine-A's `1,984.00 GiB` cgroup limit.

Patch `0027` (RFC 0019 [34], `--ultra-files`) materializes those 949 direct BF16 views beside the 714 transposed binaries and removes the source symlink. Measured on a 128-CPU tmpfs walk (unarchived private log, Table B.1), the cache walk covers `1,670` files totaling `1,100,981,129,216 B` (`1,025.37 GiB` / `1.101 TB`) allocated, saving `1,060,768,763,904 B` (`987.92 GiB` / `1.061 TB`): 714 transposed binaries (`1,040,442,245,072 B`), 949 direct BF16 views (`60,309,569,536 B`), `weights/private.json` (`525,883 B`, summing `1,100,754,100,224 B` 4 KiB-rounded across 1,664 regular files), plus 6 verifier circuit tape files reached through `weights/tape` and `weights/tapes` symlinks (`227,028,992 B` allocated; `run/ultra_files.py:24,101-104,319-323` links only the two parent directories pointing to `0/tape` and `0/tapes`, and the 6 individual tape filenames are unrecorded outside the private archive). On tmpfs, `--ahead --ultra-files` ran in 36 min 41.91 s fresh (3 min 6.06 s resume), with SHA-256 payload audits against raw shards taking 5 min 59.25 s and 5 min 58.49 s; on Machine-A NVMe during Proof 1 setup, full `weights` conversion and auditing took `9,626 s`.

Direct commitment-hash equivalence against the stock symlinked layout could not run on Machine-A because the 2.162 TB linked tree exceeds host RAM, and a RAM-resident smaller-model differential test (for example on Nemotron 3 Super or a mini-Ultra toy) has not yet run. Consequently, until that differential control completes, we place `run/ultra_files.py` (patch `0027`) explicitly inside the Tier-3 `--published` audit TCB alongside `run/ultra_ingest.py` (Figure 2, Table 12, Table A.1).

### 6.2 Byte-exact H200 HBM, host RAM, and setup timing reconciliations

Table 9 reconciles every H200 HBM3e and 112-slot host RAM figure on Machine-A to the exact byte, separating static pre-launch planner floors from measured runtime peaks.

**Table 9. Byte-exact H200 HBM3e and 112-slot host RAM budget reconciliation on Machine-A (8x H200).**

| Resource and quantity | Exact bytes | Decimal SI (GB) | Binary IEC (GiB) | Source and measurement tool |
| --- | ---: | ---: | ---: | --- |
| H200 SXM physical `memory.total` (ECC on) | `150,754,820,096` | `150.755` | `140.401` | `nvidia-smi memory.total` (marketing label: 141 GB) |
| Driver and ECC reserved (`memory.reserved`) | `645,922,816` | `0.646` | `0.602` | `memory.total - NEMOFLASH_CARD_BYTES` (`616 MiB`) |
| Usable card budget (`NEMOFLASH_CARD_BYTES`) | `150,108,897,280` | `150.109` | `139.800` | `fit.py` `(total - reserved) << 20` (`143,155 MiB`) |
| Proof 1 (8-slot) unfitted setup peak HBM/card | `149,643,329,536` to `149,710,438,400` | `149.643` to `149.710` | `139.366` to `139.429` | `records/one-reply/setup.json` (`nvidia-smi memory.used`) |
| Proof 1 (8-slot) unfitted prove peak HBM/card | `149,975,728,128` | `149.976` | `139.676` | `records/one-reply/prove.json` (`99.91%` usable; `--room 143.4` GB) |
| 112-slot `fit-112.json` static pre-launch HBM floor* | `143,745,310,703` | `143.745` | `133.873` | `cudaMemGetInfo` floor (`141.745 GB` active + `2.000 GB` spare) |
| 112-slot runtime peak HBM/card (`nvidia-smi`) | Unrecorded | Unrecorded | Unrecorded | Not captured during 27 Dec steady-state timing run |
| 112-slot host RAM: pinned weights (`weights`) | `1,098,989,389,776` | `1,098.989` | `1,023.514` | `overhead/fit-112.json` (`--pin` weights) |
| 112-slot host RAM: working buffers (`pinned`) | `64,940,000,000` | `64.940` | `60.480` | `overhead/fit-112.json` (prover working buffers) |
| 112-slot host RAM: unpinned RSS (`own`) | `24,919,867,392` | `24.920` | `23.208` | `fit.py` dry-load `ru_maxrss << 10` |
| 112-slot host RAM: pinner safety reserve (`150 GiB`) | `161,061,273,600` | `161.061` | `150.000` | `prover/long/needs.cpp:17,75` (`150l << 30`, kept free by `park.cu`) |
| **112-slot host RAM total requirement** | **`1,349,910,530,768`** | **`1,349.911`** | **`1,257.202`** | Exact byte sum (prints `1350 GB` in `prove-112.log`) |

*Table 9 footnote: (*) `fit-112.json`'s `card` (`143,745,310,703 B`) sums `arena` (`135.539 GB`) + `outside` (`4.770 GB`) + `pinners` (`0.736 GB`) + `unseen/limbs` (`0.700 GB`) + configured safety floor `spare` (`2.000 GB`). At startup, `checkCards()` asserts `cudaMemGetInfo >= card - spare/2` (`142.745 GB`) after `0.550 GB` CUDA context setup (`~149.56 GB` free on Machine-A), leaving `~5.8 GB` physical free HBM above `card` (or `~7.8 GB` above `141.745 GB` active allocations), while `allLoaded()` asserts `>= spare/2` (`1.0 GB`) post-load. Actual 112-slot runtime `nvidia-smi` peak HBM is unrecorded (Proof 1 overshot `--room 143.4 GB` by `+6.58 GB` to `149.98 GB`).*

Setup wall time reconciles across both proofs and resolves the `1.04 h` warm versus `3.84 h` fresh Tier-3 distinction. Proof 1's fresh `setup.py` (`13,820.782 s` = `3.84 h`, peak resident set size [RSS] `1,640.09 GB` / `1,527.45 GiB`) comprised ~`144 s` pre-step `--pinned` 232-shard SHA-256 and `ultra_files.admit()` checks, `8 s` (`text`), `9,626 s` (`weights`, `2.67 h`, overlapping a `327 s` background `served` thread), `3 s` (`programs`), `1,468 s` (`keep`), `8 s` (`index`), `282 s` (`unchecked`), `20 s` (`kit` tail), `91 s` (`first` trial proof), `2,169 s` (`walked`), and `2 s` (`checked`). Proof 2 reused converted weights and completed warm `--published` setup in `3,726 s` (`1.04 h`): `320 s` pre-step resume checks, `1,103 s` (`keep`), `8 s` (`index`), `244 s` (`unchecked`), `20 s` (`kit`), `123 s` (`first`), `1,908 s` (`walked`), and `1 s` (`checked`, stage sum `3,727 s` from 1 s integer rounding). Fresh Tier-3 setup is further preceded by downloading NVIDIA's 232 shards (`1.121 TB`, network-dependent) and running `ultra_ingest.py derive` (exact wall time unrecorded in archive).

The long `walked` stage (`2,169 s` in Proof 1; `1,908 s` in Proof 2) does not reflect slow steady-state proving (`22.08 s`/batch): upstream `faults.py:46,482-532,770-787` executes a GPU health test, **three separate cold prover startups** on the initial copy (`start0` fast `shift+1`, `start1` fast `shift`, and `start2` unoptimized `SLOW` fallback `--no-fuse --one-track --no-wait --host-heap 64`, each proving and comparing 2 trial batches before tearing down), **one full weight-copy renewal** (`copy` + `renew` link proof), and **two more cold prover startups** on the renewed copy (2 trial batches each). Thus `walked` amortizes 5 cold prover boots, 1 full copy renewal, 8 fast trials, and 2 unoptimized `SLOW`-route trials (per-start timing split unrecorded).

### 6.3 Verified end-to-end 8-slot proofs and internal cross-host replay

Using the shared 8-slot verifier key (`vk = fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409`, `spec` `2d20c031...`, `text` `24315125...`), we generated and verified two 8-slot proofs on Machine-A (Table 10): `one-reply` (24 December, 27 patches `2353306`, secret-PRF ZK, 1 real prompt `"What is 2 + 2? Reply with just the digit."` yielding `"4"` plus 7 filler slots) and `eight-replies` (27 December, adding one-word `verify/published.patch` for `--published`, 8 real English/Japanese/Polish [EN/JA/PL] cut-off prompts of 989 to 991 tokens yielding `"omp"`, `"no"`, `" a"`, `"ork"`, `" explain"`, `" the"`, `" "`, and `"ください"`).

**Table 10. Verified 8-slot published proofs (`one-reply` and `eight-replies`) and cross-host replay metrics.**

| Metric | Proof 1: `one-reply` (24 Dec 2026) | Proof 2: `eight-replies` (27 Dec 2026) |
| --- | --- | --- |
| Mode and fork code | Weight-hiding ZK (secret PRF; 27 patches `2353306`) | Public-weight validity (`--published`; 27 + `published.patch`) |
| Requests (`limit = 1, temp = 0`) | 1 real + 7 fillers (30 tok in / 1 out) | 8 real EN/JA/PL prompts (7,923 in / 8 out) |
| `model` commitment SHA-256 | `2c410b667e88...3fe7ff7f` | `49179085a94e...85595b5a` |
| `safeguards` commitment SHA-256 | `d6a813ca7cbf...e21c2af6` (stand-in) | `4e38a7ae7b9a...351c7dc6` (stand-in) |
| Graded score and safeguard bits | `G = 0, K = 0, E = 0` (1 exact); `bits: none set` | `G = 0, K = 0, E = 0` (8 exact); `bits: none set` |
| Batch proof (`given/proof`) | `18.44 MB` (`18,435,474 B`, `00a9437c...`) | `18.43 MB` (`18,433,394 B`, `49915a80...`) |
| Commit proofs (`weights` / `safeguard`) | `8,226,626 B` / `634,474 B` | `8,226,402 B` / `635,978 B` |
| Receipts / full `given/` bundle* | `1,373 B` / `27.30 MB` (`27,300,323 B`) | `60,186 B` / `27.36 MB` (`27,358,336 B`) |
| Setup wall time (8x H200) | `13,820.8 s` (fresh; `1,527.45 GiB` RSS) | `3,726 s` (warm, reused converted weights) |
| Prove wall time (whole cmd) | `200.67 s` (`1,112.25 GiB` RSS; `139.68 GiB` HBM) | `192 s` (peak RSS and HBM: **UNRECORDED**) |
| CPU verify (`klv` + plain `fv`) | `25.65 s` (Machine-B, 64 CPUs, `2.07 GiB` RSS) | `25 s` (Machine-A; RSS and threads: **UNRECORDED**) |
| Machine-C replay (`klv` + `fv` `with fast/`) | Passed on from-scratch `vk`; 2 negative controls exit 1 | Passed + 2 negative controls exit 1 (**23 s combined** all 6 runs; per-proof time and RSS: **UNRECORDED**) |
| `--quick` (`c0b9013`, arm64 Mac) | Passed + 2 negative controls exit 1 (trusts `vk`) | Passed + 2 negative controls exit 1 (trusts `vk`) |

*Table 10 footnote: (*) Each `given/` total includes `2,376 B` across seven `keep/*.{seal,id,names}` metadata files in addition to the four listed files. Machine-A's 24 December Slurm wrapper exited 1 during shutdown after `prove.json` exited 0 and emitted the proof; the deferred card test cleared `148.2 GB`/card (`card-test-after.log`). Coverage asymmetry: Proof 2 ran pure Aeneas `plain` `fv` only on generating host Machine-A (Machine-C verified both proofs using `with fast/`), whereas Proof 1 ran `plain` `fv` on separate host Machine-B. All four replay hosts belonged to Lucid Computing; no external third-party audit has occurred.*

Machine-B (`one-reply`) and Machine-A (`eight-replies`) built `fv` with `sh proved/build.sh plain` (`fv 48b5b6c94f97508a`, `without fast/`, pure Aeneas-translated [14] `src/*.rs` with `-F unsafe-code`) alongside compiled Lean `klv`, returning exit 0 verbatim:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)
```

Every clause in this verdict carries the operational semantics defined in Section 3 (Table 3): `an unlisted verifier key` excludes `readable/Emit/Guarantee.lean`; `the safeguard on trust` marks the `detects nothing` placeholder; `state space drops old tokens` reflects Mamba-2's 24-octave `decay_cutoff`; and `floors and clamps go untold` confirms that silent `relu2`/Mamba-2 floor or clamp hits produce no verifier signal.

On Machine-C (x86-64 Linux, 96 threads), deriving the 8-slot verifier key from scratch from source texts and index seals (`records/key-machine-C.log`) took `1:57:14` (`7,034 s` wall, `32,757.96 s` user + `5,373.35 s` sys = `38,131.3 s` / `10.59` core-hours, 542% CPU, peak RSS `48,213,616 KiB` = `49,370,742,784 B` = `45.98 GiB` / `49.37 GB`, 13 GB key workspace, 13 MB verifier key), reproducing `vk = fbb40e66...` byte-for-byte. Adding ~3 h to compile Lean programs and `fv` gives **~5 h** (`3.0 + 1.95 h`) for Tier-2 build plus `vk` derivation, or **~6 h** (`6.02 h`) when prepending the `64 to 65 min` `lean/tools/check.sh` kernel replay. On 27 December (`recheck-both-machine-C.log`), Machine-C verified both proofs and four negative controls in `23 s` combined (per-proof time and verify RSS unrecorded), returning verbatim on each:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, its fast build in part unproved, tokens, seed and limit as given, one by one)
```

Machine-C added `its fast build in part unproved` because it built `fv` via `proved/build.sh native` on Advanced Vector Extensions 512 (AVX-512) single-instruction multiple-data (SIMD) (`fv fd3b8dd731156c43`, `with fast/`), substituting three unproved files (`fast/{simd,simd_clmul,par}.rs`) excluded from `proved/alike.sh` MIR equivalence. Because `road` executes both `fv` and compiled Lean `klv` (`klv pair`) and enforces agreement (`spec/ENDS.md:73`), `klv` cross-checks every proof even on Machine-C. `tokens, seed and limit as given` appears whenever `recheck.py` reads externally supplied archive requests.

Negative controls failed with exit code 1 across all runs: mutating a reply token tripped `src/tree_paths.rs:80:9` (`a path does not lead to its root`), and flipping a proof byte tripped `src/steps.rs:60:5` (`a proof of work fails`). These controls test only outer Merkle-path and proof-of-work wrappers; deeper fault-injection controls targeting `vk` mismatch, `keep/weights.proof` commitment mismatch, `ultra-bf16.model` digest tampering, and tampered witnesses inside widened B2 to B5 layers remain unrun, and cross-host `plain` `fv` replay of Proof 2 on Machine-B remains open (Section 8, Gate 2).

### 6.4 Cold-load illusion versus auxiliary steady-state overhead profiling

On 24 December, single-shot commands on Machine-A took `120.632 s` (`control`), `118.569 s` (`run`), and `200.673 s` (`prove`), producing a `2.65x` wall ratio (`319.242 / 120.632`). Inside `control` and `run`, generation ran for `5.3` and `5.4 s`, while ~114 s went to cold-loading 1.1 TB of weights from Non-Volatile Memory Express (NVMe) storage, masking a 30x to 50x compute gap (Figure 4b).

To measure warm steady-state behavior on 27 December, we ran an **auxiliary unverified profiling sweep** on Machine-A (`overhead/code/report.py`, recomputable from archived logs). For the unproved baseline, we invoked vLLM 0.35.0 [17] BF16 prefill 16 times across tensor parallelism (`TP = 8`) with expert parallelism (`EP` on), varying `steps` (`max_num_batched_tokens`). All 5 initial runs with NVIDIA Collective Communications Library (NCCL) NVLink Switch (`NVLS`) enabled crashed (`exit 1`, across `steps` $\in \{2048, 4096, 8192, 16384\}$). Disabling NVLS (`NCCL_NVLS_ENABLE=0`) with `enforce_eager=True` across 11 subsequent runs produced 3 out-of-memory (OOM) failures (`steps = 16384` with `safe=False`; `steps = 12288, 16384` with `safe=True`, where `safe=True` sets `disable_custom_all_reduce=True` and disables FlashInfer symmetric-memory collectives) and 8 valid runs (1 warmup + 3 timed rounds of `128 prompts x 1,024 tokens = 131,072 tokens`). Valid medians spanned `10,371.05 tok/s` (`steps = 10240`) to `17,724.73 tok/s` (Run 6: `steps = 8192`, `safe=True`, timed rounds `7.3812, 7.3949, 7.4131 s` or `17,757.50, 17,724.73, 17,681.04 tok/s`; `report.py` takes `statistics.median` of the 3 rounds without an interquartile range [IQR]; Table 11 also reports linear R-7 quartiles and full `[min, max]` ranges).

For proving, we timed 15 consecutive full batches (`0..14`) plus closing drain batch 15 (excluded: `28.6945 s` at 8 slots, `213.8357 s` at 112 slots) at 8 slots (`8,008` request tokens/batch) and 112 slots (`112,112` request tokens/batch), using `1,001` synthetic request tokens per slot (`501` prompt + `500` given reply; `23` safeguard tokens excluded). Weight pinning finished before batch 1 (`93.9 s` at 8 slots; `292.7 s` at 112 slots). All 30 steady-state proof binaries passed only the prover's unproved self-check, were excluded from the archive, and were never client-verified.

Table 11 and Figure 4a report matched statistics across windows `1..9`, `1..13`, and `0..14`, together with first-order propagated `±1σ` and `[min, max]` slowdown uncertainty bounds. Across `1..9`, `mean/mean` (`32.75 ± 0.10x [32.59x, 32.91x]` at 112 slots; `48.87 ± 0.37x [48.25x, 49.47x]` at 8 slots), `median/median`, and `report.py`'s mixed ratio (`32.8x`, `48.9x`) agree within `0.06x`. Figure 4a shows a small `2.22%` temporal drift in 8-slot batch times from `21.823 s` (batch 0) to `22.307 s` (batch 8) before settling near `22.0 s` (GPU clock and thermal telemetry were unrecorded).

**Linear batch-scaling model and weight-streaming reconciliation.** Fitting $T(B) = T_{\text{fixed}} + B \cdot T_{\text{slot}}$ to Table 11's `1..9` means (`22.085 s` at $B = 8$ and `207.164 s` at $B = 112$) yields
$$T_{\text{slot}} = \frac{207.164 - 22.085}{112 - 8} = 1.780\text{ s/slot}, \qquad T_{\text{fixed}} = 22.085 - 8 \cdot 1.780 = 7.85\text{ s}.$$
Thus `T_fixed = 7.85 s` accounts for `35.5%` of 8-slot batch time (`22.08 s`) vs. only `3.8%` of 112-slot batch time (`207.16 s`), while linear-in-slots GPU witness, sum-check, and Merkle compute accounts for `199.32 s` (`96.2%` at 112 slots), approaching a linear throughput ceiling of $1001 / 1.780 = 562.5\text{ tok/s}$. Upstream FlashProve streams weights from pinned host RAM twice per batch (`plan/function.py:294,474-480,613`), once across layer ticks via overlapped asynchronous direct memory access (`prover/fetch.cu:95-115`) and once at the closing weight-commitment fold when weights do not stay HBM-resident. Across 8 PCIe Gen5 x16 links (~50 to 64 GB/s/card effective), raw two-pass DMA for `1.10 TB` (~`137.4 GB`/card) takes only ~`4.3 to 5.5 s`, largely hidden behind GPU compute (direct hardware PCIe byte counters for prover runs are unrecorded). Comparing per-GPU throughput against upstream H100 BF16 benchmarks [33], Ultra (`67.65 tok/s/GPU` at 112 slots, unverified) runs `9.27x` slower per GPU than Super (`627 tok/s/GPU`, driven by `4.49x` active parameters, `4.55x` streamed weights, and 60 vs. 48 layers) and `12.59x` slower per GPU than Maverick (`852 tok/s/GPU`, driven by `3.23x` active parameters plus Mamba-2 scan and LatentMoE exact-sums overhead).

**MoE routing-skew sensitivity.** FlashProve separates algebraic proving from witness generation into two regimes: the IOP circuit (`functions/hybrid/experts.py:130-192`) is strictly **fixed-shape static-padded** (`chosen = 22`, `picked = 5120`), making proof size and sum-check work 100% invariant to MoE routing skew, whereas the GPU witness kernel (`functions/shared/routing.cu:10-85`, `functions/exact/product.cu:467-482`) dynamically histograms active experts (`sortTokens`) and load-balances 128-row tiles across cards via NVLink (`shareOut`, using fixed preparation cost `AT_HOME = 420` rows and offload threshold `ABROAD = 700` rows). Severe routing skew on natural prompts can perturb witness-kernel time (partially absorbed by `shareOut`), and synthetic-vs-natural expert histograms were unrecorded.

**Two-sided bias of `traffic.py` and lower-bound framing.** To estimate Machine-A's disabled-NVLS penalty, `overhead/code/traffic.py` logged all 5,720 NCCL collectives across `393,216` tokens on Run 6 (dominated by 4,905 `128 MiB` `AllReduce` calls at `709.64 us` idle median, plus 763 smaller `AllReduce` and 52 `AllGather` calls), summed `3.7359 s` (`9.5009 us/tok`), and subtracted 100% of collective latency: $R_{\text{traffic-free}} = (1/17724.73 - 9.5009 \times 10^{-6})^{-1} = 21,314.0\text{ tok/s}$ ($1.2025\times$), yielding `39.38x` (~`39x`) at 112 slots and `58.78x` (~`59x`) at 8 slots `[est]`. This 100%-subtraction model has **two opposite biases**: subtracting 100% of idle collective latency assumes zero compute-communication overlap and `0 us` healthy NVLS latency (biasing $R_{\text{traffic-free}}$ upward relative to pure NVLS recovery), while leaving `enforce_eager=True`, `disable_custom_all_reduce=True`, and production FP8/NVFP4 quantization completely uncorrected (biasing the baseline downward relative to healthy production serving with FlashAttention [15] and PagedAttention [17]). Accordingly, **both** measured (`32.8x` / `48.9x`) and traffic-free (`~39x` / `~59x [est]`) multipliers should be read strictly as **unverified lower bounds** relative to healthy CUDA-graph BF16 or FP8/NVFP4 serving.

**Table 11. Auxiliary unverified steady-state throughput and lower-bound slowdown statistics on Machine-A (8x H200, 27 December 2026).**

| Workload and batch window | $n$ | Mean +/- SD (s) | Median `[R-7 IQR]` (s) | Mean rate (tok/s; /GPU) | Proof size min / max (B) | Lower-bound slowdown (`mean/mean ± 1σ` ; `[min, max]`) | Traffic-free `[est]` |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| vLLM 0.35.0 BF16 prefill (Run 6, eager, NVLS off)* | 3 | `7.3964 +/- 0.0160` | `7.3949 [0.0160]` | `17,721.1` (`2,215.1`) | n/a | `1.0x` | `1.0x` (`21,314 tok/s`) |
| Prover 112-slot, batches `1..9` (`report.py`)** | 9 | `207.16 +/- 0.43` | `207.02 [0.69]` | `541.17` (`67.65`) | `28,688,690` / `28,706,866` | `32.75 ± 0.10x` ; `[32.59x, 32.91x]` (`32.8x`) | ~`39x` |
| Prover 112-slot, batches `1..13`** | 13 | `207.14 +/- 0.40` | `207.02 [0.68]` | `541.23` (`67.65`) | `28,688,690` / `28,706,866` | `32.74 ± 0.09x` ; `[32.59x, 32.91x]` | ~`39x` |
| Prover 112-slot, all batches `0..14`** | 15 | `207.15 +/- 0.37` | `207.16 [0.60]` | `541.22` (`67.65`) | `28,688,690` / `28,706,866` | `32.74 ± 0.09x` ; `[32.59x, 32.91x]` | ~`39x` |
| Prover 8-slot, batches `1..9` (`report.py`)** | 9 | `22.08 +/- 0.16` | `22.08 [0.24]` | `362.60` (`45.32`) | `18,425,554` / `18,436,226` | `48.87 ± 0.37x` ; `[48.25x, 49.47x]` (`48.9x`) | ~`59x` |
| Prover 8-slot, batches `1..13`** | 13 | `22.09 +/- 0.15` | `22.08 [0.23]` | `362.58` (`45.32`) | `18,422,034` / `18,436,850` | `48.87 ± 0.34x` ; `[48.25x, 49.47x]` | ~`59x` |
| Prover 8-slot, all batches `0..14`** | 15 | `22.07 +/- 0.15` | `22.05 [0.25]` | `362.91` (`45.36`) | `18,422,034` / `18,438,354` | `48.83 ± 0.36x` ; `[48.18x, 49.47x]` | ~`59x` |

*Table 11 footnote: (*) vLLM Run 6 timed rates are `17,757.50, 17,724.73, 17,681.04 tok/s` (`report.py` uses `statistics.median`; linear R-7 IQR shown for completeness); eager/NVLS-off/no-custom-all-reduce execution biases slowdowns downward relative to healthy CUDA-graph BF16 or FP8/NVFP4 serving. (**) Synthetic `501 + 500` tokens/slot (counting all 1,024 incl. 23 safeguard tokens trims ratios by 2.2%). All 30 proof binaries passed only the prover's unproved self-check, are excluded from the archive, and were never client-verified.*

![Figure 4: Steady-State Batch Stability, Cold-Load vs Steady-State Overhead, and Memory Budgets](figures/fig4_overhead_and_memory.pdf)

**Figure 4.** *Auxiliary steady-state performance and 8x H200 memory budgets. (a) Consecutive batch wall times (`0..14`) for 112-slot and 8-slot proving (`1..9` window shaded; 8-slot shows `2.22%` drift across batches 0 to 8). (b) Cold-load single-shot wall ratio (`2.65x`) vs. unverified steady-state lower-bound slowdowns (`32.8x` / `48.9x` measured; `~39x` / `~59x [est]`, prover self-check only). (c) Top: Host RAM budgets comparing the pre-RFC 0019 page-cache walk (`2,162 GB (OOM)` past Machine-A's `1,984 GiB` / `2,130 GB` cgroup cap), post-0019 cache walk (`1,101 GB`), and 112-slot runtime requirement (`1,350 GB` itemized). Bottom: Per-card H200 HBM separating the measured Proof 1 unfitted `nvidia-smi` peak (`149.98 GB`, `99.9%` of `150.11 GB` usable) from `fit-112.json`'s static pre-launch planner floor (`141.75 GB` active + `2.00 GB` configured spare = `143.75 GB`, leaving `~5.8 GB` physical free HBM below `~149.56 GB`; 112-slot runtime peak unrecorded).*

---

## 7. Per-mode TCB analysis, unit economics, governance, and operational risks

Addressing **RQ4** (per-mode TCB, stakeholder economics, and governance), we enumerate the full executable toolchain TCB, build a unit-economics sensitivity model, design institutional trust-registry governance, and analyze multi-tenant privacy, compliance lifecycles, and verification centralization.

### 7.1 Complete per-mode TCB and three-tier verification economics

Verified cryptography systems such as Fiat-Crypto [37] and EverCrypt [38] distinguish mechanized proofs from executable compilers and wrapper harnesses. Table 12 enumerates the complete residual TCB across all four NemoFlash verification configurations, including `Lean-to-C/clang` (compiling `klv` via Lean 4.33.1's bundled `clang`, `upstream:lean/RUNS.md:223`), `rustc` (compiling `fv` and `verifier/`), Charon/Aeneas MIR checking (`proved/alike.sh`, Table B.1), `examples/ultra-bf16.{model,constraints}` correspondence to NVIDIA's architecture, and untested `run/ultra_files.py` (patch `0027`).

**Table 12. Per-mode verification TCB matrix across four verification modes.**

| Verification mode | Binaries executed | Key provenance | Cryptographically verified | Residual TCB beyond Lean 4 kernel and BLAKE2b ROM |
| --- | --- | --- | --- | --- |
| Mode A: `--quick` (unmodified `c0b9013`, arm64 Mac) | `road` + unproved `verifier/` (`thin`) only (skips `klv`, `fv`) | Trusted from bundle | Generic IOP consistency under untrusted `vk` only | Prover-supplied `vk`, Ultra model/constraints correspondence, B1 to B5 Lean invariants, `verifier/`, `road`, `rustc`, voucher |
| Mode B: Machine-B `plain` (`one-reply`, `without fast/`) | `check.py` + `road` + pure Aeneas `fv` (`src/*.rs`) + Lean `klv` | Kept fork key (`klv keep`) | Batch and commit proofs checked by `fv` and `klv` against kept schedule | 6 fork Lean patches (unaudited outside Lucid), `Lean-to-C/clang`, `rustc`, Charon/Aeneas MIR pipeline, `examples/ultra-bf16.{model,constraints}` correspondence, `check.py`/`road`, unlisted key, voucher |
| Mode C: Machine-C `native` (both proofs, `with fast/`) | `check.py` + `road` + `fv` (`fast/{simd,simd_clmul,par}.rs`) + Lean `klv` | Derived from scratch (`1 h 57 m`, `45.98 GiB`) | Same as Mode B + from-scratch `vk` from source texts and index seals | Same as Mode B + unproved `fast/` SIMD/threading files in `fv` (excluded from MIR check, cross-checked by `klv`) |
| Mode D: Hardened Tier-2 + Tier-3 (Appendix C) | `lean/tools/check.sh` + `check.py` + `road` + `fv` (`plain`) + `klv` + `--published` `setup.py` | Derived from scratch after 3,428-file Lean replay | Full Lean replay + from-scratch `vk` + `klv` + `fv` + `--published` commitment | Auditor review of `git diff c0b9013 -- lean/ proved/ examples/ run/ultra-1k-8.par client/`, `run/ultra_ingest.py` (`0026`), `run/ultra_files.py` (`0027`), `Lean-to-C/clang`, `rustc`, Charon/Aeneas |

Table 13 quantifies the three-tier hardware and time cliff separating end users, formal key auditors, and open-weight commitment vouchers, harmonizing Tier-2 (`~5 h` build + `vk`, or `~6 h` with `64 to 65 min` `lean/tools/check.sh`) and Tier-3 (`1.04 h` warm vs. `3.84 h` fresh `setup.py`, before download and `ultra_ingest.py derive`). For CPU verification subphases, the unproved Rust `verifier/` (`setup.log`, `checked`) spends `0.1 s` (`16.7%`) on `weights.proof` (`8.23 MB`), `0.0 s` (`<1%`) on `safeguard.proof` (`0.63 MB`), and `0.5 s` (`83.3%`) on the 8-slot batch proof (`18.43 MB`; prover self-check took `0.5 to 0.6 s` at 8 slots and `0.7 to 0.8 s` at 112 slots, `28.70 MB`). For full Tier-2 `check.py` (`klv` + `plain` `fv`), Machine-B completed in `25.65 s` on 64 allocated CPUs (upper-bound `1,642` core-seconds, actual active thread count unrecorded; Machine-C key derivation logged `38,131 s` = `10.59` core-hours), while the per-subphase split inside `check.py` between one-time commitment proofs and amortized per-batch verification (as well as CPU verify time for a 112-slot `28.70 MB` proof) remain unrecorded.

**Table 13. Three-tier stakeholder cost-trust cliff and cost-incidence mapping for verifying NemoFlash proofs.**

| Tier and stakeholder | One-time hardware and compute | Amortized per-proof check | Cost bearer | Eliminated from TCB | Residual trust assumptions |
| --- | --- | --- | --- | --- | --- |
| Tier 1: Lightweight end user (`--quick`) | Laptop, 8 GB RAM, ~3 min Docker build | Seconds on CPU | End user / tenant | Malformed IOP under given `vk` | Publisher/prover for `vk`, Lean soundness, Ultra circuit, weight voucher |
| Tier 2: Formal-methods and key auditor | x86-64 Linux, 46 to 96 threads, `45.98 GiB` (`49.37 GB`) RAM, `~70 GB [est]` disk; `~5 h` (`~3 h` build + `1 h 57 m` / `10.59` core-h `vk`) or `~6 h` incl. `64 to 65 min` `check.sh` | `25.65 s` CPU (`2.07 GiB` RSS, `klv` + `plain` `fv`; $\le 1{,}642$ core-s; `check.py` commit-vs-batch split and 112-slot verify time unrecorded) | Independent auditor, consortium, or regulator | GPU prover, planner, bundle `vk`, `fast/` SIMD (under `plain`) | Own review of 6 Lean patches + toolchain compilers + trusted weight voucher |
| Tier 3: `--published` attribution auditor / voucher | Tier 2 + `1.121 TB` HF download + 8x H200, 2+ TiB RAM, 3.3+ TiB NVMe; `1.04 h` warm (`3,726 s`) or `3.84 h` fresh `setup.py` (`13,821 s`, before download & `derive`) | Reuses Tier 2 (`~25 s`) | Institutional voucher or regulator | Trusted voucher for open-weight identity (`49179085...`) | Own review of `run/ultra_ingest.py` (`0026`), `run/ultra_files.py` (`0027`), 6 Lean patches, toolchain |

**Cloud unit-economics sensitivity model.** Translating Table 11's unverified steady-state rates into normalized **8x H200 GPU-hours per million request tokens** (`8 * 10^6 / (rate * 3600)`) gives `4.106 GPU-h/Mtok` (`0.513 node-h`) at 112 slots (`541.17 tok/s`) and `6.129 GPU-h/Mtok` (`0.766 node-h`) at 8 slots (`362.60 tok/s`), versus `0.1254 GPU-h/Mtok` for our eager, NVLS-off BF16 vLLM baseline (`17,724.7 tok/s`), `0.1043 GPU-h/Mtok [est]` for traffic-free BF16 (`21,314 tok/s`), and `0.0521 GPU-h/Mtok [est]` for an illustrative 2x faster quantized (FP8/NVFP4) serving tier (`42,628 tok/s`). Amortizing weight-copy rotation every `proofs = 17,000` batches (`1.906B` tokens at 112 slots; `136.1M` tokens at 8 slots) using warm setup (`3,726 s = 8.28 GPU-h`) as an upper bound adds only `0.0043 GPU-h/Mtok` (`0.11%`) at 112 slots and `0.0608 GPU-h/Mtok` (`0.99%`) at 8 slots. Table 14 shows the resulting proving surcharge under disaggregated **commit-before-sample** auditing (provider commits signed transcripts before an unbiasable public randomness source selects fraction $p$ of batches to prove):

**Table 14. Cloud unit-economics sensitivity model (`[est]`): proving GPU-hour surcharge per million request tokens under commit-before-sample auditing.**

| Sampling rate $p$ | 112-slot proving surcharge (`GPU-h/Mtok`) | Surcharge vs. eager BF16 (`0.1254`) | Surcharge vs. traffic-free BF16 `[est]` (`0.1043`) | Surcharge vs. 2x quantized serving `[est]` (`0.0521`) | 8-slot proving surcharge (`GPU-h/Mtok`, vs. 2x quant `[est]`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `100%` (every batch) | `+4.106` | `+3,275%` (`32.8x`) | `+3,938%` (`39.4x`) | `+7,877%` (`78.8x`) | `+6.129` (`+11,756%`) |
| `5%` (1 in 20) | `+0.205` | `+163.8%` | `+196.9%` | `+393.8%` | `+0.306` (`+587.8%`) |
| `1%` (1 in 100) | `+0.041` | `+32.8%` | `+39.4%` | `+78.8%` | `+0.061` (`+117.6%`) |
| `0.1%` (1 in 1,000) | `+0.004` | `+3.3%` | `+3.9%` | `+7.9%` | `+0.006` (`+11.8%`) |

*Table 14 footnote: All entries are `[est]` built on unverified 1K-context synthetic-token steady-state rates (Table 11); adding `proofs = 17,000` warm copy rotation adds `<0.11%` (112-slot) to `<1.0%` (8-slot). Pairing quantized FP8/NVFP4 serving with exact-BF16 proving remains an uncalibrated hypothesis contingent on RFC 0013 (exact BF16 may reject honest quantized serving as cheating). Cost incidence splits across three parties: API providers bear ongoing GPU proving, transcript commitment storage, and copy-rotation costs (passed through to tenants via API surcharges); independent auditors or regulators bear one-time Tier-2 CPU build/`vk` derivation and ongoing `~25 s` spot checks; and institutional vouchers or consortia bear one-time Tier-3 8x H200 `--published` re-commitment per checkpoint release.*

At 100% coverage, native-BF16 proving adds 33x to 79x+ GPU cost, pricing out interactive API traffic. Under commit-before-sample auditing at `0.1%` to `1%` sampling (with financial slashing or contractual penalties large enough to deter $p$-probability cheating), proving overhead drops to `+3.3% to +78.8%` of serving GPU-hours, making selective cryptographic compliance auditing economically plausible once RFC 0013 calibrates honest serving tolerances.

### 7.2 Trust-registry governance, TEE-attested setup, and rescaling liability

Because `vk` is unlisted on upstream `client/kits.txt` and neither `vk` nor $C_M$ embeds a model name, practical verification for Tier-1 and Tier-2 users depends on institutional vouchers certifying `(hf_rev, source_sha256, ultra_ingest_sha256, ultra_files_sha256, fork_commit, vk, C_M, C_S, epoch)` tuples. Informal publisher attestations invite key proliferation, silent fork drift, and unrevoked compromised keys.

Production deployment requires an append-only cryptographic transparency log modeled on Certificate Transparency [44] and Sigstore [45]: (1) **quorum admission**, where $t$-of-$n$ independent Tier-2/Tier-3 vouchers sign each tuple only after reproducing `lean/tools/check.sh`, `vk`, and `--published` $C_M$ from NVIDIA's pinned shards; (2) **independent monitors** gossiping signed tree heads to detect equivocation or unauthorized unlisted-key proliferation; and (3) **epoch-based emergency revocation** with short validity windows (or explicit revocation lists) so a soundness bug in a fork patch, compromised provider signing key, or discovered `ultra_ingest.py` numerical anomaly invalidates stale commitments immediately.

Running one-time `setup.py` inside a hardware TEE to attest secret-PRF commitments ($C_M$ under $\mathsf{mode} = \mathsf{zk}$) presents two sharp limits. First, it causes **trust-root reversion**: even though ongoing inference proofs stay software-only, binding $C_M$ to NVIDIA's checkpoint re-introduces silicon-vendor and enclave-firmware trust into the root of attribution. Second, it faces severe **hardware infeasibility today**: confidential-GPU enclaves incur significant encrypted host-to-device bounce-buffer penalties [22, 47], and no commercial single-node enclave currently attests a 2+ TiB encrypted host-RAM, 3.3+ TiB NVMe, and 8x H200 `setup.py` pipeline inside one measured hardware perimeter without multi-node attestation boundaries.

Equally, governance must decouple **cryptographic digest verification** from **behavioral-equivalence certification**. A Tier-3 voucher can mechanically verify in `3.84 h` that `49179085...` came from applying `ultra_ingest.py` to NVIDIA's pinned shards. Certifying that this 0.27% rescaling preserves safety and accuracy under FlashProve's non-homogeneous $\Phi_e$ across real prompts is an empirical ML-auditing judgment [46] contingent on RFC 0008 and carries distinct institutional liability that must be logged separately from digest reproduction.

### 7.3 Multi-tenant privacy, compliance lifecycles, and stakeholder centralization

**Multi-tenant privacy vs. single-tenant isolation.** Although Definition 1's Merkle receipts let tenant $i$ verify inclusion of $(P_i, Y_i, \mathbf{g}_i)$ under $R_{\text{batch}}$ without observing co-tenant receipts, FlashProve proves **no formal prompt-privacy theorem** (Non-guarantee 1, Section 3). Under `--published` (where the encoding PRF is fixed to $K_{\text{pub}}$), neither weights nor prompts are cryptographically hidden; even under secret-PRF `one-reply`, shared IOP polynomials in `given/proof` aggregate all $B$ slots without a proved prompt-zero-knowledge bound. Regulated tenants handling confidential prompts therefore cannot safely share 112-slot proofs with untrusted co-tenants and must enforce single-tenant batch queues, either incurring 8-slot proving overhead (`48.9x`+ lower bound, `6.13 GPU-h/Mtok`) or waiting until one tenant fills 112 slots.

**Disaggregated data-retention and erasure lifecycle.** Disaggregating serving from asynchronous proving (analogous to prefill/decode disaggregation in DistServe [21]) extends plaintext transcript lifetimes across six custody stages before cryptographic erasure:

```text
[1. Serving Tier (vLLM)]        Plaintext (P_i, Y_i) buffered in RAM; zero ZDR-safe skip
          |
          v  (sign transcript Merkle root before public randomness reveals sample p)
[2. Commitment Log]             Signed root anchored (VRF / drand); unsampled batches expire
          |
          v  (sampled fraction p transferred over internal cluster fabric)
[3. Proving Queue & Transfer]   Plaintext batch assembled (8 or 112 slots; single-tenant if confidential)
          |
          v  (8x H200 proving: ~22 s at 8 slots / ~207 s at 112 slots)
[4. Proving Pool (8x H200)]     Plaintext witness in host RAM (1,350 GB) + HBM; generates proof + receipts
          |
          v  (deliver client Merkle receipt to tenant; archive proof/opening for auditor)
[5. Audit / Dispute Escrow]     Bounded retention window for Tier-2 verification (~25 s CPU)
          |
          v  (shred batch salt, witness buffers, and escrowed transcripts; rotate copy at 17,000)
[6. Cryptographic Erasure]      Verifiable receipt hashes remain; plaintext prompt/reply purged
```

Stages (1) through (5) conflict directly with strict zero-data-retention (ZDR) contracts and Health Insurance Portability and Accountability Act (HIPAA) / General Data Protection Regulation (GDPR) data-minimization and erasure rules unless tenants opt into bounded-window escrow. Separately, embedding a fixed 23-token safeguard circuit inside $C_S$ couples compliance policies to heavy GPU re-commitment; production deployments need architectural separation between slow-changing weight commitments ($C_M$) and agile moderation or policy guardrails that evolve weekly without invalidating model provenance.

**Verification centralization, assurance theater, and deployment envelope.** Table 13 exposes a sharp stakeholder cliff: ordinary Tier-1 end users run `--quick` on laptops (trusting `vk` and skipping Lean/`fv`), while full verification concentrates in organizations running 96-core Linux servers and 8x H200 nodes. This asymmetry creates **assurance-theater risk**: presenting a `PASSED` line containing `an unlisted verifier key`, `the safeguard on trust`, and `floors and clamps go untold` to non-specialist consumers can create false confidence in safety or weight identity. Narrowing the Tier-1-to-Tier-2 gap requires upstream listing of widened hybrid keys (bringing them under `readable/`), reproducible deterministic `klv`/`fv` binaries signed into transparency logs, and user-facing verifiers that surface caveats as structured warnings rather than parenthetical pass suffixes.

Finally, the current 1K-context non-MTP proving envelope does not match Nemotron 3 Ultra's flagship 256K-context agentic-reasoning and speculative-decoding workloads (which rely on Ultra's excluded 11.22B MTP head and collapse to 1 slot/card at 8K context, Section 8). Viable near-term deployments instead target **short-context ($\le 1\text{K}$ token), latency-tolerant, high-assurance workloads**: offline regulatory compliance classification, structured tool-call or financial/medical extraction spot checks, and periodic third-party model-identity audits verifying that a hosted 550B endpoint has not silently swapped to a smaller surrogate. Complete archive digests and reproducible Tier 1, Tier 2, Tier 3, and overhead-recomputation commands appear in Appendices B and C.

---

## 8. Limitations, open gates, systems outlook, and transferable lessons

Four immediate Phase 1 gates remain before Ultra proofs reach production auditing readiness [34]:

1. Client-verified 112-slot multi-token proof (SPEC S1): Generate, archive, and verify with Lean (`klv`) and pure-Rust `fv` a real 112-slot batch covering at least 30 Ultra-generated multi-token replies (closing the unverified steady-state gap).
2. Formal closure, GPU kernel tests, differential `--ultra-files` test, and external audit: Adapt `readable/Mixed/{ScanShape,FormatWords}.lean` to 256 heads, align `proved/check.sh` `../SUMS`, run `python3 start.py test`, execute standalone GPU `tests/scan_calls.py` and `compute-sanitizer` (plus `ptxas -v` occupancy/latency profiling) on two-pass `addStates`, run a RAM-resident smaller-model `--ultra-files` commitment-hash equivalence test, replay Proof 2 with `plain` `fv` on Machine-B alongside deeper negative controls (`vk`/commitment/model-digest mismatch and B2 to B5 witness tampering), and obtain an external third-party audit.
3. Full-corpus numerical calibration (RFC 0008): Run the 2,000-text multilingual corpus measuring `reference/bf16_mixed.py` divergence across blocks 1, 3, and 5, shifted-neuron activation coverage, and the exact empirical min/max post-rescaling weight exponent histogram across the cluster-stored 15 derived shards (`1,376,944,128` modified words, refining the $[1, 254]$ normal-range bound already guaranteed by 15/15 shard reversibility) to verify BF16/FP32 intermediate exponent headroom on shifted paths (complementing Proposition 3's deterministic clamp-exclusion proof).
4. Adversarial score calibration, real safeguard, and 8K keys (RFC 0013 and RFC 0010): Calibrate honest pass rates versus adversarial detection area under the curve (AUC) against NVFP4, FP8, Super-as-Ultra, and fine-tuned surrogates on multi-token non-greedy replies, replace the stand-in safeguard, and validate 8K keys. For a real safeguard at 112 slots, `fit-112.json` leaves `~5.8 GB` physical free HBM above `143.75 GB` (`~7.8 GB` above `141.75 GB` active allocations, with `2.0 GB` configured safety floor), but actual 112-slot runtime `nvidia-smi` peak HBM is unrecorded (and Proof 1 overshot `--room 143.4 GB` by `+6.58 GB` to `149.98 GB`), so adding real safeguard arenas may still force capacity below 112 slots until measured.

### Beyond Phase 1: architecture, roofline, hardware, and context walls

Beyond Phase 1 (RFC 0017 [34]), four systems walls constrain frontier scaling. First, architecture portability is narrow: DeepSeek-V3/V4, GLM-5, Qwen3.5/3.8, and Kimi K3 use MLA, Gated DeltaNet, KDA, sparse indexers, or native MXFP4, requiring new arithmetic specifications, CUDA kernels, and Lean theorems; Theorem 1's squared-ReLU rescaling does not transfer to gated multi-layer perceptron (`SwiGLU`/`GeGLU`) blocks.

Second, porting Ultra to FlashProve's 12-bit integer `int_hybrid` route requires parameterizing `NemF`/`NemBase` in Lean, and its end-to-end speedup depends sharply on batch size (reconciled with Section 6.4's linear model $T(B) = 7.85 + 1.780 B$). At **112 slots** (1K context), `96.2%` (`199.32 s`) of BF16 batch time is linear-in-slots GPU compute while exposed two-pass PCIe weight streaming plus closing overhead sits inside the `7.85 s` (`3.8%`) intercept (raw Gen5 two-pass DMA for `1.10 TB` is ~`4.3 to 5.5 s`, overlapped by `prover/fetch.cu`). Cutting linear compute by Super's ~`3.6x [est]` integer factor (to ~`55 s [est]`) would therefore still realize substantial end-to-end speedup at 112 slots before hitting the `~3.2 to 4.1 s [est]` raw two-pass DMA floor of `0.825 TB` 12-bit weights. Conversely, at **8 slots** (where `7.85 s` is already `35.5%` of `22.08 s`) or **8K context** (1 slot/card = 8 requests/batch), shrinking per-slot compute rapidly exposes the fixed weight-streaming wall (`~1.33x` PCIe byte reduction from 16-bit to 12-bit). Scaling past ~`1.33T` parameters or 8 GPUs separately hits FlashProve's $2^{31}$ hiding cap (`spec/SECURITY.md:199`) and intra-node CUDA peer-access transport.

Third, FlashProve targets Hopper `sm_90a` exclusively: upstream notes over 100 of ~1,450 kernels compile to traps on Blackwell (`sm_100`), and long BF16 proofs rely on undocumented H100 BF16 MMA rounding (`spec/LIMITS.md:125,132`), risking hardware-specific verifier-key fragmentation unless fleets standardize on `int_hybrid` or software rounding. Even with a Blackwell port, `tools/hbm_estimate.py` (`[est]`, fitted on smaller classes using vendor-nominal capacities) extrapolates `15 / 7 / 3 / 1` slots/card at `1K / 2K / 4K / 8K` on H200 (`150.75 GB` / `140.40 GiB` ECC-on; `141 GB` nominal) proportionally (`14 / 7 / 3 / 1` under RFC 0009's additive rule using `150.11 GB` / `139.80 GiB` usable HBM) and `21 / 10 / 4 / 1` on B200 (`192 GB` nominal) proportionally: at 8K context, capacity collapses to 1 slot/card (8 requests/batch, `65,536` positions vs. `114,688` at 112x 1K), raising weight-streaming bytes per token ~`1.75x`, while 16K+ contexts do not fit BF16 hybrid proving.

Fourth, pairing FP8/NVFP4 serving with exact-BF16 proving on disaggregated pools remains uncalibrated until RFC 0013 measures honest pass rates, and commit-before-sample auditing requires an unbiasable public randomness source (verifiable random function, VRF, or `drand`) so providers cannot selectively prove easy requests.

### Transferable lessons for verifiable frontier ML

Four lessons generalize beyond NVIDIA Nemotron 3 Ultra and our Hopper FlashProve fork:

1. Fixed-window float-to-field converters fail on outlier-heavy frontier weights even when the model is mathematically well conditioned: degree-homogeneous activations (`ReLU`, `ReLU^2`) admit bit-exact power-of-two gauge transforms, yet converter correctness must be analyzed directly against the proved operator's bin lattice and floor/clamp geometry (Proposition 3), because exactness in PyTorch does not imply exactness inside a fixed-window arithmetic circuit.
2. Wide state-space or attention groups hit GPU static shared-memory cliffs (`48 KiB` on Hopper) before hitting arithmetic-field limits: whenever reduction targets a prime field $\mathbb{F}_q$, multi-pass stream-serialized modular accumulation preserves exact semantics and limb headroom without quadratic shared-memory blowup or dynamic-smem refactoring (Proposition 1).
3. At terabyte parameter scale, OS page-cache accounting (`st_blocks` over symlinked checkpoints) can fail before GPU HBM does: direct materialized weight views avoid double-counting raw shards while forcing explicit differential hash-equivalence testing so layout shortcuts do not silently enter the attribution TCB.
4. Open-weight verifiable inference exhibits an inherent tension between weight hiding and public attribution: cryptographic protocols alone cannot bind an anonymous commitment hash to a public model release without either dropping weight hiding (`--published`) or anchoring commitments in transparency-logged multi-party voucher governance.

---

## 9. Conclusion

We answer our four research questions across the exact verified scope established on Lucid Computing's hosts:

1. RQ1 (Formal-verification scaling): Yes. Across 27 patches on FlashProve v0.20.0 (only 6 `.lean`-touching patches, zero protocol edits, zero top-level soundness theorem edits, and identical `FV.lower*` checksums), we lifted bounds B1 to B5, proved two-pass modular `addStates` exact at 44.0 KiB static smem (Proposition 1), proved 4-bit coarse / 43.95-bit shared-term dyadic slack in `MixExpertsTotal.total.size` (Proposition 2), and replayed `lean/tools/check.sh` across 3,428 files and 121,409 theorems with zero `sorry` on two x86-64 hosts. Formal closure remains bounded by unlisted key status (`readable/` unadapted), `proved/check.sh`'s `../SUMS` halt after 428 passing proofs, and unrun GPU `scan_calls.py` / `start.py test` suites.
2. RQ2 (Squared-ReLU gauge invariance): Paired power-of-two rescaling on 336,168 outlier pairs (0.27% of routed neurons across 15 shards) restores untouched converter feasibility across blocks 1, 3, and 5 with 15/15 bit-exact shard reversibility and exact unclamped-BF16 invariance (Theorem 1). Under FlashProve's exact Lean operator $\Phi_e$, stride-4 scaling gives identically zero mid-range quantization drift on $[2^{-13}, 2^{15})$, deterministic Cauchy-Schwarz clamp exclusion ($\ge 7.92\times$ margin on all realizable post-RMSNorm inputs), and pre-square floor residual below $2^{2 e_{\text{def}} - 32}\|D_{i,j}\|_2$ strictly on $[0, 2^{-13})$ (Proposition 3). Empirical `bf16_mixed.py` testing covered one prompt in block 1; blocks 3 and 5, shifted-neuron activation coverage, and extremal post-rescaling exponents await RFC 0008.
3. RQ3 (8x H200 systems and overhead): Materializing 949 direct BF16 views (`--ultra-files`) cuts the host page-cache walk by 1.061 TB to 1.101 TB, fitting 112-slot proving inside `1,349.91 GB` host RAM (`143.75 GB` static HBM floor; runtime 112-slot peak HBM unrecorded). We archived and verified on Lucid hosts two 18.4 MB exact-score (`G = 0`), 8-slot, 1K-context, single-token greedy proofs (`one-reply` ZK of 1 reply + 7 fillers; `eight-replies` `--published` of 8 replies), verifying on CPU in `25.65 s` / `25 s` with Lean (`klv`) and pure-Rust `fv` after ~5 h build + `vk` derivation (~6 h with Lean replay). Both use an unlisted key and stand-in `detects nothing` safeguard. Separate auxiliary 15-batch steady-state runs (`541.2 tok/s` / `32.8x` at 112 slots; `362.6 tok/s` / `48.9x` at 8 slots; linear intercept `7.85 s` vs. `1.780 s/slot`) passed only prover self-checks and represent unverified lower bounds against eager, NVLS-off BF16 vLLM prefill.
4. RQ4 (TCB, unit economics, and governance): Secret-PRF ZK hides weights at the cost of open-weight attribution, whereas `--published` restores attribution at `1.04 h` warm / `3.84 h` fresh 8x H200 setup cost while adding `run/ultra_ingest.py` and untested `run/ultra_files.py` to the Tier-3 TCB. Under commit-before-sample auditing, 112-slot BF16 proving adds `+3.3% to +78.8% [est]` GPU-hours at `0.1%` to `1%` sampling (contingent on RFC 0013 calibration), while production accountability requires transparency-logged quorum vouchers, explicit handling of ZDR/HIPAA/GDPR retention and multi-tenant prompt privacy, and clear scoping to short-context workloads.

Completing production readiness rests on four open Phase 1 gates: client-verifying a 112-slot multi-token proof, closing `readable/` / `proved/check.sh` / GPU `addStates` / `--ultra-files` differential tests, running RFC 0008 and RFC 0013 calibration with a real safeguard, and securing an external third-party audit.

---

## Mandatory academic disclosures

**Delta over companion engineering report.** This manuscript formalizes and extends Lucid Computing's companion NemoFlash engineering report (`docs/blog/proving-nemotron-3-ultra.md` in [34]). Both share the same underlying 27+1-patch fork (`2353306`), two verified 8-slot proof artifacts, 30 unverified steady-state timing logs, 16 vLLM invocations, Lean replay checksums, and verbatim verifier outputs. Newly contributed in this paper are: (1) formal Definitions 1 and 2, Theorem 1, and Propositions 1 through 3 with complete mathematical proofs (including exact stride-4 mid-range homogeneity, deterministic post-RMSNorm Cauchy-Schwarz clamp exclusion, `< 2^{-32}` pre-square floor residual, exact Lean BCS ROM soundness/0.30-bit reconciliation, and `addStates` / `MixExpertsTotal` arithmetic proofs); (2) the three-layer formal theorem-chain breakdown and `121,410 -> 121,409` / `../SUMS` / MIR-check audit; (3) systematic literature positioning across 47 live-verified citations and cross-paradigm threat-model criteria; (4) complete executable-toolchain TCB accounting, linear batch-scaling and roofline reconciliation, cloud unit-economics sensitivity modeling, transparency-log governance and TEE-setup feasibility analysis, and ZDR/HIPAA/GDPR lifecycle analysis; and (5) reproducible vector figures and structured provenance Appendices A through C.

**Data and artifact availability.** Source patches (`fork/patches/0001..0027`), specifications, Python tools, and RFCs are released under Apache-2.0 at https://github.com/Lucid-Computing/NemoFlash [34]. Both 8-slot proofs, commitment proofs, receipts, verification scripts (`verify/`), anonymized run records, and overhead logs (`overhead/`) are archived in Discussion #71 (`nemoflash-ultra-proofs.tar.gz`, `71,854,631 B`, 130 checksums). NVIDIA Nemotron 3 Ultra weights and tokenizer live on Hugging Face under `OpenMDW-1.1` at pinned revision `77df655d5e9f8362164ed14dd8b48f8bce657498` [27]. Private cluster logs for early CPU/Lean/conversion jobs and the 30 unverified overhead proof binaries are excluded from the public archive (Table B.1).

**Author contributions, ethics, funding, and AI-tool disclosure.** This research was led and executed by NemoFlash maintainers at Lucid Computing with internal Lucid Computing funding and no external sponsor influence. Experiments used public open-weight checkpoints and synthetic/public multilingual prompts with zero human-subjects data; multi-tenant retention friction, verification centralization, and stand-in safeguard limits are disclosed in Section 7. AI coding and writing assistants aided repository engineering, log parsing, and editing; Lucid Computing maintainers verified all theorems, proofs, numbers, Lean replays, and verifier outputs directly against primary sources and tool outputs.

---

## References

[1] C. Lund, L. Fortnow, H. Karloff, and N. Nisan, "Algebraic Methods for Interactive Proof Systems," *Journal of the ACM*, vol. 39, no. 4, pp. 859-868, 1992. https://doi.org/10.1145/146585.146605

[2] A. Fiat and A. Shamir, "How To Prove Yourself: Practical Solutions to Identification and Signature Problems," in *CRYPTO '86*, LNCS vol. 263, Springer, pp. 186-194, 1987. https://doi.org/10.1007/3-540-47721-7_12

[3] J.-P. Aumasson, S. Neves, Z. Wilcox-O'Hearn, and C. Winnerlein, "BLAKE2: Simpler, Smaller, Fast as MD5," in *ACNS 2013*, LNCS vol. 7954, Springer, pp. 119-135, 2013. https://doi.org/10.1007/978-3-642-38980-1_8

[4] S. Goldwasser, Y. T. Kalai, and G. N. Rothblum, "Delegating Computation: Interactive Proofs for Muggles," *Journal of the ACM*, vol. 62, no. 4, pp. 1-64, 2015. https://doi.org/10.1145/2699436

[5] E. Ben-Sasson, A. Chiesa, and N. Spooner, "Interactive Oracle Proofs," in *TCC 2016-B*, LNCS vol. 9986, Springer, pp. 31-60, 2016. https://doi.org/10.1007/978-3-662-53644-5_2

[6] S. Ames, C. Hazay, Y. Ishai, and M. Venkitasubramaniam, "Ligero: Lightweight Sublinear Arguments Without a Trusted Setup," in *Proc. ACM CCS 2017*, pp. 2087-2104, 2017. https://doi.org/10.1145/3133956.3134104

[7] R. Canetti et al., "Fiat-Shamir: From Practice to Theory," in *Proc. ACM STOC 2019*, pp. 1082-1090, 2019. https://doi.org/10.1145/3313276.3316380

[8] M. Nagel, M. van Baalen, T. Blankevoort, and M. Welling, "Data-Free Quantization Through Weight Equalization and Bias Correction," in *Proc. IEEE/CVF ICCV 2019*, pp. 1325-1334, 2019 (arXiv:1906.04721). https://doi.org/10.1109/ICCV.2019.00141

[9] S. Setty, "Spartan: Efficient and General-Purpose zkSNARKs Without Trusted Setup," in *CRYPTO 2020*, LNCS vol. 12172, Springer, pp. 704-737, 2020. https://doi.org/10.1007/978-3-030-56877-1_25

[10] A. Chiesa and E. Yogev, "Tight Security Bounds for Micali's SNARGs," in *TCC 2021*, LNCS vol. 13042, Springer, pp. 401-434, 2021. https://doi.org/10.1007/978-3-030-90459-3_14

[11] L. de Moura and S. Ullrich, "The Lean 4 Theorem Prover and Programming Language," in *CADE 28*, LNCS vol. 12699, Springer, pp. 625-635, 2021. https://doi.org/10.1007/978-3-030-79876-5_37

[12] T. Liu, X. Xie, and Y. Zhang, "zkCNN: Zero Knowledge Proofs for Convolutional Neural Network Predictions and Accuracy," in *Proc. ACM CCS 2021*, pp. 2968-2985, 2021. https://doi.org/10.1145/3460120.3485379

[13] D. R. So, W. Manke, H. Liu, Z. Dai, N. Shazeer, and Q. V. Le, "Primer: Searching for Efficient Transformers for Language Modeling," in *NeurIPS*, vol. 34, pp. 11881-11895, 2021 (arXiv:2109.08668).

[14] S. Ho and J. Protzenko, "Aeneas: Rust Verification by Functional Translation," *Proc. ACM Program. Lang. (ICFP)*, vol. 6, pp. 711-741, 2022. https://doi.org/10.1145/3547647

[15] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Re, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," in *NeurIPS*, vol. 35, pp. 16344-16359, 2022 (arXiv:2205.14135).

[16] E. Ben-Sasson, D. Carmon, Y. Ishai, S. Kopparty, and S. Saraf, "Proximity Gaps for Reed-Solomon Codes," *Journal of the ACM*, vol. 70, no. 5, pp. 1-57, 2023. https://doi.org/10.1145/3614423

[17] W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. ACM SOSP 2023*, pp. 611-626, 2023. https://doi.org/10.1145/3600006.3613165

[18] K. D. Conway, C. So, X. Yu, and K. Wong, "opML: Optimistic Machine Learning on Blockchain," arXiv:2401.17555, 2024. https://arxiv.org/abs/2401.17555

[19] T. Dao and A. Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," in *ICML*, PMLR vol. 235, pp. 10041-10071, 2024 (arXiv:2405.21060).

[20] H. Sun, J. Li, and H. Zhang, "zkLLM: Zero Knowledge Proofs for Large Language Models," in *Proc. ACM CCS 2024*, pp. 4405-4419, 2024 (arXiv:2404.16109). https://doi.org/10.1145/3658644.3670334

[21] Y. Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving," in *USENIX OSDI 24*, pp. 193-210, 2024 (arXiv:2401.09670).

[22] J. Zhu, H. Yin, P. Deng, A. Almeida, and S. Zhou, "Confidential Computing on NVIDIA Hopper GPUs: A Performance Benchmark Study," arXiv:2409.03992, 2024. https://arxiv.org/abs/2409.03992

[23] J. M. Ong et al., "TOPLOC: A Locality Sensitive Hashing Scheme for Trustless Verifiable Inference," arXiv:2501.16007, 2025. https://arxiv.org/abs/2501.16007

[24] Y. Wang, "Zero-Knowledge Proof Based Verifiable Inference of Models (ZK-DeepSeek)," arXiv:2511.19902, 2025. https://arxiv.org/abs/2511.19902

[25] NVIDIA, "NVIDIA Nemotron 3: Efficient and Open Intelligence," arXiv:2512.20856, Dec. 2025. https://arxiv.org/abs/2512.20856

[26] NVIDIA, "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning," arXiv:2604.12374, Apr. 2026; checkpoint https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16

[27] NVIDIA, "Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning," arXiv:2606.15007, Jun. 2026; checkpoint (OpenMDW-1.1, rev `77df655d5e9f8362164ed14dd8b48f8bce657498`) https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16

[28] Attestable, "Proving LLMs at Scale," 17 Aug. 2026. https://attestable.com/blog/proving-llms-scale (accessed 2026-12-28).

[29] E. Kapelko, L. Neuwirth, and J. Petrie, "VerInf: zero-knowledge proofs of LLM inference," 2026 (companion draft by J. Petrie, "VerInf: Zero-Knowledge Proofs of Inference for Frontier-Scale Models on a Single Machine," 23 July 2026). https://github.com/JamesPetrie/VerInf (accessed 2026-12-28).

[30] Anthropic, "Progress on provable inference for large language models," 2 Nov. 2026. https://www.anthropic.com/research/provable-inference (accessed 2026-12-28).

[31] L. Song, "FlashProve-Next: Verifiable Inference for Production LLM APIs," arXiv:2611.33741, Nov. 2026. https://arxiv.org/abs/2611.33741

[32] Attestable, "Provable Security Is How We Survive ASI," 4 Dec. 2026. https://attestable.com/blog/provable-security-survive (accessed 2026-12-28).

[33] Anthropic, "Progress on FlashProve: New features and improved efficiency," 17 Dec. 2026; FlashProve v0.20.0 (`c0b901329435f3060a9b98720529ef1d5575ae69`): https://www.anthropic.com/research/progress-on-flashprove and https://github.com/anthropics/FlashProve (accessed 2026-12-28).

[34] Lucid Computing, "NemoFlash: Proving NVIDIA Nemotron 3 Ultra (550B-A55B) Inference with FlashProve and Public Proof Archive (Discussion #71)," Dec. 2026. https://github.com/Lucid-Computing/NemoFlash and https://github.com/Lucid-Computing/NemoFlash/discussions/71 (accessed 2026-12-28).

[35] A. G. Bosshard, J. Bootle, and C. Sprenger, "Formal Verification of the Sumcheck Protocol," in *2024 IEEE 37th Computer Security Foundations Symposium (CSF)*, pp. 605-619, 2024 (arXiv:2402.06093). https://doi.org/10.1109/CSF61375.2024.00014

[36] J. B. Almeida et al., "Machine-checked ZKP for NP relations: Formally Verified Security Proofs and Implementations of MPC-in-the-Head," in *Proc. ACM CCS 2021*, pp. 2587-2600, 2021. https://doi.org/10.1145/3460120.3484771

[37] A. Erbsen, J. Philipoom, J. Gross, R. Sloan, and A. Chlipala, "Simple High-Level Code for Cryptographic Arithmetic: With Proofs, Without Compromises," in *2019 IEEE Symposium on Security and Privacy (SP)*, pp. 1202-1219, 2019. https://doi.org/10.1109/SP.2019.00005

[38] J. Protzenko et al., "EverCrypt: A Fast, Verified, Cross-Platform Cryptographic Provider," in *2020 IEEE Symposium on Security and Privacy (SP)*, pp. 983-1002, 2020. https://doi.org/10.1109/SP40000.2020.00114

[39] S. Boldo and G. Melquiond, "Flocq: A Unified Library for Proving Floating-Point Algorithms in Coq," in *2011 IEEE 20th Symposium on Computer Arithmetic (ARITH)*, pp. 243-252, 2011. https://doi.org/10.1109/ARITH.2011.40

[40] E. Ben-Sasson, I. Bentov, Y. Horesh, and M. Riabzev, "Fast Reed-Solomon Interactive Oracle Proofs of Proximity," in *ICALP 2018*, LIPIcs vol. 107, Schloss Dagstuhl, pp. 14:1-14:17, 2018. https://doi.org/10.4230/LIPIcs.ICALP.2018.14

[41] B. E. Diamond and J. Posen, "Succinct Arguments over Towers of Binary Fields," in *EUROCRYPT 2025, Part IV*, LNCS vol. 15604, Springer, pp. 93-122, 2025. https://doi.org/10.1007/978-3-031-91134-7_4

[42] B.-J. Chen, S. Waiwitlikhit, I. Stoica, and D. Kang, "ZKML: An Optimizing System for ML Inference in Zero-Knowledge Proofs," in *Proc. EuroSys 2024*, ACM, pp. 560-574, 2024. https://doi.org/10.1145/3627703.3650088

[43] W. Qu et al., "zkGPT: An Efficient Non-interactive Zero-knowledge Proof Framework for LLM Inference," in *34th USENIX Security Symposium (USENIX Security 25)*, pp. 2045-2063, Aug. 2025. https://www.usenix.org/conference/usenixsecurity25/presentation/qu-zkgpt

[44] B. Laurie, "Certificate Transparency," *ACM Queue*, vol. 12, no. 8, pp. 10-19, 2014. https://doi.org/10.1145/2668152.2668154

[45] Z. Newman, J. S. Meyers, and S. Torres-Arias, "Sigstore: Software Signing for Everybody," in *Proc. ACM CCS 2022*, pp. 2353-2367, 2022. https://doi.org/10.1145/3548606.3560596

[46] S. Casper et al., "Black-Box Access is Insufficient for Rigorous AI Audits," in *Proc. ACM FAccT 2024*, pp. 2254-2272, 2024 (arXiv:2401.14446). https://doi.org/10.1145/3630106.3659037

[47] M. Chrapek, M. Copik, E. Mettaz, and T. Hoefler, "Confidential LLM Inference: Performance and Cost Across CPU and GPU TEEs," in *2025 IEEE International Symposium on Workload Characterization (IISWC)*, pp. 84-98, 2025 (arXiv:2509.18886). https://doi.org/10.1109/IISWC66894.2025.00017

---

## Appendix A. Complete 27+1 patch TCB inventory

Table A.1 lists all 27 patches on upstream `c0b9013` (fork commit `23533063368f5e9a627ba44c50f2dce65a63660d`, tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`) plus `verify/published.patch` used solely for Proof 2 setup.

**Table A.1. Complete 27+1 patch series inventory and TCB impact.**

| Patches | Series / RFC | Summary | Subsystem | TCB and soundness impact |
| --- | --- | --- | --- | --- |
| `0001` to `0002` | S1 / 0002 | `NEMOFLASH.md` index; `.github/nemoflash/lint.py` and 6 CI workflows | Docs / CI | None |
| `0003` to `0007` | S2 / 0004 | NemotronH config normalizer, `nemotron-ultra.model`, `--pinned`, `ultra_config.py` | Config / setup | None (operator pin guard) |
| `0008` | S3 / 0007 | B1: depth cap 48 to 64 in `functions/hybrid/takes.py` | Python planner | None (Lean allowed 96) |
| **`0009`** | **S4 / 0005** | B2: `Scan.ok` (`heads <= 256 /\ members < 256`), `MixScanTop.wide`, 8 proofs | **Lean `KL/`** | **Soundness TCB:** widens `Scan.ok`, weakens internal `wide`, re-proved |
| `0010` | S4 / 0005 | B3: two-pass `addStates` in `scan_folds.cu`; `cards <= 32` (`DslWalkFloats.lean:109`) | CUDA + `cards` | Prover only (`cards` read only by `def carded`, no theorem) |
| **`0011`** | **S4 / 0005** | B2/B3: `scan.py`, `scan_steps.cu` 256-thread block, `takes.py`, `DslMember.lean:66` | Python/CUDA/**Lean** | **Soundness TCB:** widens `Dsl.sized` (`<= 32` bf16) |
| **`0012`** | **S5 / 0006** | B4: `MixExperts.lean:14` (`Experts.ok`: `shared <= 2^14`) | **Lean `KL/`** | **Soundness TCB:** widens `Experts.ok` (`norm_num`, Prop. 2) |
| `0013` | S5 / 0006 | B4: `experts.py`, `takes.py` shared hidden to 16,384 | Python planner | None |
| `0014` | S5 / 0006 | B5: `takes.py` (`<= 2^22`) and `DslWalkFloats.lean:110` (`cards <= 2^19`) | Python + `cards` | None (`cards` read only by `def carded`, no theorem) |
| `0015` | S5 / 0006 | B5: `ULTRA_WIDE` shape in `functions/hybrid/rules.py` | Python planner | None |
| `0016` to `0019` | S6 / 0009 | `NEMOFLASH_CARD_BYTES` rooms, H200 `start.py`/`fit.py`, `kept_gib` past $2^{34}$ | Planner/prover/setup | None (memory/disk placement) |
| `0020` | S7 / 0008 | `run/setup.py --gains FILE` custom gain loader (still enforces `(C1)` to `(C3)`; unused in Proofs 1 and 2) | Setup | None (could not bypass empty interval in blocks 1, 3, 5; Section 5) |
| `0021` | S8 / 0012 | `run/write.py` 8 GiB/card KV cache cap | Writer | None |
| `0022` to `0023` | S9 / 0010 | `examples/ultra-bf16.*` (1K, 8K) and `tests/unseen/ultra.*` | Specs / tests | **Audit TCB (Modes B/C/D):** model/constraints correspondence |
| `0024` | S10 / 0014 | `tests/ultra_scan.py` CPU scan inputs at 256 live heads | Tests | None |
| **`0025`** | **S11 / 0011** | `proved/FV/{Exe/Lower,Sources}.lean`, `run/ultra_build.sh`, `tests/ultra_lower.sh` | **Proved lowerer** | **TCB binding:** binds `fv` to fork `KL`; `FV.lower*` unchanged |
| **`0026`** | **S12 / 0018** | `run/ultra_ingest.py` reversible 0.27% rescaling + `run/ultra-1k-8.par` | Ingest / params | **Tier-3 Attribution TCB:** modifies 15 shards; zero Lean/protocol edit |
| **`0027`** | **S13 / 0019** | `run/ultra_files.py` (`--ultra-files`) materializing 949 direct BF16 views | Provider layout | **Tier-3 Audit TCB (until RAM-resident hash-equivalence test runs)** |
| **`+1`** | 27 Dec bundle | `verify/published.patch`: adds `"--published"` to `run/ultra_files.py:202` | Setup flag | **Drops weight hiding** for `eight-replies`; zero verifier edit |

---

## Appendix B. Archive and job-ID provenance manifest

Table B.1 maps every cited run to either the public proof archive (`nemoflash-ultra-proofs.tar.gz`) or Lucid Computing's private cluster archive. Numbers backed exclusively by private logs (raw clash counts in Table 7, 15/15 shard round-trip, 4,097-prompt sweep, single-prompt `bf16_mixed.py`, tmpfs 1,670-file walk including 6 unenumerated tape filenames, and 22 December Lean/`proved/check.sh`/MIR logs) are explicitly flagged as unarchived. These 7 private Slurm log groups and the 6 tape filenames were withheld from immediate bundling because raw cluster logs contain unsanitized internal hostnames, mount paths, and operational job identifiers pending sanitization, and raw `.lake/check/axioms.*` dumps from the 22 December Lean runs were not retained outside cluster scratch.

**Table B.1. Provenance manifest for cited runs, archived logs, and private-archive records.**

| Job ID or artifact | Description | Public archive status (`nemoflash-ultra-proofs.tar.gz`) |
| --- | --- | --- |
| `job 21101` | 24 Dec Proof 1 setup, control, run, prove (Machine-A) | Public: `records/one-reply/{setup,prove}.{log,json,timing.json}`, `{control,run}.{json,timing.json}`, `report.json`, `proofs/one-reply/` |
| `job 21384` | 24 Dec Proof 1 `take` + CPU verify (Machine-B) | Public: `records/one-reply/verify.{log,json,timing.json}`, `take.{json,timing.json}` |
| 24 Dec `control`/`run`/`take` stdout | Raw stdout logs from 24 Dec writer/take steps | Unarchived (excluded; JSON manifests and timings are public in `records/one-reply/`) |
| `job 21950` | Post-Proof-1 GPU card test (`148.2 GB`/card cleared) | Public: `records/one-reply/card-test-after.log` |
| `job 19762` & `21949` | 23 Dec Machine-C `vk` + 24 & 27 Dec Lean rechecks | Public: `records/key-machine-C.log`, `records/one-reply/recheck-machine-C.log`, `records/recheck-both-machine-C.log` |
| 27 Dec `eight-replies` | Proof 2 `--published` setup + prove + verify (Machine-A) | Public: `records/eight-replies/{setup,ask-write-prove-verify}.log`, `proofs/eight-replies/` |
| 27 Dec overhead runs | 8-slot and 112-slot logs + 16 vLLM runs + `traffic.json` | Public logs: `overhead/{prove-8,prove-112}.log`, `fit-112.json`, `traffic.json`, `vllm-*.jsonl`, `report-output.txt`, `code/` (30 proof binaries excluded) |
| 27 Dec arm64 `--quick` | Unmodified `c0b9013` Docker check (arm64 Mac) | Public: `records/quick-check-arm64.log`, `verify/{Dockerfile,recheck.py,published.patch}` |
| `job 14049`, `14267`, `14124`, `14139`, `14196`, `14280` | 22 Dec `lean/tools/check.sh`, `proved/check.sh`, CUDA build, card test, Charon/Aeneas MIR `alike.sh` | **Private cluster archive only** (unarchived pending hostname/path sanitization; summaries in `fork/README.md` [34]; raw `.lake/check/axioms.*` dumps not retained outside cluster scratch) |
| `job 12249`, `12344`, `natconvert-14102`, `17935`, `17438` | Rescaling search, 96-gain/`bf16_mixed.py`, 15/15 shard round-trip, 4,097-prompt sweep, tmpfs 1,670-file walk | **Private cluster archive only** (unarchived pending hostname/path sanitization; summaries in RFC 0018 and RFC 0019 [34]; 6 tape filenames under `0/tape/` and `0/tapes/` unrecorded) |

**Table B.2. Split proof archive files and SHA-256 digests published in Discussion #71 [34].**

| File | Exact bytes | SHA-256 |
| --- | ---: | --- |
| `nemoflash-ultra-proofs.tar.gz.part01.zip` | `20,000,170` | `975cd057ed69c500345912bcad5379e2f80bdbc3bbf373c3e149771955480609` |
| `nemoflash-ultra-proofs.tar.gz.part02.zip` | `20,000,170` | `09d0b98972389ba19821ef737c691e2160682d82f4336ce982dcbd0849239511` |
| `nemoflash-ultra-proofs.tar.gz.part03.zip` | `20,000,170` | `99d26f028c55c308d9967530205b1775fa3602a22e1c2ee0da2515c39b4e7c96` |
| `nemoflash-ultra-proofs.tar.gz.part04.zip` | `11,854,801` | `b7555df47122e7182d28bd4466f4e6194459c3959dd6e401f344b00675d8dc13` |
| Reassembled `nemoflash-ultra-proofs.tar.gz` | `71,854,631` | `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3` |

---

## Appendix C. Tier 1, Tier 2, and Tier 3 independent verification commands

### C.1 Reassemble archive and verify all 130 checksums

Download `part01.zip` through `part04.zip` from Discussion #71 [34] into an empty folder (use `shasum -a 256` on macOS):

```sh
set -eu
for z in nemoflash-ultra-proofs.tar.gz.part0*.zip; do unzip -o "$z"; done
cat nemoflash-ultra-proofs.tar.gz.part01 nemoflash-ultra-proofs.tar.gz.part02 \
    nemoflash-ultra-proofs.tar.gz.part03 nemoflash-ultra-proofs.tar.gz.part04 > nemoflash-ultra-proofs.tar.gz
echo "769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3  nemoflash-ultra-proofs.tar.gz" | sha256sum -c -
tar -xzf nemoflash-ultra-proofs.tar.gz && cd nemoflash-ultra-proofs
sha256sum -c SHA256SUMS && export PKG="$PWD"
```

### C.2 Tier 1: `--quick` check on unmodified upstream FlashProve `c0b9013` (laptop)

```sh
(
set -eu; cd "$(mktemp -d)"
git clone https://github.com/anthropics/FlashProve
git -C FlashProve checkout c0b901329435f3060a9b98720529ef1d5575ae69
docker build -f "$PKG/verify/Dockerfile" -t flashprove-check FlashProve
for p in one-reply eight-replies; do
  docker run --rm -v "$PKG:/pkg:ro" flashprove-check \
    python3 -I -B /pkg/verify/recheck.py "/pkg/proofs/$p" /fp /tmp/work --quick
done; echo ALL DONE
)
```

### C.3 Tier 2: Lean replay, plain `fv`, both key digests, and from-scratch `vk`

Requires x86-64 Linux (`elan` Lean 4.33.1 `819816b2`, `rustup`, Python 3.12, `g++` 13, `~70 GB [est]` disk, `45.98 GiB` RAM; `~5 h` for build plus `vk` derivation, or `~6 h` including `lean/tools/check.sh`). Running `sh proved/build.sh plain` before `./build.sh road verifier proved` builds pure Aeneas `fv` without unproved `fast/` files. Running `bash proved/check.sh` passes all 428 Lean proofs, axioms, replay, and unit tests before halting at line 101 (`../SUMS`) because patch `0025` updates `FV.Note.{mark,twinMark}` and `FV.sources` relative to upstream `../SUMS` (Section 4, Table 5).

```sh
(
set -eu; W=$(mktemp -d); cd "$W"
git clone https://github.com/Lucid-Computing/NemoFlash && cd NemoFlash
git checkout ddcbb2da438468a1dfede6096ce909125d4f2f8d
python3 tools/fork.py materialize "$W/fork" && cd "$W/fork"
test "$(git rev-parse HEAD)" = 23533063368f5e9a627ba44c50f2dce65a63660d
git diff c0b901329435f3060a9b98720529ef1d5575ae69..HEAD -- lean/ proved/ examples/ run/ultra-1k-8.par client/
bash lean/tools/check.sh
./build.sh fetch && sh proved/build.sh plain && ./build.sh road verifier proved
export KL="$W/KL" NEMOFLASH_CARD_BYTES=150108897280 PLANNERS=4
bash run/ultra_build.sh
for p in one-reply eight-replies; do
  K="$PKG/proofs/$p/key"
  ./fp digest "$K/model" examples/ultra-bf16.model
  ./fp digest "$K/constraints" examples/ultra-bf16.constraints
  ./fp digest "$K/par" run/ultra-1k-8.par
done
for p in one-reply eight-replies; do
  python3 -I -B "$PKG/verify/recheck.py" "$PKG/proofs/$p" "$W/fork" "$W/work"
done; echo ALL DONE
)
```

### C.4 Tier 3: Recomputing `--published` commitment and steady-state overhead

Reproducing `49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a` requires 8x H200 (>=3.3 TiB NVMe, 2+ TiB RAM), NVIDIA's pinned checkpoint (`ce700824...`), and auditing both `run/ultra_ingest.py` (`0026`) and `run/ultra_files.py` (`0027`):

```sh
git -C "$W/fork" apply "$PKG/verify/published.patch"
python3 -I -B -u "$W/fork/run/ultra_ingest.py" derive "$ORIGINAL" \
  "$W/NemoFlash/configs/ultra-checkpoint.sha256" "$DERIVED"
echo "d3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847  $DERIVED/derived.sha256" | sha256sum -c -
NEMOFLASH_CARD_BYTES=150108897280 python3 "$W/fork/run/index.py" \
  "$W/fork/examples/ultra-bf16.model" "$W/fork/examples/ultra-bf16.constraints" \
  "$W/fork/run/ultra-1k-8.par" "$KEYS" --kept --hiding
python3 "$W/fork/run/setup.py" "$DERIVED/checkpoint" "$KEYS/prover" "$SITE" \
  --pinned "$DERIVED/derived.sha256" --ultra-files --published --mark "$MARKS" --log "$OFFHOST_LOG"
```

Recomputing the steady-state overhead table requires plain Python only:

```sh
cd "$PKG/overhead" && python3 -I code/report.py \
  vllm-first-five.jsonl,vllm-six-more.jsonl traffic.json \
  8=prove-8.log 112=prove-112.log | diff - report-output.txt && echo SAME
```
