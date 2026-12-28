# NemoFlash: Formally verified zero-knowledge inference proofs for a 550B-parameter hybrid Mamba-2 and Mixture-of-Experts model in native BF16

**Author:** Lucid Computing  
**Artifacts and correspondence:** https://github.com/Lucid-Computing/NemoFlash (Apache-2.0; weights and tokenizer under NVIDIA OpenMDW-1.1); public proof archive in Discussion #71 (`nemoflash-ultra-proofs.tar.gz`, 71,854,631 bytes, SHA-256 `769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3`) [34].  
**Date:** 28 December 2026  
**Keywords:** verifiable inference, zero-knowledge proofs, interactive oracle proofs, Lean 4 formal verification, Mamba-2, Mixture-of-Experts, bfloat16, trusted computing base.

---

## Abstract

Cryptographic verifiable inference lets an untrusted API provider prove that served large language model (LLM) replies come from committed weights without hardware enclaves or client-side GPU re-execution. Prior open-source, publicly verifiable end-to-end systems reached 400B total and 17B active parameters per token on Meta Llama 4 Maverick. We present NemoFlash, a 27-patch fork of Anthropic's Lean 4 verified dual-field interactive oracle proof (IOP) system FlashProve v0.20.0 (`c0b9013`) that scales end-to-end native-BF16 inference proofs to NVIDIA Nemotron 3 Ultra 550B-A55B (549.31B committed backbone, 560.52B stored including an excluded 11.22B multi-token prediction head, 54.99B active/token) across all 108 blocks (60 FlashProve layers) on one 8x NVIDIA H200 node without modifying the proof protocol or weakening any top-level soundness theorem statement.

Scaling past 400B hits three barriers beyond static limits: (1) a Hopper `sm_90a` shared-memory cliff at 32 Mamba-2 heads/group and five formal bounds, resolved by a two-pass modular `addStates` CUDA kernel (44.0 vs. 116.0 KiB smem) and six `.lean`-touching patches replayed across 3,428 files and 121,409 theorems on Lean 4.33.1 with zero `sorry`; (2) an empty gain-exponent interval in FlashProve's untouched converter across 3 of 48 routed expert layers, resolved via degree-2 squared-ReLU homogeneity across 336,168 neuron pairs (0.27%, 15 shards) with bit-exact shard reversibility and bounded asymmetric effects under FlashProve's non-homogeneous operator $\Phi_e$; and (3) a 2.162 TB host page-cache walk overflowing 2 TiB RAM, cut by 1.061 TB to 1.101 TB via 949 direct BF16 views (`--ultra-files`).

We archive and verify across Lucid hosts two 18.43 to 18.44 MB exact-score (`G = 0`) 8-slot proofs: `one-reply` (secret-PRF weight-hiding ZK) and `eight-replies` (public-weight validity under `--published`, adding a one-word allowlist patch). Both verify on CPU in ~25 s with Lean (`klv`) and pure-Rust `fv` after one-time Lean build (~3 h) and from-scratch key derivation (1 h 57 m 14 s, 45.98 GiB / 49.37 GB RSS), and pass `--quick` generic IOP checks on unmodified `c0b9013`. Separate unverified synthetic-token benchmarks measure 541.2 tok/s (32.8x vs. eager, NVLS-off BF16 vLLM prefill; ~39x `[est]`) at 112 slots (28.70 MB, self-check only) and 362.6 tok/s (48.9x; ~59x `[est]`) at 8 slots. We qualify our milestones against Attestable's closed-source December 2026 modified integer GLM-5.3 report (754B / ~40B active) and state six upfront scope limits.

---

## 1. Introduction

Hosted frontier language models run behind closed APIs where users cannot verify from returned text whether a provider executed full-precision frontier weights, substituted a quantized or distilled surrogate, reduced Mixture-of-Experts (MoE) capacity, or altered outputs. Hardware Trusted Execution Environments (TEEs) constrain runtime overhead below 7% for typical LLM queries on Hopper GPUs [22], yet anchor integrity in silicon manufacturers and enclave firmware. Software-only cryptographic verifiable inference removes hardware trust from execution integrity by binding served tokens to committed weights via a succinct proof verified against a formal arithmetic specification [12, 20, 29, 30, 33].

Open-source, publicly verifiable end-to-end cryptographic proofs previously peaked at 400B total and 17B active parameters per token on Meta Llama 4 Maverick (`VerInf` [29] and Anthropic `FlashProve v0.20.0` [33], alongside 120.7B/12.2B NVIDIA Nemotron 3 Super [26]). Scaling a formally verified prover past 400B in native `bfloat16` (BF16) hits coupled walls across Lean 4 predicate bounds, GPU shared-memory occupancy, floating-point converter feasibility, and operating-system host memory.

We study these walls on **NVIDIA Nemotron 3 Ultra 550B-A55B** [27], a 108-block hybrid Mamba-2 [19], NoPE grouped-query attention (GQA), and LatentMoE checkpoint with 549,308,968,960 committed backbone parameters (560,524,578,816 stored with its excluded 11.22B multi-token prediction head) and 54,985,076,736 active parameters per token. Every block family in Ultra exists in FlashProve's `functions/hybrid` BF16 route [33], letting us isolate scale barriers directly across four research questions:

1. RQ1 (Formal-verification scaling): Can a Lean 4 verified dual-field IOP prover scale past 400B to a 549.3B-parameter (55.0B active) hybrid Mamba-2 and LatentMoE model in native BF16 without changing the cryptographic protocol or weakening any top-level soundness theorem?
2. RQ2 (Squared-ReLU gauge invariance under non-homogeneous semantics): When a frontier BF16 checkpoint triggers an empty gain-exponent interval in a stock fixed-floor, fixed-clamp converter, how does degree-2 homogeneity of squared-ReLU ($\text{ReLU}^2$) [13] restore feasibility with bit-exact shard reversibility, what asymmetric threshold and floor-residual effects arise under $\Phi_e$, and how does the transform alter commitment attribution?
3. RQ3 (Single-node 8x H200 systems and overhead regimes): What shared-memory, HBM3e, host page-cache, and batch-amortization walls govern native-BF16 proving of a 1.099 TB model on one 8x H200 (2 TiB RAM) node, and why do cold-load ratios (2.65x) distort steady-state overhead?
4. RQ4 (Per-mode TCB and stakeholder economics): How do weight-hiding zero-knowledge proofs (`one-reply`, secret PRF) and public-weight validity proofs (`eight-replies`, `--published`) differ in guarantees and trusted computing base (TCB), and what compute cliff separates lightweight checking, formal key auditing, and open-weight attribution?

### Summary of contributions

We deliver five results backed by formal proofs, Lean builds, and archived artifacts [34]:

1. Surgical Lean 4 and CUDA scaling past 400B (Section 4): Across a 27-patch fork (`2353306`), we lift bounds B1 to B5 via 6 `.lean`-touching patches (zero top-level theorem or `FV.lower*` changes, replayed across 3,428 files and 121,409 theorems with zero `sorry`), prove two-pass modular `addStates` exact at 44.0 KiB static smem (Proposition 2), and prove 4-bit coarse overall / 43.95-bit shared-term slack in `MixExpertsTotal.total.size` (Proposition 3).
2. Squared-ReLU gauge theory under non-homogeneous $\Phi_e$ (Section 5): We resolve empty converter intervals in blocks 1, 3, and 5 across 336,168 pairs (0.27%, 15 shards), proving exact degree-2 real/unclamped-BF16 invariance, converter term invariance, and 15/15 shard reversibility (Theorem 1) alongside asymmetric threshold shifts $e_{\text{eff}}(q) = e_{\text{new}} - q$ and floor residual bounds $\le 2^{2 e_{\text{def}} - 20} \|D_{i,j}\|_2$ under $\Phi_{e_{\text{new}}}$ (Proposition 1).
3. Single-node 8x H200 memory engineering (Sections 6.1 and 6.2): Materializing 949 direct BF16 views (`--ultra-files`, patch `0027`) cuts the OS page-cache walk by 1.061 TB to 1.101 TB across 1,670 files, with byte-exact HBM3e, host RAM (`1,349.91 GB`), and setup timing reconciliations.
4. Two verified 8-slot proofs and steady-state overhead dissection (Sections 6.3 and 6.4): We archive `one-reply` (secret-PRF ZK) and `eight-replies` (`--published`), verified with Lean (`klv`) and pure-Rust `fv` plus from-scratch key derivation and negative controls, and separate cold-load ratios (2.65x) from 15-batch steady-state throughput (`541.2` / `362.6 tok/s`, prover self-check only).
5. Per-mode TCB matrix and three-tier verification economics (Section 7): We formalize the open-weight provenance paradox, isolate Machine-B (`without fast/`) vs. Machine-C (`with fast/`) TCBs, and quantify costs across Tiers 1 to 3.

### Qualified milestones and six upfront scope limits

As of 28 December 2026, Nemotron 3 Ultra (549.31B committed / 560.52B stored / 54.99B active) is: (a) the largest model with an open-source, publicly verifiable, full end-to-end cryptographic inference proof (1.37x total and 3.2x active over Llama 4 Maverick in VerInf [29] and FlashProve [33]); (b) the largest model publicly reported as proved end to end in native BF16 without quantization; and (c) at 55.0B active parameters/token, the highest active compute per token reported for an end-to-end cryptographic proof. We do not claim the unqualified largest model ever proved in zero knowledge: on 4 December 2026, Attestable published a closed-source report [32] claiming 78-layer proofs of a modified integer-quantized GLM-5.3 (754B-class, ~40B active, up to 1M context, ~3.5 MB proof, ~200 ms verify on 8x H200) and integer Maverick without public code, verifier binaries, formal proofs, or proof artifacts.

Six explicit scope limits govern every result: (1) both verified proofs cover single-token greedy continuations (`limit = 1, temp = 0`) at 1K context rather than 112-slot multi-token batches or 8K context; (2) committed weights apply a shard-reversible, unclamped-BF16-exact power-of-two rescaling to 0.27% of routed expert neurons whose non-homogeneous $\Phi_e$ behavior was spot-checked on one prompt in `bf16_mixed.py`, leaving RFC 0008 open; (3) neither commitment embeds a model name, so NVIDIA attribution rests on our run records unless an 8x H200 auditor recomputes `49179085...` under `--published` while auditing `ultra_ingest.py`; (4) `vk = fbb40e66...` is unlisted on upstream `client/kits.txt`, excluding Anthropic's Rust-verifier theorem and requiring our 27-patch fork for Lean checks; (5) `readable/` has 2 unadapted files (for listed keys only), `proved/check.sh` stopped at upstream `../SUMS` after 428 passing proofs, `start.py test` and standalone GPU `scan_calls.py` / `compute-sanitizer` tests have not run, and all four replay hosts belonged to Lucid with no external audit yet; and (6) both proofs use FlashProve's stand-in safeguard placeholder (`detects nothing`), while all 30 overhead proofs passed only prover self-checks without client verification.

Binary IEC (`KiB`, `MiB`, `GiB`, `TiB`) and decimal SI (`KB`, `MB`, `GB`, `TB`) units appear beside exact byte counts and measurement tools (`nvidia-smi`, `cudaMemGetInfo`, `/usr/bin/time -v`, `st_blocks * 512`). Extrapolations carry `[est]`, and absent metrics are marked explicitly as unrecorded. Sections 2 to 9 cover related work, formal model, B1 to B5 scaling, squared-ReLU rescaling, systems evaluation, TCB economics, limitations, and conclusions.

---

## 2. Background and related work

Cryptographic verifiable inference builds on algebraic interactive proofs: the sum-check protocol [1], layered circuit delegation (GKR) [4], and Interactive Oracle Proofs (IOPs) [5], which yield transparent sublinear arguments such as Ligero [6] and Reed-Solomon proximity tests in the Johnson regime [16], compiled via Fiat-Shamir [2, 7, 10] with BLAKE2b [3] and Spartan/Spark sparse linear algebra [9].

`zkCNN` [12] applied GKR and sum-check to convolutional networks, and `zkLLM` [20] extended sum-check with `tlookup` and `zkAttn` to 13B integer LLaMA-2 (~2.5 tok/s on A100). `VerInf` [29] achieved open-source end-to-end integer proofs for 400B/17B-active Meta Llama 4 Maverick via Ligero (14.3 hours, 93.6 GB proofs on one DGX Spark). Anthropic's `FlashProve` [30, 33] (v0.20.0, Apache-2.0, `c0b9013`) paired dual-field Reed-Solomon IOPs with a Lean 4 [11] soundness library (`lean/KL`) and an Aeneas-translated [14] pure-Rust verifier (`proved/FV`), proving Maverick and NVIDIA Nemotron 3 Super (120.7B / 12.2B [26]) at high throughput on 8x H100 (Table 1).

Commercial closed-source reports and partial-circuit schemes occupy distinct categories. Attestable reported closed-source benchmarks on Gemma 4 31B in August 2026 [28] and on modified integer-quantized GLM-5.3 (754B-class / ~40B active) and Maverick in December 2026 [32] with no public code, verifier, formal proofs, or downloadable proof files. `FlashProve-Next` [31] audits Qwen3-30B-A3B-FP8 using spot-checked sampled circuits rather than a full forward pass, while `ZK-DeepSeek` [24] benchmarks 8 isolated DeepSeek-V3 submodules in `o1js`/Kimchi on CPU without a full 61-layer proof. Table 1 keeps NemoFlash's published Lean-verified 8-slot deliverables strictly separate from its unverified 112-slot throughput runs, and Figure 4 plots total versus active parameter scaling across all categories.

**Table 1. End-to-end, commercial, and partial cryptographic LLM inference systems as of 28 December 2026.**

| System | Date | Model and precision | Total / active params | Full end-to-end proof? | Open source and public proofs? | Measured proving speed | Proof size and CPU verify |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| **NemoFlash: Published 8-slot proofs (verified)** [34] | Dec 24 & 27, 2026 | NVIDIA Nemotron 3 Ultra (native BF16; 0.27% rescaled) | **549.3B / 55.0B** (560.5B stored) | Yes (all 60 FlashProve layers, 1K ctx, `limit = 1, temp = 0`; 1 ZK + 1 `--published`) | Yes (2 proofs in Discussion #71; 27 patches + `published.patch`) | 8x H200: 200.7 s / 192 s cold-start; 362.6 tok/s steady-state (45.32/GPU, 48.9x eager BF16 vLLM)* | 18.43 to 18.44 MB; ~25 s w/ Lean (Lucid hosts; ~5 h one-time build + `vk`) |
| **NemoFlash: 112-slot throughput run (unverified)** [34] | Dec 27, 2026 | NVIDIA Nemotron 3 Ultra (native BF16; 0.27% rescaled) | 549.3B / 55.0B | Prover self-check only (synthetic 501+500 tok; never client-verified) | Timing logs archived; 30 proof binaries excluded | 8x H200: 541.2 tok/s (67.65/GPU; 32.8x eager/NVLS-off BF16 vLLM; ~39x `[est]`)* | ~28.70 MB (never checked by client verifier) |
| Anthropic FlashProve v0.20.0 [30, 33] | Dec 17, 2026 | Llama 4 Maverick (10/12-bit int, BF16); Nemotron 3 Super (12-bit int, BF16) | 400B / 17B; 120.7B / 12.2B | Yes (1K to 256K ctx) | Yes (Apache-2.0) | 8x H100 (per GPU): 3,680 (10-bit), 2,900 (12-bit hiding), 852 (BF16 Maverick), 627 (BF16 Super) | 23.2 to 24.7 MB (1K); 0.3 to 0.6 s 1-core |
| VerInf [29] | 2026 | Llama 4 Maverick (int, Ligero) | 400B / 17B | Yes (1,000-token pass) | Yes | 1x DGX Spark: ~0.02 tok/s (14.3 hours) | 93.6 GB; 17.7 h (20 cores) |
| Attestable (commercial) [32] | Dec 4, 2026 | Modified GLM-5.3 (int, 78 layers); Llama 4 Maverick (int) | 754B-class / ~40B; 400B / 17B | Claimed (up to 1M ctx on GLM-5.3; 1K on Maverick) | No (closed-source; no public code, verifier, or proof) | 8x H200: GLM-5.3 131 tok/s/GPU (64K) to 42 (1M); Maverick ~1,200 tok/s/GPU (~9,500/node) | GLM-5.3: ~3.5 MB, ~200 ms 1-thread; Maverick: 2.77 MB, 40 ms |
| Attestable (commercial) [28] | Aug 17, 2026 | Google Gemma 4 31B (dyn. 8-bit int linear + FP non-linear) | 31B / 31B | Claimed | No (closed-source) | 1x H100: 77.69 tok/s (4K, batch 4) | 5.55 MiB; 251.40 ms (all configs: 4.35 to 7.92 MiB; 157 to 648 ms) |
| FlashProve-Next [31] | Nov 2026 | Qwen3-30B-A3B-FP8, Qwen3-4B | 30B / 3B | Partial (spot-checked sampled circuit) | Yes (Qwen3-4B proof shipped) | 1x GPU: 50 to 114 s prove stage | 8.39 MB container; 283 to 391 ms |
| ZK-DeepSeek [24] | Nov 2025 | DeepSeek-V3 submodules (o1js/Kimchi) | *(671B / 37B target)* | No (8 isolated components only) | Code/weights; no full proof | CPU (i9-14900KF): 2,447 to 204,138 s/component (56.7 h for one $24 \times 7168 \times 512$ GeMM) | 32 to 36 KB/component |
| zkLLM [20] | 2024 | LLaMA-2 13B (integer) | 13B / 13B | Yes | Yes | 1x A100: ~2.5 tok/s batched | ~0.2 MB |

*Table 1 footnote: (*) NemoFlash steady-state ratios compare native-BF16 proving against an `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, `disable_custom_all_reduce=True` BF16 vLLM 0.35.0 prefill baseline (Section 6.4); Anthropic's 12 to 22x BF16 ratio [33] compares Maverick on H100 against FP8-expert vLLM.*

![Figure 4: Verifiable Frontier LLM Inference Landscape as of 28 December 2026](figures/fig4_landscape_scaling.pdf)

**Figure 4.** *Verifiable frontier LLM scaling (total vs. active parameters per token, log-log, as of 28 December 2026). Open-source full end-to-end ZK systems (`zkLLM` [20], `FlashProve` [33], `VerInf` [29], NemoFlash [34]) are separated from closed-source commercial announcements (`Attestable` [28, 32]) and partial/component-only benchmarks (`FlashProve-Next` [31], `ZK-DeepSeek` [24]).*

Three non-ZK paradigms offer different cost-trust trade-offs (Table 2): hardware TEEs (NVIDIA Confidential Computing on Hopper/Blackwell, Intel TDX, AMD's SEV-SNP [22]), optimistic fraud proofs (`opML` [18]), and locality-sensitive activation hashing (`TOPLOC` [23]).

**Table 2. Operational cost-trust comparison across verifiable-inference paradigms.**

| Paradigm | Trust root | Serving overhead | Finality latency | Runtime and guardrail scope | Cross-GPU float tolerance | Weight hiding vs. open-weight attribution |
| --- | --- | --- | --- | --- | --- | --- |
| Hardware TEEs (NVIDIA CC, Intel TDX, AMD's SEV-SNP) [22] | Silicon vendor, firmware, physical isolation | Low (<7% typical LLM queries on Hopper [22]) | Synchronous (real time) | Whole runtime, guardrails, and serving stack | Exact native GPU execution | Hides weights; attestation binds binary and weights directly |
| Optimistic ML (`opML`) [18] | Economic bonds and $\ge 1$ honest watchdog | Near 1x unchallenged | Delayed (challenge window) | Deterministic re-executed runtime | Deterministic tie-breaking or fault-proof tolerance | Public weights required; open attribution is native |
| Activation hashing (`TOPLOC`) [23] | Validator re-execution and statistical LSH | Low on server; validator GPU cost | Asynchronous spot checks | Open-weight forward activations | High (LSH tolerates cross-GPU FP drift) | Open weights required; no cryptographic weight hiding |
| Cryptographic IOP proofs (FlashProve / NemoFlash) [33, 34] | BLAKE2b in ROM, Lean-verified verifier, commitment voucher | High (32.8x to 48.9x vs. eager BF16 vLLM; ~3 to 7x int on H100 [33]) | Asynchronous (batched) | Committed model and safeguard circuit only | Strict: defined exact-sums arithmetic (and H100 MMA for long BF16) | Open-weight provenance paradox: secret PRF blocks attribution; `--published` enables attribution at 1.1 TB setup cost |

*Table 2 footnote: Hybrid stacks can run one-time weight commitment (`setup.py`) inside a TEE to attest that an open checkpoint produced a secret-PRF commitment hash while keeping ongoing inference proofs software-only.*

NVIDIA's Nemotron 3 family [25, 26, 27] pairs Mamba-2 structured state-space blocks [19] with NoPE GQA and LatentMoE layers using non-gated squared-ReLU ($\text{ReLU}^2$ [13]) experts and a sigmoid router with FP32 bias. Because FlashProve v0.20.0 built `functions/hybrid` for Nemotron 3 Super [26, 33], Nemotron 3 Ultra (`77df655d` [27]) is the largest open model whose every block kind already has a Lean-verified BF16 specification, unlike MLA, Gated DeltaNet, KDA, or MXFP4 checkpoints (DeepSeek-V3/V4, Kimi K3, GLM-5, Qwen3.5/3.8). Choosing the BF16 route over FlashProve's 12-bit integer `functions/super` route avoided rewriting Super-hardcoded symbolic widths in `lean/KL/NemBase.lean` (`d = 4096`, `latent = 1024`) while proving exact BF16 semantics first.

---

## 3. Formal model, semantics, and threat model

FlashProve does not prove bit-for-bit identity with PyTorch, vLLM [17], or FlashAttention [15], which round per fused tile. It proves a 42-grade closeness score comparing served tokens against committed weights under a formally specified BF16 exact-sums function $F_{\text{FP}}$.

### Preliminaries and notation

Let $\mathbb{F}_p$ be FlashProve's `prime128` field with $p = 2^{128} - 9 \cdot 2^{32} + 1$ ($v_2(p-1) = 32$), and let $\mathbb{F}_{2^{128}}$ be the quadratic extension of $\mathbb{F}_{2^{64}}$ (`binary128`). Let $\mathbb{B}_{16} \subset \mathbb{R} \cup \{\pm\infty, \text{NaN}\}$ be IEEE-754-aligned `bfloat16`: 1 sign bit, 8-bit biased exponent (bias 127; normal exponents $E \in [-126, 127]$, subnormal exponent $-126$ with step $2^{-133}$), and 7 explicit significand bits, so every finite nonzero normal equals $(-1)^s (1 + m \cdot 2^{-7}) 2^E$. For $x \in \mathbb{R}_{>0}$, write $\operatorname{frexp}(x) = (\mu, k)$ with $\mu \in [0.5, 1)$ and $x = \mu \cdot 2^k$.

### Definition 1: FlashProve graded verifiable-inference NP relation

Fix a kept verifier key $\mathsf{vk}$ encoding model specification digest $h_{\text{spec}}$ (architecture, layer kinds, exact-sums function $F_{\text{FP}}$, and 42-grade scoring rules), tokenizer digest $h_{\text{tok}}$, batch capacity $B \in \{8, 112\}$ slots of length $L = 1024$ tokens ($1001$ request tokens plus $23$ safeguard question tokens), and mode $\mathsf{mode} \in \{\mathsf{zk}, \mathsf{pub}\}$. The NP relation $\mathcal{R}_{\text{FP}}(\mathsf{vk}, \mathsf{mode})$ consists of public statements $\mathsf{x}$ and private witnesses $\mathsf{w}$:

- Public statement: $\mathsf{x} = \big(\mathsf{vk},\; C_M,\; C_S,\; h_{\text{tok}},\; \{(P_i, Y_i, \tau_i, \ell_i, \sigma_i, \mathbf{g}_i, \mathbf{b}_i)\}_{i=1}^{B}\big)$, where $C_M, C_S$ are BLAKE2b Merkle commitments to Reed-Solomon-encoded model weights $W_M$ and safeguard weights $W_S$; $(P_i, Y_i)$ are slot $i$'s prompt and served reply token IDs; $(\tau_i, \ell_i, \sigma_i)$ are temperature, token limit, and Gumbel seed; $\mathbf{g}_i = (G_i, K_i, E_i) \in \{0,\dots,6\} \times \{0,1,2\} \times \{0,1\}$ is the 42-grade closeness tuple; and $\mathbf{b}_i \in \{0,1\}^8$ are the 8 revealed safeguard bits.
- Private witness: $\mathsf{w} = (W_M, W_S, \rho_M, \rho_S, \mathcal{A})$, holding weight tensors, PRF encoding seeds, and execution trace $\mathcal{A}$.
- Predicate: $(\mathsf{x}, \mathsf{w}) \in \mathcal{R}_{\text{FP}}(\mathsf{vk}, \mathsf{mode})$ holds iff: (1) $W_M \in \mathbb{B}_{16}^{N_M}$ and $W_S$ lie in valid representation sets with $C_M = \mathsf{Com}(W_M; \rho_M)$ and $C_S = \mathsf{Com}(W_S; \rho_S)$, where $\mathsf{mode} = \mathsf{pub}$ (`--published`) fixes the model PRF key deterministically to $K_{\text{pub}} = \mathsf{H}_{\text{seeds}}(9, \text{"published"}) \,\|\, \text{"keyed streams"}\cdot 0^*$ (`upstream:run/setup.py:501`) while $\mathsf{mode} = \mathsf{zk}$ samples $K_M$ uniformly at random ($K_S$ stays fresh in both modes); and (2) $F_{\text{FP}}(W_M, W_S; P_i, Y_i)$ yields trace $\mathcal{A}$ whose per-token logit gaps $\gamma_{i,t} = \max_v(\text{logit}_{i,t}[v] - \text{logit}_{i,t}[y_{i,t}] + D(\sigma_i, \tau_i, t, v))$ (in $2^{-10}$-nat units, clipped at `clip = 2816` $= 2.75$ nats) satisfy $(G_i, K_i, E_i)$ and reveal $\mathbf{b}_i$ for all $i$. For an $m$-token reply (`upstream:spec/ENDS.md:44-51`), $G_i$ bounds the sum of clipped gaps across 7 levels ($(m+128)\times\{0, 2^{-8}, \dots, 2^{-4}\}$ nats or unconstrained), $K_i$ bounds gaps exceeding $2.75$ nats across 3 levels ($\{0, 1+\lfloor m/1024 \rfloor, m\}$), and $E_i \in \{0, 1\}$ marks termination on a stop token with gap $< 0.5$ nat. At $G_i = K_i = E_i = 0$ with $\tau_i = 0$ and $\ell_i = 1$, every served token is an exact argmax of $F_{\text{FP}}(W_M; P_i)$.

**Open-weight provenance paradox.** Neither $\mathsf{vk}$ nor $C_M$ embeds a checkpoint name. Secret-PRF $\mathsf{mode} = \mathsf{zk}$ hides weights (statistical distance $\le 2^{-187.0}$), preventing external parties from linking $C_M$ to NVIDIA's checkpoint; `--published` drops weight hiding so an 8x H200 auditor can recompute $C_M$ from public weights.

### Dual-field IOP stack and anchored ROM soundness

FlashProve compiles a public-coin IOP [5] via BCS Fiat-Shamir [2, 7, 10] with BLAKE2b [3] proof-of-work, combining masked sum-checks [1], Johnson-regime Reed-Solomon proximity tests [16], and Spartan/Spark sparse linear-algebra delegation [9]. `prime128_binary128` pairs $\mathbb{F}_p$ (arithmetic sum-checks and weight sheets) with $\mathbb{F}_{2^{128}}$ (64-row binary roots fingerprinting bit-tables) and a late random 126-bit prime $q' \in (2^{125}, 2^{126})$ for exact dyadic BF16 remainder checks (`spec/PROTOCOL.md:5,53-55`, `spec/SECURITY.md:189`). Clients also verify two one-time commitment proofs (`keep/weights.proof`, ~8.23 MB; `keep/safeguard.proof`, ~0.63 MB) certifying valid BF16 formats and tying active copy openings to the master table.

In the random-oracle model (ROM), upstream's Lean-verified BCS theorem (`FinalTop.lean`, `BareCompiled.lean`, `spec/SECURITY.md:193`) bounds forging probability after $Q$ hash queries by $\approx Q \cdot \varepsilon_{\text{round}} + \varepsilon_{\text{total}} + O(Q^2 / 2^{256})$. On our audited 8-slot key (`run/ultra-1k-8.par`, `vk = fbb40e66...`, `security = 128`, `work = 23`), `records/key-machine-C.log` measures worst-round worked error $\varepsilon_{\text{round}} = 2^{-129.99}$ and total worked error across all 8 programs (`proof`, `ranges`, `guard`, `link`, `guard-link`, 3 indexes) of $\varepsilon_{\text{total}} = 2^{-120.93}$ (`klv keep`: $2^{-121.23} < 2^{-120}$). Unworked error is $2^{-101.72}$, giving a `19.21`-bit aggregate work gain rather than `23.00` because `work = 23` applies to batch query openings while sum-check, binary-fold, chain, and fixed-matrix distance rounds carry 0 to 21 bits. `klq` confirms `hashes a batch up to 2^48: YES`. Secret-PRF weight-hiding distance stays $\le 2^{-187.0}$ (threshold $2^{-180}$) for up to `proofs = 17,000` batches, trials, and ties per copy (`17,408` batches and `7,972` links audited) before rotating to a fresh copy (`link`). Finally, outside points $z = 3 r^2$ (`spec/SECURITY.md:199`, `spec/MACHINE.md:56`) miss the multiplicative subgroup of squares up to evaluation-domain size $n \le 2^{31}$, capping hiding proofs at 8 interleaved cards (`cards * r + k`).

### Formal threat model, trust boundaries, and non-guarantees

A malicious provider $\mathcal{P}^*$ ($Q$ ROM queries) controls GPUs, vLLM, the Python planner, the CUDA prover, and network delivery, and may substitute quantized or smaller models, drop experts, alter outputs, or behave honestly only on anticipated audit requests. Figure 1 partitions the pipeline across three verification tiers.

![Figure 1: End-to-End NemoFlash Proving Pipeline and Three-Tier Trust Boundary Schematic](figures/fig1_architecture_tcb.pdf)

**Figure 1.** *End-to-end NemoFlash pipeline and three-tier trust boundaries. The converter (`--ultra-files`) and 8x H200 prover (B1 to B5, two-pass `addStates`) sit outside soundness. Soundness rests on Lean 4 `klv` and pure-Rust Aeneas `fv` (Tier 2); `--published` attribution (Tier 3) adds `run/ultra_ingest.py` to the auditor's TCB.*

Five explicit non-guarantees bound this model: (1) no formal prompt-privacy theorem (`--published` hides neither weights nor prompts); (2) no coverage of serving stacks, PyTorch/vLLM rounding, or external guardrails (only the stand-in placeholder ran here); (3) provider-enforced `proofs = 17,000` copy rotation (exceeding it weakens hiding, not soundness); (4) no cherry-picking protection without commit-before-sample transcript signing (Section 8); and (5) unlisted key status with pending `readable/` and external third-party audits.

---

## 4. Scaling FlashProve past 400B: bounds B1 to B5, two-pass CUDA `addStates`, and Lean 4 re-proofs

Ultra scales Super's exact block kinds by 4.55x in committed backbone parameters (549.31B vs. 120.67B) and 4.49x in active parameters (54.99B vs. 12.23B). Routed experts comprise 515.40B parameters (93.83% of the backbone, 128.8 GB/card across 48 MoE layers on 8 cards), forcing layer-by-layer host-RAM streaming on every batch. Table 3 maps all five upstream BF16 hybrid bounds (B1 to B5) broken by Ultra and their widenings across our 27-patch fork (`23533063368f5e9a627ba44c50f2dce65a63660d`, tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`; complete 27+1 list in Table A.1).

**Table 3. Nemotron 3 Super versus Ultra against upstream FlashProve v0.20.0 BF16 hybrid bounds and fork widenings (B1 to B5).**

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

*Table 3 footnote: (*) `ME` = Mamba-2 + MoE, `M` = standalone Mamba-2, `*E` = NoPE Attention + MoE. Ultra's 11,215,609,856-parameter MTP head is excluded. Computed from NVIDIA's pinned `config.json` [27] via `tools/nemotron_params.py` [34].*

### Lifting depth, Mamba-2 width, and expert row bounds (B1, B2, B5)

Depth (B1, patch `0008`) was a Python-only ceiling (`takes.py:33`, 48 to 64; Lean allowed 96). Per-card expert rows (B5, patches `0014` and `0015`) hit 327,680 against $2^{18}$; code audit confirmed 64-bit `i64` indexing in `functions/exact/product.cu:81,354`, 32-bit offsets under $2^{32}$ ($6.7 \times 10^8$/card), and only non-refusing heuristics at $2^{19}$, allowing Python and non-theorem `cards` to move to $2^{19}$ rows/card (`ULTRA_WIDE`).

For Mamba-2 width (B2, patches `0009` and `0011`), auditing `scan*.{py,cu,cuh}` showed no 14-bit channel sentinel sat behind $d_{\text{inner}} < 2^{14}$ (`WHOLE_BITS = 14` bounds B/C magnitudes; `seat` already reached 511 from 193 heads upward). In `functions/hybrid/scan_steps.cu:30,106,116`, `REQUIRE(s.heads < 256)` (`:106`) guarded `findSteps`, which has `__launch_bounds__(256)` (`:30`) and launched `heads / 32 * 32 + 32` threads (`:116`, 288 at 256 heads) only to pad seats past $2 \cdot \text{heads}$; since `roundUp(512, 128) = 512 = 2 * 256`, clamping the launch width to `std::min(s.heads / 32 * 32 + 32, 256)` covers all 256 heads cleanly. In Lean, patch `0009` widened `Scan.ok` to `K.heads <= 256 /\ K.members < 256`, relaxed internal helper `MixScanTop.wide` from `< 2^14` to `<= 2^14` (`total.size` already used `.le`), and updated 8 proof scripts to project `K.members < 256`.

### Two-pass modular `addStates` for 32 heads per group (B3)

Ultra's 32 heads per group broke `addStates` (`functions/hybrid/scan_folds.cu`, `own <= OWN * TEAMS = 16`). Splitting 8 groups of 32 into 16 groups of 16 was rejected because FlashProve ties Mamba's gated group-RMSNorm width to `members * 64`, which would change norm semantics. Doubling `TEAMS` from 4 to 8 scales `partial[TEAMS][TEAMS][2][32]` quadratically and doubles per-pass signed accumulation. Patch `0010` instead launches two stream-serialized 16-member passes on `c.stream`.

#### Proposition 2 (Two-pass modular `addStates` exactness, limb safety, and Hopper occupancy)

*In `functions/hybrid/scan_folds.cu` (patch `0010`), let $M = \text{own} = \text{heads}/\text{groups} \in \{2, 4, \dots, 32\}$, let $q$ be the drawn prime modulus (`MOD_Q`), and fix $\text{OWN} = 4$, $\text{TEAMS} = 4$, $\text{PASSES} = 2$, $\text{WINDOWS} = 3$. For each active entry $(t, g, k)$ ($k \in \{0, \dots, 127\}$), let $A_m(t, g, k) = \sum_{r=0}^3 w_{m,r} 2^{32r} \in \mathbb{Z}$ be member $m$'s exact signed multi-word contribution (`scan_model.py:225-232`). Partition $\{0, \dots, M-1\} = I_0 \sqcup I_1$ with $I_0 = \{0, \dots, \min(16, M)-1\}$ and $I_1 = \{16, \dots, M-1\}$. Then two-pass stream-serialized `addStates` (`base` $\in \{0, 16\}$ on `c.stream`) satisfies:*

1. *(Exact equivalence modulo $q$)* *With $w_r^{(p)} = \sum_{m \in I_p} w_{m,r}$, zero-padded loads for `member >= s.own`, overwrite on pass 0 (`base == 0`), and $\mathbb{F}_q$ accumulation on pass 1 (`base == 16`),*
   $$\text{out}[t, g, k] \;=\; \text{joined}\!\big(w^{(0)}\big) +_{\mathbb{F}_q} \text{joined}\!\big(w^{(1)}\big) \;\equiv\; \sum_{m=0}^{M-1} A_m(t, g, k) \pmod q.$$
2. *(Signed `i64` carry headroom)* *Because $|I_p| \le 16$ per pass, every limb obeys upstream's $|w_r^{(p)}| \le 2^{63}-1$ bound, and the high carry word to `reduceSigned` (`prover/prime.h:59-63`) satisfies $|\text{high} \gg 64| < 2^{32} \ll 2^{58}$ (26 bits of margin).*
3. *(Hopper `sm_90a` static smem and occupancy)* *Two-pass `addStates` uses $45,056\text{ B} = 44.0\text{ KiB} \le 48\text{ KiB}$ static smem/CTA, whereas single-pass $\text{TEAMS} = 8$ blows up `partial` $4\times$ to $118,784\text{ B} = 116.0\text{ KiB}$, capping Hopper (227 KiB usable dynamic smem/SM) at $\lfloor 227/116 \rfloor = 1$ CTA/SM vs. up to $\lfloor 227/44 \rfloor = 5$ smem-limited CTAs/SM.*

*Proof.* (1) Each member's key load depends solely on $(t, g, m)$ and $B$, with `int4{}` zeros for `member >= s.own`. Inside `joined` (`scan_folds.cu:50-53`), $\text{low} = \text{i128}(w_0) + (\text{i128}(w_1) \ll 32)$ and $\text{high} = \text{i128}(w_2) + (\text{i128}(w_3) \ll 32) + (\text{low} \gg 64)$, and `reduceSigned((u128)high << 64 | (u64)low, high >> 64)` computes $\big((\text{u64})\text{low} + (\text{u64})\text{high}\cdot 2^{64} + (\text{high}\gg 64)\cdot 2^{128}\big) \bmod q$. By exact base-$2^{64}$ two's-complement decomposition, $(\text{u64})\text{low} + (\text{low}\gg 64)\cdot 2^{64} = w_0 + w_1 2^{32}$ and $(\text{u64})\text{high} + (\text{high}\gg 64)\cdot 2^{64} = w_2 + w_3 2^{32} + (\text{low}\gg 64)$; multiplying the second by $2^{64}$ and adding cancels $(\text{low}\gg 64)\cdot 2^{64}$ identically, leaving $\sum_{r=0}^3 w_r 2^{32r}$. Stream serialization on `c.stream` guarantees inter-pass global-memory visibility (with inactive groups zeroed via `cudaMemsetAsync` beforehand), so linearity of $\pi_q : \mathbb{Z} \to \mathbb{F}_q$ yields $\pi_q(\sum_r w_r^{(0)} 2^{32r}) +_{\mathbb{F}_q} \pi_q(\sum_r w_r^{(1)} 2^{32r}) = \pi_q(\sum_{m=0}^{M-1} A_m(t, g, k))$.
(2) Since $|w_r| \le 2^{63}$, $|\text{low}| \le 2^{63}(1+2^{32}) < 2^{96}$, giving $|\text{low} \gg 64| \le 2^{31}$, $|\text{high}| \le 2^{63}(1+2^{32}) + 2^{31} < 2^{96}$, and $|\text{high} \gg 64| < 2^{32} \ll 2^{58}$.
(3) With `Weighed` $= 48\text{ B}$, `int` $= 4\text{ B}$, and `longlong2` $= 16\text{ B}$, $\text{Smem}(\text{TEAMS}) = (4\,\text{TEAMS})\cdot 32 \cdot 48 + 32 \cdot 32 \cdot 4 + \text{TEAMS}^2 \cdot 2 \cdot 32 \cdot 16 = 6144\,\text{TEAMS} + 4096 + 1024\,\text{TEAMS}^2\text{ B}$. Thus $\text{Smem}(4) = 24,576 + 4,096 + 16,384 = 45,056\text{ B} = 44.0\text{ KiB}$, whereas $\text{Smem}(8) = 49,152 + 4,096 + 65,536 = 118,784\text{ B} = 116.0\text{ KiB}$, capping `sm_90a` at $\lfloor 227/116 \rfloor = 1$ CTA/SM. $\square$

Patch `0024` (`tests/ultra_scan.py`) checked CPU scan inputs at 256 live heads, and two-pass `addStates` ran end to end inside both Lean-verified 8-slot proofs. Standalone GPU runs of `tests/scan_calls.py` (`OWN` $\in \{2, 4, 16, 18, 30, 32\}$), `compute-sanitizer` racecheck/memcheck, and 1-pass vs. 2-pass latency benchmarks are unrecorded.

### Shared expert width and Lean dyadic budget slack (B4)

#### Proposition 3 (Lean 4 `MixExpertsTotal.total.size` bound preservation and slack)

*Let $E = (\text{pool}, \text{chosen}, \text{latent}, \text{picked}, \text{shared}) \in \mathbb{N}^5$ satisfy widened `Experts.ok` (`lean/KL/MixExperts.lean:14`, patch `0012`): $0 < \text{chosen} \le \text{pool} \le 1024$, $\text{chosen} \le 32$, $0 < \text{latent} \le 2^{11}$, $0 < \text{picked} \le 2^{13}$, $0 < \text{shared} \le 2^{14}$, $32 \mid \text{shared}$. For the exact unreduced MoE update $P.\text{update } w\, X\, t\, d \in \mathbb{Z}$ in `MixExpertsTotal.total.size` (`MixExpertsTotal.lean:163`), where $|\text{lift}| \le 2^{56}$, $|\text{square } y| \le 2^{30}$, and `Short` terms satisfy $|x| \le 2^{128}$:*

1. *(Dyadic ceiling preserved)*
   $$\big|P.\text{update } w\, X\, t\, d\big| \;\le\; \underbrace{\text{latent}\cdot 2^{256}}_{\le\, 2^{267}} \;+\; \underbrace{|\text{lift}|\cdot\text{shared}\cdot|\text{square}|\cdot 2^{128}}_{\le\, 2^{228}} \;=\; 2^{267} + 2^{228} \;<\; 2^{268} \;\le\; 2^{272}.$$
2. *(4-bit coarse overall and 43.95-bit shared-term slack)* *Against $2^{272}$, the coarse bound $2^{268}$ leaves $\log_2(2^{272}/2^{268}) = 4$ bits of headroom ($5 - \log_2(1 + 2^{-39}) \approx 5.0000$ bits exact). Holding the latent term at $2^{267}$, the remaining budget $B_{\text{rem}} = 2^{272} - 2^{267} = 31 \cdot 2^{267}$ exceeds the widened shared term $2^{228}$ by*
   $$\log_2\!\left(\frac{2^{272} - 2^{267}}{2^{228}}\right) \;=\; 39 + \log_2(31) \;\approx\; 43.9542\text{ bits}$$
   *(44.63 bits at Ultra's exact $\text{shared} = 10,240 = 5 \cdot 2^{11}$), while the shared term sits 39 bits below the latent term and 44 bits below $2^{272}$.*
3. *(Contrast with 0-bit `picked` slack and late-prime soundness)* *In `MixExpertsTotal.lean:115`, `picked` $\le 2^{13}$ saturates $2^5 \cdot 2^{75} \cdot 2^{13} \cdot 2^{30} \cdot 2^{128} = 2^{251}$ with 0 bits of slack (Ultra's 5,120 stays inside). Because $|P.\text{update}| \le 2^{272}$ holds unchanged, any nonzero integer discrepancy $\Delta \in (-2^{272}, 2^{272})$ admits at most $\lfloor 272/125 \rfloor = 2$ distinct prime divisors $q' \in (2^{125}, 2^{126})$, preserving late random-prime remainder soundness identically.*

*Proof.* (1) By the triangle inequality on `P.update` (`MixExperts.lean:33`), $|P.\text{update}| \le 2^{11}\cdot 2^{128}\cdot 2^{128} + 2^{56}\cdot 2^{14}\cdot 2^{30}\cdot 2^{128} = 2^{267} + 2^{228} < 2^{268} \le 2^{272}$, so Lean's `norm_num` closes unchanged. (2) Direct base-2 logarithms: $\log_2(2^{272}/2^{268}) = 4$, $\log_2((2^{272}-2^{267})/2^{228}) = 39 + \log_2(31) = 43.954196\dots$; substituting $5 \cdot 2^{11}$ adds $\log_2(8/5) \approx 0.6781$ bits to reach $44.6323$ bits. (3) $5+75+13+30+128 = 251$. If three distinct primes $> 2^{125}$ divided $\Delta \ne 0$, then $|\Delta| > 2^{375} > 2^{272}$, contradiction. $\square$

### Complete Lean 4 diff inventory and mechanical replay

Exactly 6 of 27 patches touch `.lean` files (`0009` to `0012`, `0014`, `0025`), editing 12 files in `lean/KL/` and 2 files in `proved/FV/` (Table 4). Zero files in `lean/Library/`, `lean/KL/Final*.lean`, `lean/KL/Keyed*.lean`, `lean/KL/Arch*.lean`, `lean/KL/Request*.lean`, `lean/KL/Eval*.lean`, or `lean-spec/` changed. Every top-level soundness theorem statement in `FinalTop.lean`, `BareCompiled.lean`, and `lean-spec/` is byte-identical to `c0b9013`, and all three lowering checksums (`FV.lower = 16664874762803081054`, `FV.lowerTwin = 6520822400312837870`, `FV.lowerJudge = 8059052028861321635`) stay unchanged; patch `0025` updates `FV.sources` so the fork refuses mismatched upstream verifier programs.

**Table 4. Complete diff of all `.lean` edits across the 27-patch fork relative to upstream `c0b9013`.**

| Patch | File and line | Symbol | Upstream (`c0b9013`) | Fork (`2353306`) | Theorem-read? | Polarity and effect |
| --- | --- | --- | --- | --- | --- | --- |
| `0009` | `lean/KL/MixScanRules.lean:22` | `Scan.ok` | `... /\ K.heads < 256` | `... /\ K.heads <= 256 /\ K.members < 256` | Yes (`limits`) | Precondition widening (`heads = 256` iff `groups >= 2`) |
| `0009` | `lean/KL/MixScanTop.lean:15` | `theorem wide` | `K.groups * K.frame.width < 2 ^ 14` | `K.groups * K.frame.width <= 2 ^ 14` | Yes (helper) | Internal weakening (`total.size` already used `.le`) |
| `0009` | 8 proof files (`MixScan*`, `MixLine`, `SaysHoused`, `MemberBf16*`) | Projections | Projected 4th conjunct `heads < 256` | Project 5th conjunct `members < 256` | Scripts only | No statement change |
| `0010` | `lean/KL/DslWalkFloats.lean:109` | `cards` (B3) | `S.heads <= 16 * S.groups` | `S.heads <= 32 * S.groups` | No (`Walk.lean:34`) | Non-theorem `cards` guard widening |
| `0011` | `lean/KL/DslMember.lean:66` | `Dsl.sized` | `n "heads" <= 16 * n "groups"` | `<= (if scheme = .bf16 then 32 else 16) * n "groups"` | Yes (`Model.concrete`) | Class-membership widening (`bf16` only) |
| `0012` | `lean/KL/MixExperts.lean:14` | `Experts.ok` | `E.shared <= 2 ^ 13` | `E.shared <= 2 ^ 14` | Yes (`total.size`) | Precondition widening (`norm_num`, Prop. 3) |
| `0014` | `lean/KL/DslWalkFloats.lean:110` | `cards` (B5) | `S.pool / 8 * S.picked <= 2 ^ 18` | `S.pool / 8 * S.picked <= 2 ^ 19` | No (`Walk.lean:34`) | Non-theorem `cards` guard widening |
| `0025` | `proved/FV/Exe/Lower.lean:16`, `Sources.lean:4` | `FV.Note.*`, `FV.sources` | Upstream `KL` marks and source hash | Fork `KL` marks and source hash | `rfl` binding | `FV.lower{,Twin,Judge}` checksums identical |

On 22 December 2026, `lean/tools/check.sh` passed from nothing on two separate Linux x86-64 machines (jobs `14049` and `14267`, 64 and 65 min, identical sum `61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55`), checking 3,428 files and 121,409 theorems (upstream had 121,410) on Lean 4.33.1 (`819816b2e0a3bf405af45ae5c7af2491d8f5bee6`) with zero `sorry` and only Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Patch `0027` touches nothing under `lean/`. Two formal-closure items remain open: `readable/Mixed/{ScanShape,FormatWords}.lean` still assume 4-conjunct `Scan.ok` (needed only for `emit`-listed keys, unused by our `klv keep` unlisted key), and `proved/check.sh` (job `14124`) passed all 428 proofs, axioms, replay, and tests before stopping at `FAILED: builds: not all are in ../SUMS`; `python3 start.py test` has not run.

---

## 5. Squared-ReLU gauge invariance under non-homogeneous converter semantics

With bounds B1 to B5 lifted, FlashProve's untouched converter (`functions/hybrid/experts_frame.py:53-68`) refused NVIDIA's pinned Ultra checkpoint (`77df655d`) on layer 0: `layer0/rest/latent_gain: floor or clamp would change this model`.

### Definition 2: Fixed-window squared-ReLU operator $\Phi_e$ and converter feasibility

In LatentMoE layer $l$ (checkpoint block $b$), let $g_{\text{norm}} \in \mathbb{B}_{16}^{8192}$ be RMSNorm weight, $W_{\text{fc1}} \in \mathbb{B}_{16}^{2048 \times 8192}$ be `fc1_latent_proj.weight`, and for routed expert $i \in \{0,\dots,511\}$ and neuron $j \in \{0,\dots,5119\}$, let $U_{i,j} \in \mathbb{B}_{16}^{2048}$ and $D_{i,j} \in \mathbb{B}_{16}^{2048}$ be row $j$ of up-projection $U_i$ and column $j$ of down-projection $D_i$.

1. *(Operator $\Phi_e$)* For layer-wide binary gain exponent $e \in [-24, 24]$, FlashProve scales $z_{i,j} = U_{i,j} \cdot x$ by $2^{-e}$, applies clipped squared-ReLU $\psi : \mathbb{R} \to [0, 2^{30}]$ (floor step $2^{-20}$ below $2^{-13}$, pre-square clamp $2^{15}$), and rescales output by $2^{2e}$:
   $$\psi(u) = \begin{cases} 0 & u \le 0, \\ \operatorname{round}_{\text{FP}}(u^2) & 0 < u < 2^{15}, \\ 2^{30} & u \ge 2^{15}, \end{cases} \qquad \Phi_e(U_{i,j}, D_{i,j}; x) = 2^{2e}\,\psi\!\big(2^{-e}(U_{i,j}\cdot x)\big)\,D_{i,j},$$
   with floor residual $|\delta(u)| = |\psi(u) - u^2| \le 2^{-20}$ for $|u| < 2^{-13}$.
2. *(Converter feasibility, `upstream:functions/hybrid/experts_frame.py:53-68`)* In FP64, set $\text{scale} = \sqrt{\frac{1}{2048}\sum_{r=0}^{2047}\|W_{\text{fc1}}[r,:] \odot g_{\text{norm}}\|_2^2}$, $s_{i,j} = \text{scale}\cdot\|U_{i,j}\|_2$, $d_{i,j} = \|D_{i,j}\|_2$, $T_{i,j} = s_{i,j}^2 d_{i,j}$, $\text{reach} = 1.01\sqrt{2048\cdot 8192} = 4136.96$, and $\text{usual} = Q_{0.25, i}\!\big(\sum_{t=0}^{4799} T_{i,(t)}\big)$ (25th percentile over $i$ of the bottom $15/16$ sorted terms). Exponent $e \in [-24, 24]$ is feasible iff:
   - (C1) $\operatorname{bf16}(\operatorname{bf16}(g_{\text{norm}} \cdot 2^{-e}) \cdot 2^e) = g_{\text{norm}}$,
   - (C2, clamp safety) $(\max_{i,j} s_{i,j}) \cdot \text{reach} < 2^{e + 15}$, and
   - (C3, faint-floor safety) $\text{faint}(e) \triangleq \max_i \sum_{j : s_{i,j} < 2^{e - 11}} T_{i,j} \le \text{usual} \cdot 2^{-12}$.

Constraint (C2) enforces a lower bound $e \ge e_{\text{clamp}}$, whereas (C3) enforces an upper bound $e \le e_{\text{faint}}$ because $\text{faint}(e)$ is non-decreasing in $e$ while $\text{usual}$ is fixed. Across 45 of 48 MoE blocks the interval is non-empty; in blocks 1, 3, and 5 (frame layers 0, 1, and 2), outlier rows cause $e_{\text{clamp}} > e_{\text{faint}}$ by $2.47$ to $10.81$ orders of magnitude (Table 5, Figure 2a).

**Table 5. Converter feasibility clash and RFC 0018 rescaling parameters in Ultra blocks 1, 3, and 5 (45 other MoE blocks untouched).**

| Block (layer) | Raw $e_{\text{def}}$ | $e_{\text{clamp}}$ | $\text{faint}(e_{\text{clamp}})$ | $\text{usual} \cdot 2^{-12}$ | Excess ($\log_{10}$) | Target $e_{\text{new}}$ | Shift $q$ (`-2q` max) | Shifted pairs (% of 2.62M) | Table SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Block 1 (L0) | $-7$ | $-10$ | $1.23617 \times 10^{-16}$ | $1.91977 \times 10^{-27}$ | $10.81$ | $-23$ | $[-16, 0]$ ($+32$) | 7,570 (0.29%) | `2bc236b9...` |
| Block 3 (L1) | $-4$ | $-7$ | $5.60334 \times 10^{-14}$ | $1.16927 \times 10^{-24}$ | $10.68$ | $-20$ | $[-16, 0]$ ($+32$) | 72,094 (2.75%) | `87f1439f...` |
| Block 5 (L2) | $-3$ | $-6$ | $1.56427 \times 10^{-12}$ | $5.25936 \times 10^{-15}$ | $2.47$ | $-11$ | $[-8, 0]$ ($+16$) | 256,504 (9.78%) | `21f40e5a...` |
| **Total (48 blocks)** | n/a | n/a | n/a | n/a | n/a | n/a | Stride 4 | **336,168 (0.27% of 125.8M)** | 15/232 shards (`74.79 GB`) |

*Table 5 footnote: Raw clash diagnostics from job `12249`; 96/96 gain checks passed in job `12344` [34]. Post-rescaling $e_{\text{new}} = \text{target}$ is asserted byte-for-byte on `weights/layer{0,1,2}/rest/latent_gain` (`run/ultra_ingest.py:281-286`).*

![Figure 2: Converter Exponent Clash and RFC 0018 Rescaling Dynamics](figures/fig2_rescaling_dynamics.pdf)

**Figure 2.** *Converter exponent clash and RFC 0018 resolution across Ultra blocks 1, 3, and 5. (a) On raw NVIDIA weights, clamp safety ($e \ge e_{\text{clamp}}$) and faint-floor safety leave an empty feasible interval ($\varnothing$); RFC 0018 pulls the binary exponent $\operatorname{frexp}(\max_{i,j} \widetilde{s}_{i,j}).\text{exponent}$ down by 8 to 16 octaves to $e_{\text{new}} \in \{-23, -20, -11\}$ (pass) while preserving every converter term $\widetilde{T}_{i,j} = T_{i,j}$. (b) Rescaled outlier neuron counts (336,168 pairs = 0.27% of 125.8M; 0 across the other 45 MoE blocks), per-block shift regimes $q$, and the $\Phi_e$ floor residual bound $2^{2(e_{\text{new}}-q)}|\delta| \le 2^{2 e_{\text{def}}}|\delta|$.*

### Theorem 1: Degree-2 gauge invariance and bit-exact shard reversibility

Adapting cross-layer weight equalization [8] to non-gated squared-ReLU [13], RFC 0018 (patch `0026`, `run/ultra_ingest.py`) applies paired power-of-two shifts $(2^{q_{i,j}}, 2^{-2 q_{i,j}})$ to outlier pairs only.

#### Theorem 1 (Squared-ReLU degree-2 real and BF16 gauge invariance, term preservation, and reversibility)

*Let $(U_{i,j}, D_{i,j}) \in \mathbb{B}_{16}^{2048} \times \mathbb{B}_{16}^{2048}$ and $q_{i,j} \in \mathbb{Z}$. Set $\widetilde{U}_{i,j}[k] = \operatorname{bf16}(2^{q_{i,j}} U_{i,j}[k])$ and $\widetilde{D}_{i,j}[k] = \operatorname{bf16}(2^{-2 q_{i,j}} D_{i,j}[k])$. Assume every nonzero element maps into exact BF16 without overflow or subnormal rounding (for $q_{i,j} \le 0$, $|U_{i,j}[k]| \in [2^{-126 - q_{i,j}}, 2^{127}]$ and $|D_{i,j}[k]| \in [2^{-126}, 2^{127 + 2 q_{i,j}})$ suffice). Then:*

1. *(Mantissa preservation and invertibility)* *$\widetilde{U}_{i,j}[k] = 2^{q_{i,j}} U_{i,j}[k]$ and $\widetilde{D}_{i,j}[k] = 2^{-2 q_{i,j}} D_{i,j}[k]$ hold identically in $\mathbb{R}$ with unchanged sign and 7-bit mantissa (including $\pm 0.0$); inverse shifts $(-q_{i,j}, +2 q_{i,j})$ recover every `int16` word bit-for-bit.*
2. *(Real and unclamped-BF16 functional invariance)* *For all $x \in \mathbb{R}^{2048}$,*
   $$\max\!\big(\widetilde{U}_{i,j} \cdot x,\; 0\big)^2 \, \widetilde{D}_{i,j} \;=\; \max\!\big(U_{i,j} \cdot x,\; 0\big)^2 \, D_{i,j}.$$
   *In unclamped BF16 or FP32-accumulated arithmetic within normal binary range, scaling by $(2^{q_{i,j}}, 2^{-2 q_{i,j}})$ shifts only intermediate exponents and causes zero rounding-bit discrepancy.*
3. *(Converter term and `usual` invariance)* *Under RFC 0018's schedule $q_{i,j} = 0$ if $s_{i,j} = 0$, else $\min\big(0,\, 4\lfloor (\text{target} - \operatorname{frexp}(s_{i,j}).\text{exponent})/4 \rfloor\big)$ (`ultra_ingest.py:70-74`), $\widetilde{s}_{i,j} = 2^{q_{i,j}} s_{i,j}$, $\widetilde{d}_{i,j} = 2^{-2 q_{i,j}} d_{i,j}$, and $\widetilde{T}_{i,j} = T_{i,j}$ for all $(i, j)$. Thus $\widetilde{\text{usual}} = \text{usual}$ is strictly invariant, every outlier obeys $\operatorname{frexp}(\widetilde{s}_{i,j}).\text{exponent} \le \text{target}$, and because $e_{\text{def}} - \text{target} \in \{16, 16, 8\} \subset 4\mathbb{Z}$, $\operatorname{frexp}(\max_{i,j} \widetilde{s}_{i,j}).\text{exponent} = \text{target}$, causing untouched `experts_frame.py` to select $e_{\text{new}} = \text{target}$.*

*Proof.* (1) Multiplying normal $v = (-1)^s (1 + m \cdot 2^{-7}) 2^E$ by $2^k$ yields $(-1)^s (1 + m \cdot 2^{-7}) 2^{E+k}$, which is exact in $\mathbb{B}_{16}$ whenever biased exponent $(E + 127) + k$ stays in the normal range $1$ through $254$, so $\operatorname{bf16}(2^{-k}\operatorname{bf16}(2^k v)) = v$ bitwise (`ldexp(±0.0, k) = ±0.0`). `ultra_ingest.py:77-86` asserts exact FP64 and `int16` inverse equality on every word.
(2) For $c = 2^{q_{i,j}} > 0$, $\max((c U_{i,j})\cdot x, 0)^2 (c^{-2} D_{i,j}) = c^2 c^{-2} \max(U_{i,j}\cdot x, 0)^2 D_{i,j}$. In base-2 floating point within normal range, $\operatorname{fl}(2^k a \circ 2^k b) = 2^k \operatorname{fl}(a \circ b)$ ($\circ \in \{+, -\}$) and $\operatorname{fl}((2^k a)\cdot b) = 2^k \operatorname{fl}(a \cdot b)$ because significand alignment and tie-breaking depend only on exponent differences and significands; induction across dot product, squaring, and output product cancels all exponent shifts identically.
(3) By (1) and 1-homogeneity of $\|\cdot\|_2$, $\widetilde{T}_{i,j} = 2^{2 q_{i,j}} 2^{-2 q_{i,j}} s_{i,j}^2 d_{i,j} = T_{i,j}$, preserving sorted terms and $\text{usual}$. Writing $\Delta = \operatorname{frexp}(s_{i,j}).\text{exponent} - \text{target} = 4m + r$ ($r \in \{1, 2, 3, 4\}$) when $\Delta > 0$ gives $q_{i,j} = -4(m+1)$ and $\operatorname{frexp}(\widetilde{s}_{i,j}).\text{exponent} = \text{target} - (4 - r) \le \text{target}$, with equality when $4 \mid \Delta$. Since $e_{\text{def}} - \text{target} \in \{16, 16, 8\}$ is divisible by 4 and `(gain / 2^target) * 2^target == gain` (`ultra_ingest.py:107`), `experts_frame.py` picks $e_{\text{new}} = \text{target}$. $\square$

### Proposition 1: Asymmetric threshold shift and floor-residual bound under $\Phi_e$

Because FlashProve's $\Phi_e$ (Definition 2) applies fixed clamps and floor steps, unconditional bit-exactness inside the proved circuit does not follow from Theorem 1.

#### Proposition 1 (Asymmetric threshold shift and floor-residual bound under non-homogeneous $\Phi_e$)

*For a rescaled MoE layer moving from raw $e_{\text{def}}$ to $e_{\text{new}} = \text{target} < e_{\text{def}}$ with shifts $q_{i,j} \in [e_{\text{new}} - e_{\text{def}}, 0]$ and exact pre-activation $z = U_{i,j}\cdot x > 0$:*

1. *(Effective exponent)* $\Phi_{e_{\text{new}}}(\widetilde{U}_{i,j}, \widetilde{D}_{i,j}; x) = \Phi_{e_{\text{eff}}(q_{i,j})}(U_{i,j}, D_{i,j}; x)$ *where $e_{\text{eff}}(q_{i,j}) \triangleq e_{\text{new}} - q_{i,j} \in [e_{\text{new}}, e_{\text{def}}]$.*
2. *(Asymmetric window shift)* *Unshifted neurons ($q_{i,j} = 0$, 99.73% of all routed neurons and 90.22% to 99.71% inside blocks 1, 3, and 5) evaluate at $e_{\text{eff}}(0) = e_{\text{new}}$, shifting both clamp ceiling ($2^{e_{\text{new}} + 15}$) and floor threshold ($2^{e_{\text{new}} - 13}$) downward by $e_{\text{def}} - e_{\text{new}}$ octaves (16 octaves in blocks 1 and 3; 8 in block 5). Shifted neurons ($q_{i,j} < 0$) move inward less, with maximally shifted neurons ($q_{i,j} = e_{\text{new}} - e_{\text{def}}$) remaining at their original window $e_{\text{def}}$.*
3. *(Floor quantization residual bound)* *Whenever $0 < 2^{-e_{\text{eff}}} z < 2^{15}$ with floor residual $|\delta| = |\psi(2^{-e_{\text{eff}}} z) - (2^{-e_{\text{eff}}} z)^2| \le 2^{-20}$,*
   $$\Big\|\Phi_{e_{\text{new}}}(\widetilde{U}_{i,j}, \widetilde{D}_{i,j}; x) - z^2 D_{i,j}\Big\|_2 \;=\; 2^{2(e_{\text{new}} - q_{i,j})}|\delta|\|D_{i,j}\|_2 \;\le\; 2^{2 e_{\text{def}} - 20}\|D_{i,j}\|_2.$$
   *The layer output factor $2^{2 e_{\text{new}}}$ offsets the up to $2^{32}$ amplification from $\widetilde{D}_{i,j} = 2^{-2 q_{i,j}} D_{i,j}$, so worst-case floor error never exceeds that of the refused exponent $e_{\text{def}}$.*

*Proof.* (1) Substituting $\widetilde{U}_{i,j} = 2^{q_{i,j}} U_{i,j}$ and $\widetilde{D}_{i,j} = 2^{-2 q_{i,j}} D_{i,j}$ into Definition 2(1) gives $2^{2 e_{\text{new}}}\psi(2^{-e_{\text{new}} + q_{i,j}} z)(2^{-2 q_{i,j}} D_{i,j}) = 2^{2(e_{\text{new}}-q_{i,j})}\psi(2^{-(e_{\text{new}}-q_{i,j})} z) D_{i,j} = \Phi_{e_{\text{eff}}(q_{i,j})}(U_{i,j}, D_{i,j}; x)$. (2) Follows from $e_{\text{new}} - e_{\text{def}} \le q_{i,j} \le 0$ (`ultra_ingest.py:118`). (3) Expanding $\psi(2^{-e_{\text{eff}}} z) = 2^{-2 e_{\text{eff}}} z^2 + \delta$ yields residual $2^{2(e_{\text{new}} - q_{i,j})}\delta D_{i,j}$; taking norms and using $e_{\text{new}} - q_{i,j} \le e_{\text{def}}$ and $|\delta| \le 2^{-20}$ proves the bound. $\square$

### Empirical checks, coverage gaps, and attribution TCB

Across NVIDIA's 232-shard checkpoint (`natconvert-14102`, derived manifest `d3fd8314...`), `ultra_ingest.py` modified 336,168 pairs (`1,376,944,128` BF16 words across 15 shards, `74.79 GB`; 217 shards linked untouched) with zero exact-zero weights among shifted words (`ultra_ingest.py:157-158`), recovering NVIDIA's published SHA-256 on 15/15 shards including safetensors headers and passing all 96 gain checks (job `12344`). Unclamped PyTorch BF16 evaluation across 4,097 prompts $\times$ 131,072 vocab ($537,001,984$ logits, job `17935`) showed 0 bit differences; however, 4,096 prompts came from 12 synthetic templates spanning 20 distinct argmax tokens, and shifted-neuron activation frequency on those prompts is unrecorded. In FlashProve's `reference/bf16_mixed.py` (1 prompt, job `12344`), all 131,072 final logits matched (0 diffs), while 1,385,209 of 3,379,200 pre-rounding squared values in block 1 (40.99%) differed below the floor (0 post-rounding diffs). Blocks 3 and 5 pre-rounding diffs, extremal post-rescaling weight exponents, and any analytical objective for stride-4 / `(-23, -20, -11)` are unrecorded, leaving full RFC 0008 corpus calibration open. Because 15 shards change before commitment, `run/ultra_ingest.py` enters the `--published` attribution TCB (Figure 1).


---

## 6. Single-node 8x H200 systems engineering and experimental evaluation

Executing proofs on a single 8x NVIDIA H200 server (Machine-A: 192 physical CPU cores, `2,011.09 GiB` / `2,159.39 GB` physical RAM, `1,984.00 GiB` Slurm cgroup limit) exposed a host page-cache failure and required reconciling HBM3e, host RAM, setup time, cross-host verification, and steady-state overhead to exact bytes and batches.

### 6.1 The 1.061 TB host page-cache trap and `--ultra-files`

FlashProve's default setup writes 714 transposed expert binaries (`1,040,442,245,072 B`) and symlinks the 232-shard source checkpoint (`1,121,078,233,729 B`) to expose 949 direct BF16 views (`60,309,569,536 B` across 58 shards). Before launch, `run/cache.py:41,68` walks `weights/` with `followlinks=True` and sums `st_blocks * 512`, totaling `2,161,749,893,120 B` (`2,013.29 GiB` / `2.162 TB`) and overflowing Machine-A's `1,984.00 GiB` cgroup limit.

Patch `0027` (RFC 0019 [34], `--ultra-files`) materializes those 949 direct BF16 views beside the 714 transposed binaries and removes the source symlink. Measured in CPU job `17438` (128-CPU tmpfs), the cache walk covers exactly `1,670` files totaling `1,100,981,129,216 B` (`1,025.37 GiB` / `1.101 TB`) allocated, saving `1,060,768,763,904 B` (`987.92 GiB` / `1.061 TB`): 714 transposed binaries (`1,040,442,245,072 B`), 949 direct BF16 views (`60,309,569,536 B`), `weights/private.json` (`525,883 B`, summing `1,100,754,100,224 B` 4 KiB-rounded across 1,664 regular files), plus 6 verifier circuit tape files reached through `weights/tape` and `weights/tapes` symlinks (`227,028,992 B` allocated; individual tape filenames are unrecorded outside the private archive). On tmpfs (job `17438`), `--ahead --ultra-files` ran in 36 min 41.91 s fresh (3 min 6.06 s resume), with independent SHA-256 payload audits against raw shards taking 5 min 59.25 s and 5 min 58.49 s; on Machine-A NVMe during Proof 1 setup, full `== weights` conversion and auditing took `9,626 s`. Direct commitment-hash equivalence against the stock symlinked layout could not run on Machine-A because the 2.162 TB linked tree exceeds host RAM.

### 6.2 Byte-exact H200 HBM, host RAM, and setup timing reconciliations

Table 6 reconciles every H200 HBM3e and 112-slot host RAM figure on Machine-A to the exact byte.

**Table 6. Byte-exact H200 HBM3e and 112-slot host RAM budget reconciliation on Machine-A (8x H200).**

| Resource and quantity | Exact bytes | Decimal SI (GB) | Binary IEC (GiB) | Source and measurement tool |
| --- | ---: | ---: | ---: | --- |
| H200 SXM physical `memory.total` (ECC on) | `150,754,820,096` | `150.755` | `140.401` | `nvidia-smi memory.total` (marketing label: 141 GB) |
| Driver and ECC reserved (`memory.reserved`) | `645,922,816` | `0.646` | `0.602` | `memory.total - NEMOFLASH_CARD_BYTES` (`616 MiB`) |
| Usable card budget (`NEMOFLASH_CARD_BYTES`) | `150,108,897,280` | `150.109` | `139.800` | `fit.py` `(total - reserved) << 20` (`143,155 MiB`) |
| Proof 1 (8-slot) unfitted setup peak HBM/card | `149,643,329,536` to `149,710,438,400` | `149.643` to `149.710` | `139.366` to `139.429` | `records/one-reply/setup.json` (`nvidia-smi memory.used`) |
| Proof 1 (8-slot) unfitted prove peak HBM/card | `149,975,728,128` | `149.976` | `139.676` | `records/one-reply/prove.json` (`99.91%` usable; `--room 143.4` GB) |
| 112-slot `fit-112.json` pre-launch HBM floor* | `143,745,310,703` | `143.745` | `133.873` | `cudaMemGetInfo` pre-launch check (incl. `2.000 GB` spare) |
| 112-slot host RAM: pinned weights (`weights`) | `1,098,989,389,776` | `1,098.989` | `1,023.514` | `overhead/fit-112.json` (`--pin` weights) |
| 112-slot host RAM: working buffers (`pinned`) | `64,940,000,000` | `64.940` | `60.480` | `overhead/fit-112.json` (prover working buffers) |
| 112-slot host RAM: unpinned RSS (`own`) | `24,919,867,392` | `24.920` | `23.208` | `fit.py` dry-load `ru_maxrss << 10` |
| 112-slot host RAM: pinner safety reserve (`150 GiB`) | `161,061,273,600` | `161.061` | `150.000` | `prover/long/needs.cpp:17,75` (`150l << 30`, kept free by `park.cu`) |
| **112-slot host RAM total requirement** | **`1,349,910,530,768`** | **`1,349.911`** | **`1,257.202`** | Exact byte sum (prints `1350 GB` in `prove-112.log`) |

*Table 6 footnote: (*) `fit-112.json`'s `card` (`143,745,310,703 B`) is a pre-launch free-HBM floor (`arena 135,538,855,168 + outside 4,770,258,160 + pinners 736,197,375 + unseen/limbs 700,000,000 + spare 2,000,000,000 B`), checked via `cudaMemGetInfo` against `card - spare/2 = 142.745 GB` after `550,000,000 B` CUDA context setup.*

Setup wall time reconciles across both proofs. Proof 1's fresh setup (`13,820.782 s` = 3 h 50 m 21 s, peak RSS `1,640.09 GB` / `1,527.45 GiB`) comprised ~`144 s` pre-step `--pinned` 232-shard SHA-256 and `ultra_files.admit()` checks, `8 s` (`text`), `9,626 s` (`weights`, overlapping a `327 s` background `served` thread), `3 s` (`programs`), `1,468 s` (`keep`), `8 s` (`index`), `282 s` (`unchecked`), `20 s` (`kit` tail), `91 s` (`first` trial proof), `2,169 s` (`walked`, 10 trial proofs), and `2 s` (`checked`). Proof 2 reused converted weights and completed `--published` setup in `3,726 s` (1 h 02 m): `320 s` pre-step resume checks, `1,103 s` (`keep`), `8 s` (`index`), `244 s` (`unchecked`), `20 s` (`kit`), `123 s` (`first`), `1,908 s` (`walked`), and `1 s` (`checked`, stage sum `3,727 s` due to 1 s integer rounding).

### 6.3 Verified end-to-end 8-slot proofs and internal cross-host replay

Using the shared 8-slot verifier key (`vk = fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409`, `spec` `2d20c031...`, `text` `24315125...`), we generated and verified two 8-slot proofs on Machine-A (Table 7): `one-reply` (24 December, 27 patches `2353306`, secret-PRF ZK, 1 real prompt `"What is 2 + 2? Reply with just the digit."` yielding `"4"` plus 7 filler slots) and `eight-replies` (27 December, adding one-word `verify/published.patch` for `--published`, 8 real EN/JA/PL cut-off prompts of 989 to 991 tokens yielding `"omp"`, `"no"`, `" a"`, `"ork"`, `" explain"`, `" the"`, `" "`, and `"ください"`).

**Table 7. Verified 8-slot published proofs (`one-reply` and `eight-replies`) and cross-host replay metrics.**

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
| Setup wall time (8x H200) | `13,820.8 s` (fresh; `1,527.45 GiB` RSS) | `3,726 s` (reused converted weights) |
| Prove wall time (whole cmd) | `200.67 s` (`1,112.25 GiB` RSS; `139.68 GiB` HBM) | `192 s` (peak RSS and HBM: **UNRECORDED**) |
| CPU verify (`klv` + plain `fv`) | `25.65 s` (Machine-B, 64 CPUs, `2.07 GiB` RSS) | `25 s` (Machine-A; RSS and threads: **UNRECORDED**) |
| Machine-C replay (`klv` + `fv` `with fast/`) | Passed on from-scratch `vk`; 2 negative controls exit 1 | Passed + 2 negative controls exit 1 (**23 s combined** all 6 runs; per-proof time and RSS: **UNRECORDED**) |
| `--quick` (`c0b9013`, arm64 Mac) | Passed + 2 negative controls exit 1 (trusts `vk`) | Passed + 2 negative controls exit 1 (trusts `vk`) |

*Table 7 footnote: (*) Each `given/` total includes `2,376 B` across seven `keep/*.{seal,id,names}` metadata files in addition to the four listed files. Machine-A's 24 December Slurm wrapper exited 1 during shutdown after `prove.json` exited 0 and emitted the proof; the deferred card test cleared `148.2 GB`/card (`card-test-after.log`). All four replay hosts belonged to Lucid Computing; no external third-party audit has occurred.*

Machine-B (`one-reply`) and Machine-A (`eight-replies`) built `fv` with `sh proved/build.sh plain` (`fv 48b5b6c94f97508a`, `without fast/`, pure Aeneas-translated [14] `src/*.rs` with `-F unsafe-code`) alongside compiled Lean `klv`, returning exit 0 verbatim:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)
```

On a third Lucid server (Machine-C, x86-64 Linux, 96 threads), deriving the 8-slot verifier key from scratch from source texts and index seals (`records/key-machine-C.log`, 23 December) took `1:57:14` (`7,034 s` wall, `32,757.96 s` user, `5,373.35 s` sys, 542% CPU, peak RSS `48,213,616 KiB` = `49,370,742,784 B` = `45.98 GiB` / `49.37 GB`, 13 GB key workspace, 13 MB verifier key), reproducing `vk = fbb40e66...` byte-for-byte. On 27 December (`recheck-both-machine-C.log`), Machine-C verified both proofs and four negative controls in `23 s` combined (per-proof time and verify RSS unrecorded), returning verbatim on each:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, its fast build in part unproved, tokens, seed and limit as given, one by one)
```

Machine-C added `its fast build in part unproved` because it built `fv` via `proved/build.sh native` on AVX-512 (`fv fd3b8dd731156c43`, `with fast/`), substituting three unproved SIMD/threading files (`fast/simd.rs`, `fast/simd_clmul.rs`, `fast/par.rs`) into `src/` (`client/src/road/proved.rs:67`). Because `road` executes both `fv` and compiled Lean `klv` (`klv pair`) and enforces agreement (`spec/ENDS.md:73`), `klv` cross-checks every proof even on Machine-C. `tokens, seed and limit as given` appears whenever `recheck.py` reads externally supplied archive requests.

Negative controls failed with exit code 1 across all runs: on Machine-C, mutating a reply token failed with `NO: of the batch the verifier says NO: a path does not lead to its root (src/tree_paths.rs:80:9)`, and flipping a proof byte failed with `NO: of the batch the verifier says NO: a proof of work fails (src/steps.rs:60:5)`. Deeper fault-injection controls targeting `vk` mismatch, commitment mismatch, and tampered witnesses inside widened B2 to B5 layers remain unrun.

### 6.4 Cold-load illusion versus steady-state overhead

On 24 December, single-shot commands on Machine-A took `120.632 s` (`control`), `118.569 s` (`run`), and `200.673 s` (`prove`), producing a `2.65x` wall ratio (`319.242 / 120.632`). Inside `control` and `run`, generation ran for `5.3` and `5.4 s`, while ~114 s went to cold-loading 1.1 TB of weights from NVMe, hiding a 30x to 50x compute gap (Figure 3b).

On 27 December, we measured steady-state throughput on Machine-A via `overhead/code/report.py` (recomputable from archived logs). For the unproved baseline, we swept 11 vLLM 0.35.0 [17] BF16 prefill runs (TP=8, EP on, `enforce_eager=True`, `disable_custom_all_reduce=True`, `NCCL_NVLS_ENABLE=0` after all 5 initial NVLS runs failed). Three runs ran out of memory (`steps = 12288, 16384`); across the 8 valid runs (1 warmup + 3 timed rounds of `128 prompts x 1,024 tokens = 131,072 tokens`), median rates ranged from `10,371.05 tok/s` (`steps = 10240`) to `17,724.73 tok/s` (Run 6: `steps = 8192`, plain communication, timed rounds `7.3812, 7.3949, 7.4131 s`; median `17,724.73`, IQR `38.23`, mean `17,721.09`, SD `38.36`).

For proving, we ran 15 consecutive full batches (`0..14`) plus closing drain batch 15 (excluded: `28.6945 s` at 8 slots, `213.8357 s` at 112 slots) at 8 slots (`8,008` req tokens/batch) and 112 slots (`112,112` req tokens/batch), using `1,001` synthetic request tokens per slot (`501` prompt + `500` given reply; `23` safeguard tokens excluded). Weight pinning completed before batch 1 (`93.9 s` at 8 slots; `292.7 s` at 112 slots). Table 8 and Figure 3a show matched statistics across windows `1..9` (FlashProve protocol), `1..13`, and `0..14`: batch variance stays below 0.7%, so `mean/mean` (`32.75x`, `48.87x`), `median/median` (`32.73x`, `48.86x`), and `report.py`'s mixed `median(vLLM) / mean(prover 1..9)` (`32.8x`, `48.9x`) agree within `0.06x`. Batching 112 slots amortizes 1.1 TB weight streaming, lifting throughput 1.49x (`362.6` to `541.2 tok/s`) while growing proof size from `18.43 MB` to `28.70 MB`.

To approximate Machine-A's disabled-NVLS penalty, `overhead/code/traffic.py` counted every `(kind, byte_size)` NCCL collective across `393,216` tokens on Run 6 (dominated by 4,905 `AllReduce` calls of `134.2 MB` at `709.64 us` idle median, plus 763 smaller `AllReduce` and 52 `AllGather` calls), summed `3.7359 s` (`9.5009 us/tok`), and subtracted 100% of collective latency: $R_{\text{traffic-free}} = (1/17724.73 - 9.5009 \times 10^{-6})^{-1} = 21,314.01\text{ tok/s}$ ($1.2025\times$), yielding traffic-free slowdown estimates of `39.38x` (~`39x`) at 112 slots and `58.78x` (~`59x`) at 8 slots `[est]`.

**Table 8. Matched steady-state throughput and slowdown statistics on Machine-A (8x H200, 27 December 2026).**

| Workload and batch window | $n$ | Mean +/- SD (s) | Median `[IQR]` (s) | Mean rate (tok/s; /GPU) | Proof size min / max (B) | Slowdown (`mean/mean` ; `med/med`) | Traffic-free `[est]` |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| vLLM 0.35.0 BF16 prefill (Run 6, eager, NVLS off)* | 3 | `7.3964 +/- 0.0160` | `7.3949 [0.0160]` | `17,721.1` (`2,215.1`) | n/a | `1.0x` | `1.0x` (`21,314 tok/s`) |
| Prover 112-slot, batches `1..9` (`report.py`)** | 9 | `207.16 +/- 0.43` | `207.02 [0.69]` | `541.17` (`67.65`) | `28,688,690` / `28,706,866` | `32.75x` ; `32.73x` (`32.8x`) | ~`39x` |
| Prover 112-slot, batches `1..13`** | 13 | `207.14 +/- 0.40` | `207.02 [0.68]` | `541.23` (`67.65`) | `28,688,690` / `28,706,866` | `32.74x` ; `32.73x` | ~`39x` |
| Prover 112-slot, all batches `0..14`** | 15 | `207.15 +/- 0.37` | `207.16 [0.60]` | `541.22` (`67.65`) | `28,688,690` / `28,706,866` | `32.74x` ; `32.75x` | ~`39x` |
| Prover 8-slot, batches `1..9` (`report.py`)** | 9 | `22.08 +/- 0.16` | `22.08 [0.24]` | `362.60` (`45.32`) | `18,425,554` / `18,436,226` | `48.87x` ; `48.86x` (`48.9x`) | ~`59x` |
| Prover 8-slot, batches `1..13`** | 13 | `22.09 +/- 0.15` | `22.08 [0.23]` | `362.58` (`45.32`) | `18,422,034` / `18,436,850` | `48.87x` ; `48.86x` | ~`59x` |
| Prover 8-slot, all batches `0..14`** | 15 | `22.07 +/- 0.15` | `22.05 [0.25]` | `362.91` (`45.36`) | `18,422,034` / `18,438,354` | `48.83x` ; `48.80x` | ~`59x` |

*Table 8 footnote: (*) vLLM ran `enforce_eager=True`, `NCCL_NVLS_ENABLE=0`, `disable_custom_all_reduce=True` (no healthy-NVLS or CUDA-graph ablation ran), biasing slowdowns downward relative to healthy BF16 or FP8/NVFP4 serving with FlashAttention [15] and PagedAttention [17]. (**) Prover used synthetic `501 + 500` tokens/slot (counting all 1,024 incl. 23 safeguard tokens trims ratios by 2.2%). All 30 proof binaries passed only the prover's unproved self-check, are excluded from the archive, and were never client-verified.*

![Figure 3: Steady-State Batch Stability, Cold-Load vs Steady-State Overhead, and Memory Budgets](figures/fig3_overhead_and_memory.pdf)

**Figure 3.** *Steady-state performance and 8x H200 memory budgets. (a) Consecutive batch wall times (`0..14`) for 112-slot and 8-slot proving (`1..9` window shaded). (b) Cold-load single-shot wall ratio (`2.65x`) vs. steady-state slowdowns (`32.8x` / `48.9x` measured; `~39x` / `~59x` `[est]`, prover self-check only). (c) Top: OS page-cache walk pre-RFC 0019 (`2,162 GB` OOM past Machine-A's `1,984 GiB` / `2,130 GB` cgroup cap; reduced to `1,101 GB` post-0019) compared with the post-0019 112-slot runtime host RAM requirement (`1,350 GB` itemized). Bottom: per-card H200 HBM comparing Proof 1 unfitted peak (`149.98 GB`, `99.9%` of `150.11 GB` usable / `99.5%` of `150.75 GB` ECC total) against the 112-slot pre-launch requirement (`141.7 GB` active floor + `2.0 GB` spare = `143.7 GB`).*

Four limits constrain these ratios: (1) no 112-slot `28.70 MB` proof has ever been checked by the client verifier; (2) eager, NVLS-disabled vLLM understates multipliers relative to healthy CUDA-graph BF16 or FP8/NVFP4 serving; (3) `32.8x` is not comparable to Anthropic's 12 to 22x BF16 ratio [33] (Maverick 400B/17B on H100 vs. FP8-expert vLLM); and (4) setup, loading, decoding, client verification, and natural Ultra MoE routing skew sit outside steady-state timing.

---

## 7. Per-mode TCB analysis, stakeholder economics, and verification workflow

Tables 9 and 10 specify the exact TCB across all four verification configurations and quantify the hardware cliff separating end users, formal auditors, and open-weight commitment vouchers.

**Table 9. Per-mode verification TCB matrix across four verification modes.**

| Verification mode | Binaries executed | Key provenance | Cryptographically verified | Residual TCB beyond Lean 4 kernel and BLAKE2b ROM |
| --- | --- | --- | --- | --- |
| Mode A: `--quick` (unmodified `c0b9013`, arm64 Mac) | `road` + unproved `verifier/` (`thin`) only (skips `klv`, `fv`) | Trusted from bundle | Generic IOP consistency under untrusted `vk` only | Prover-supplied `vk`, Ultra correspondence, B1 to B5 Lean invariants, `verifier/`, `road`, voucher |
| Mode B: Machine-B `plain` (`one-reply`, `without fast/`) | `check.py` + `road` + pure Aeneas `fv` (`src/*.rs`) + Lean `klv` | Kept fork key (`klv keep`) | Batch and commit proofs checked by `fv` and `klv` against kept schedule | 6 fork Lean patches (unaudited outside Lucid), `check.py`/`road`, unlisted key, voucher |
| Mode C: Machine-C `native` (both proofs, `with fast/`) | `check.py` + `road` + `fv` (`fast/{simd,simd_clmul,par}.rs`) + Lean `klv` | Derived from scratch (`1 h 57 m`, `45.98 GiB`) | Same as Mode B + from-scratch `vk` from source texts and index seals | 6 fork Lean patches, `fast/` in `fv` (cross-checked by `klv`), `check.py`/`road`, voucher |
| Mode D: Hardened Tier-2 + Tier-3 (Appendix C) | `lean/tools/check.sh` + `check.py` + `road` + `fv` (`plain`) + `klv` + `--published` `setup.py` | Derived from scratch after 3,428-file Lean replay | Full Lean replay + from-scratch `vk` + `klv` + `fv` + `--published` commitment | Auditor review of `git diff c0b9013 -- lean/ proved/FV/ examples/`, `run/ultra_ingest.py`, `check.py`/`road` |

**Table 10. Three-tier stakeholder cost-trust cliff for verifying NemoFlash proofs.**

| Tier and stakeholder | One-time hardware and compute | Amortized per-proof check | Eliminated from TCB | Residual trust assumptions |
| --- | --- | --- | --- | --- |
| Tier 1: Lightweight end user (`--quick`) | Laptop, 8 GB RAM, ~3 min Docker build | Seconds on CPU | Malformed IOP under given `vk` | Publisher/prover for `vk`, Lean soundness, Ultra circuit, weight voucher |
| Tier 2: Formal-methods and key auditor | x86-64 Linux, 46 to 96 threads, `45.98 GiB` (`49.37 GB`) RAM, ~70 GB disk; ~64 min `check.sh` + ~3 h Lean programs + `1 h 57 m` `vk` | ~25 s CPU (`2.07 GiB` RSS, `klv` + `fv`) | GPU prover, planner, bundle `vk`, `fast/` SIMD (under `plain`) | Own review of 6 Lean patches + trusted weight voucher |
| Tier 3: `--published` attribution auditor / voucher | Tier 2 + `1.121 TB` HF download + 8x H200, 2+ TiB RAM, 3.3+ TiB NVMe, 1.0 to 3.8 h setup | Reuses Tier 2 (~25 s) | Trusted voucher for open-weight identity (`49179085...`) | Own review of `run/ultra_ingest.py` (0.27% shift) + 6 Lean patches |

*Table 10 footnote: End users without 96-core servers or 8x H200 nodes rely on institutional Tier-2 and Tier-3 vouchers (such as a committee-verified commitment registry or TEE-attested commitment log) for `vk` and `model` digests while keeping ongoing inference verification software-only.*

In multi-tenant 112-slot batches, FlashProve's Merkle receipts let each user check their own prompt-reply pair without observing co-tenant prompts. Asynchronous proving buffers transcripts until a batch closes (~207 s at 112 slots), conflicting with strict zero-data-retention, HIPAA, or GDPR retention constraints, and detects cheating post-hoc rather than preventing bad replies inline. Complete archive digests and copy-pasteable Tier 1, Tier 2, Tier 3, and overhead-recomputation commands appear in Appendices B and C.

---

## 8. Limitations, open gates, and systems outlook

Four immediate Phase 1 gates remain before Ultra proofs reach production auditing readiness [34]:

1. Client-verified 112-slot multi-token proof (SPEC S1): Generate, archive, and verify with Lean (`klv`) and pure-Rust `fv` a real 112-slot batch covering at least 30 Ultra-generated multi-token replies.
2. Formal closure, GPU kernel tests, and external audit: Adapt `readable/Mixed/{ScanShape,FormatWords}.lean` to 256 heads, align `proved/check.sh` sums, run `python3 start.py test`, execute standalone GPU `tests/scan_calls.py` and `compute-sanitizer` on two-pass `addStates`, test deeper negative controls (`vk`/commitment mismatch and B2 to B5 witness tampering), and obtain an external third-party audit.
3. Full-corpus numerical calibration (RFC 0008): Run the 2,000-text multilingual corpus measuring `reference/bf16_mixed.py` divergence across blocks 1, 3, and 5, shifted-neuron activation coverage, and extremal post-rescaling exponents to test whether Proposition 1(2)'s 8- to 16-octave unshifted clamp drop saturates real inputs.
4. Adversarial score calibration, real safeguard, and 8K keys (RFC 0013 and RFC 0010): Calibrate honest pass rates versus adversarial detection AUC (NVFP4, FP8, Super-as-Ultra, fine-tuned servers) on multi-token non-greedy replies, replace the stand-in safeguard (only `2.0 GB` spare HBM/card remains at 112 slots, likely dropping capacity below 112), and validate 8K keys.

Beyond Phase 1 (RFC 0017 [34]), four systems walls constrain scaling. First, architecture portability is limited: DeepSeek-V3/V4, GLM-5, Qwen3.5/3.8, and Kimi K3 use MLA, Gated DeltaNet, KDA, sparse indexers, or native MXFP4, requiring new arithmetic specs, CUDA kernels, and Lean theorems; Theorem 1's squared-ReLU rescaling does not transfer to gated-MLP (`SwiGLU`/`GeGLU`) models. Second, porting Ultra to FlashProve's 12-bit integer `int_hybrid` route requires parameterizing `NemF`/`NemBase` in Lean and faces a host-to-GPU PCIe streaming roofline: shrinking 16-bit BF16 (~1.10 TB) to 12-bit integer (~0.825 TB) cuts PCIe bytes by only ~1.33x, capping whether Super's 3.6x compute speedup `[est]` realizes end-to-end; meanwhile, scaling past ~1.33T parameters or 8 GPUs hits FlashProve's $2^{31}$ hiding cap (`spec/SECURITY.md:199`) and intra-node CUDA peer-access transport.

Third, FlashProve targets Hopper `sm_90a` exclusively: upstream notes over 100 of ~1,450 kernels compile to traps on Blackwell (`sm_100`), and long BF16 proofs rely on undocumented H100 BF16 MMA rounding (`spec/LIMITS.md:125,132`), risking hardware-specific verifier-key fragmentation unless fleets standardize on `int_hybrid` or software rounding. Even with a Blackwell port, `tools/hbm_estimate.py` (`[est]`, fitted on smaller classes) extrapolates `15 / 7 / 3 / 1` slots/card at `1K / 2K / 4K / 8K` on 141 GB H200 proportionally (`14 / 7 / 3 / 1` under RFC 0009's additive rule) and `21 / 10 / 4 / 1` on 192 GB B200 proportionally: at 8K context, capacity collapses to 1 slot/card (8 requests/batch, `65,536` positions vs. `114,688` at 112x 1K), raising weight-streaming bytes per token ~1.75x, while 16K+ contexts do not fit BF16 hybrid proving.

Fourth, disaggregating latency-critical serving from asynchronous proving pools (analogous to prefill/decode separation in DistServe [21]) is necessary because vLLM and a 1,350 GB prover cannot coexist on a 2 TiB host without 1.1 TB reloads. Pairing FP8/NVFP4 Blackwell serving with exact-BF16 proving remains an uncalibrated hypothesis contingent on RFC 0013 (exact BF16 may reject honest FP8/NVFP4 serving as quantization cheating, requiring BF16 serving or shared `int_hybrid` specs). Using sampling rates to cut proving cost requires a commit-before-sample protocol in which the serving tier signs and commits every transcript before an unbiasable public randomness source (VRF or drand) selects batches for proving.

---

## 9. Conclusion

NemoFlash scales Anthropic's Lean 4 verified FlashProve v0.20.0 prover to NVIDIA Nemotron 3 Ultra 550B-A55B (549.3B committed / 55.0B active) in native BF16 on one 8x H200 node without modifying the core dual-field IOP or any top-level Lean soundness theorem statement. Reaching 550B required lifting five bounds across six `.lean`-touching patches (3,428 files, 121,409 theorems, zero `sorry`), proving two-pass modular `addStates` exact at 44.0 KiB static smem, materializing 949 direct BF16 views to cut host page-cache usage by 1.061 TB, and applying shard-reversible degree-2 squared-ReLU gauge rescaling across 0.27% of routed expert neurons with formally bounded non-homogeneous $\Phi_e$ behavior. Both 18.4 MB exact-score 8-slot proofs (`one-reply` ZK and `eight-replies` `--published`), negative controls, and recomputable steady-state logs (`541 tok/s` / `32.8x` at 112 slots self-check only; `363 tok/s` / `48.9x` at 8 slots) are publicly archived. Completing production readiness rests on four open gates: client-verifying a 112-slot multi-token proof, closing `readable/`, `proved/check.sh`, and GPU `addStates` tests, running RFC 0008 and RFC 0013 calibration with a real safeguard, and securing an external third-party audit.

---

## Mandatory academic disclosures

**Data and artifact availability.** Source patches (`fork/patches/0001..0027`), specs, Python tools, and RFCs are released under Apache-2.0 at https://github.com/Lucid-Computing/NemoFlash [34]. Both 8-slot proofs, commitment proofs, receipts, verification scripts (`verify/`), anonymized run records, and overhead logs (`overhead/`) are archived in Discussion #71 (`nemoflash-ultra-proofs.tar.gz`, `71,854,631 B`, 130 checksums). NVIDIA Nemotron 3 Ultra weights and tokenizer live on Hugging Face under `OpenMDW-1.1` at pinned revision `77df655d5e9f8362164ed14dd8b48f8bce657498` [27]. Private cluster logs for early CPU/Lean/conversion jobs and the 30 unverified overhead proof binaries are excluded (Table B.1).

**Author contributions, ethics, funding, and AI-tool disclosure.** This paper formalizes and extends Lucid Computing's companion NemoFlash engineering report (`docs/blog/proving-nemotron-3-ultra.md` in the repository), sharing structured measurement tables, digests, and verbatim verifier outputs. This research was led and executed by NemoFlash maintainers at Lucid Computing with internal Lucid Computing funding and no external sponsor influence. Experiments used public open-weight checkpoints and synthetic/public multilingual prompts with zero human-subjects data; multi-tenant retention friction (Section 7) and stand-in safeguard limits are disclosed explicitly. AI coding and writing assistants aided repository engineering, log parsing, and editing; Lucid Computing maintainers verified all theorems, proofs, numbers, Lean replays, and verifier outputs directly against primary sources and tool outputs.

---

## References

[1] (`lund1992algebraic`) C. Lund, L. Fortnow, H. Karloff, and N. Nisan, "Algebraic Methods for Interactive Proof Systems," *Journal of the ACM*, vol. 39, no. 4, pp. 859-868, 1992. https://doi.org/10.1145/146585.146605

[2] (`fiat1986prove`) A. Fiat and A. Shamir, "How To Prove Yourself: Practical Solutions to Identification and Signature Problems," in *CRYPTO '86*, LNCS vol. 263, Springer, pp. 186-194, 1987. https://doi.org/10.1007/3-540-47721-7_12

[3] (`aumasson2013blake2`) J.-P. Aumasson, S. Neves, Z. Wilcox-O'Hearn, and C. Winnerlein, "BLAKE2: Simpler, Smaller, Fast as MD5," in *ACNS 2013*, LNCS vol. 7954, Springer, pp. 119-135, 2013. https://doi.org/10.1007/978-3-642-38980-1_8

[4] (`goldwasser2015delegating`) S. Goldwasser, Y. T. Kalai, and G. N. Rothblum, "Delegating Computation: Interactive Proofs for Muggles," *Journal of the ACM*, vol. 62, no. 4, pp. 1-64, 2015. https://doi.org/10.1145/2699436

[5] (`bensasson2016iop`) E. Ben-Sasson, A. Chiesa, and N. Spooner, "Interactive Oracle Proofs," in *TCC 2016-B*, LNCS vol. 9986, Springer, pp. 31-60, 2016. https://doi.org/10.1007/978-3-662-53644-5_2

[6] (`ames2017ligero`) S. Ames, C. Hazay, Y. Ishai, and M. Venkitasubramaniam, "Ligero: Lightweight Sublinear Arguments Without a Trusted Setup," in *Proc. ACM CCS 2017*, pp. 2087-2104, 2017. https://doi.org/10.1145/3133956.3134104

[7] (`canetti2019fiatshamir`) R. Canetti et al., "Fiat-Shamir: From Practice to Theory," in *Proc. ACM STOC 2019*, pp. 1082-1090, 2019. https://doi.org/10.1145/3313276.3316380

[8] (`nagel2019dfq`) M. Nagel, M. van Baalen, T. Blankevoort, and M. Welling, "Data-Free Quantization Through Weight Equalization and Bias Correction," in *Proc. IEEE/CVF ICCV 2019*, pp. 1325-1334, 2019 (arXiv:1906.04721). https://doi.org/10.1109/ICCV.2019.00141

[9] (`setty2020spartan`) S. Setty, "Spartan: Efficient and General-Purpose zkSNARKs Without Trusted Setup," in *CRYPTO 2020*, LNCS vol. 12172, Springer, pp. 704-737, 2020. https://doi.org/10.1007/978-3-030-56877-1_25

[10] (`chiesa2021micali`) A. Chiesa and E. Yogev, "Tight Security Bounds for Micali's SNARGs," in *TCC 2021*, LNCS vol. 13042, Springer, pp. 401-434, 2021. https://doi.org/10.1007/978-3-030-90459-3_14

[11] (`demoura2021lean4`) L. de Moura and S. Ullrich, "The Lean 4 Theorem Prover and Programming Language," in *CADE 28*, LNCS vol. 12699, Springer, pp. 625-635, 2021. https://doi.org/10.1007/978-3-030-79876-5_37

[12] (`liu2021zkcnn`) T. Liu, X. Xie, and Y. Zhang, "zkCNN: Zero Knowledge Proofs for Convolutional Neural Network Predictions and Accuracy," in *Proc. ACM CCS 2021*, pp. 2968-2985, 2021. https://doi.org/10.1145/3460120.3485379

[13] (`so2021primer`) D. R. So, W. Manke, H. Liu, Z. Dai, N. Shazeer, and Q. V. Le, "Primer: Searching for Efficient Transformers for Language Modeling," in *NeurIPS*, vol. 34, pp. 11881-11895, 2021 (arXiv:2109.08668).

[14] (`ho2022aeneas`) S. Ho and J. Protzenko, "Aeneas: Rust Verification by Functional Translation," *Proc. ACM Program. Lang. (ICFP)*, vol. 6, pp. 711-741, 2022. https://doi.org/10.1145/3547647

[15] (`dao2022flashattention`) T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Re, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," in *NeurIPS*, vol. 35, pp. 16344-16359, 2022 (arXiv:2205.14135).

[16] (`bensasson2023proximity`) E. Ben-Sasson, D. Carmon, Y. Ishai, S. Kopparty, and S. Saraf, "Proximity Gaps for Reed-Solomon Codes," *Journal of the ACM*, vol. 70, no. 5, pp. 1-57, 2023. https://doi.org/10.1145/3614423

[17] (`kwon2023vllm`) W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. ACM SOSP 2023*, pp. 611-626, 2023. https://doi.org/10.1145/3600006.3613165

[18] (`conway2024opml`) K. D. Conway, C. So, X. Yu, and K. Wong, "opML: Optimistic Machine Learning on Blockchain," arXiv:2401.17555, 2024. https://arxiv.org/abs/2401.17555

[19] (`dao2024mamba2`) T. Dao and A. Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," in *ICML*, PMLR vol. 235, pp. 10041-10071, 2024 (arXiv:2405.21060).

[20] (`sun2024zkllm`) H. Sun, J. Li, and H. Zhang, "zkLLM: Zero Knowledge Proofs for Large Language Models," in *Proc. ACM CCS 2024*, pp. 4405-4419, 2024 (arXiv:2404.16109). https://doi.org/10.1145/3658644.3670334

[21] (`zhong2024distserve`) Y. Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving," in *USENIX OSDI 24*, pp. 193-210, 2024 (arXiv:2401.09670).

[22] (`zhu2024hoppercc`) J. Zhu, H. Yin, P. Deng, A. Almeida, and S. Zhou, "Confidential Computing on NVIDIA Hopper GPUs: A Performance Benchmark Study," arXiv:2409.03992, 2024. https://arxiv.org/abs/2409.03992

[23] (`ong2025toploc`) J. M. Ong et al., "TOPLOC: A Locality Sensitive Hashing Scheme for Trustless Verifiable Inference," arXiv:2501.16007, 2025. https://arxiv.org/abs/2501.16007

[24] (`wang2025zkdeepseek`) Y. Wang, "Zero-Knowledge Proof Based Verifiable Inference of Models (ZK-DeepSeek)," arXiv:2511.19902, 2025. https://arxiv.org/abs/2511.19902

[25] (`nvidia2025nemotron3`) NVIDIA, "NVIDIA Nemotron 3: Efficient and Open Intelligence," arXiv:2512.20856, Dec. 2025. https://arxiv.org/abs/2512.20856

[26] (`nvidia2026super`) NVIDIA, "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning," arXiv:2604.12374, Apr. 2026; checkpoint https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16

[27] (`nvidia2026ultra`) NVIDIA, "Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning," arXiv:2606.15007, Jun. 2026; checkpoint (OpenMDW-1.1, rev `77df655d5e9f8362164ed14dd8b48f8bce657498`) https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16

[28] (`attestable2026aug`) Attestable, "Proving LLMs at Scale," 17 Aug. 2026. https://attestable.com/blog/proving-llms-scale (accessed 2026-12-28).

[29] (`kapelko2026verinf`) E. Kapelko, L. Neuwirth, and J. Petrie, "VerInf: zero-knowledge proofs of LLM inference," 2026 (companion draft by J. Petrie, "VerInf: Zero-Knowledge Proofs of Inference for Frontier-Scale Models on a Single Machine," 2026). https://github.com/JamesPetrie/VerInf (accessed 2026-12-28).

[30] (`anthropic2026provable`) Anthropic, "Progress on provable inference for large language models," 2 Nov. 2026. https://www.anthropic.com/research/provable-inference (accessed 2026-12-28).

[31] (`song2026flashprovenext`) L. Song, "FlashProve-Next: Verifiable Inference for Production LLM APIs," arXiv:2611.33741, Nov. 2026. https://arxiv.org/abs/2611.33741

[32] (`attestable2026dec`) Attestable, "Provable Security Is How We Survive ASI," 4 Dec. 2026. https://attestable.com/blog/provable-security-survive (accessed 2026-12-28).

[33] (`anthropic2026flashprove`) Anthropic, "Progress on FlashProve: New features and improved efficiency," 17 Dec. 2026; FlashProve v0.20.0 (`c0b901329435f3060a9b98720529ef1d5575ae69`): https://www.anthropic.com/research/progress-on-flashprove and https://github.com/anthropics/FlashProve (accessed 2026-12-28).

[34] (`lucid2026nemoflash`) Lucid Computing, "NemoFlash: Proving NVIDIA Nemotron 3 Ultra (550B-A55B) Inference with FlashProve and Public Proof Archive (Discussion #71)," Dec. 2026. https://github.com/Lucid-Computing/NemoFlash and https://github.com/Lucid-Computing/NemoFlash/discussions/71 (accessed 2026-12-28).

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
| `0010` | S4 / 0005 | B3: two-pass `addStates` in `scan_folds.cu`; `cards <= 32` (`DslWalkFloats.lean:109`) | CUDA + `cards` | Prover only (`cards` not theorem-read) |
| **`0011`** | **S4 / 0005** | B2/B3: `scan.py`, `scan_steps.cu` 256-thread block, `takes.py`, `DslMember.lean:66` | Python/CUDA/**Lean** | **Soundness TCB:** widens `Dsl.sized` (`<= 32` bf16) |
| **`0012`** | **S5 / 0006** | B4: `MixExperts.lean:14` (`Experts.ok`: `shared <= 2^14`) | **Lean `KL/`** | **Soundness TCB:** widens `Experts.ok` (`norm_num`, Prop. 3) |
| `0013` | S5 / 0006 | B4: `experts.py`, `takes.py` shared hidden to 16,384 | Python planner | None |
| `0014` | S5 / 0006 | B5: `takes.py` (`<= 2^22`) and `DslWalkFloats.lean:110` (`cards <= 2^19`) | Python + `cards` | None (`cards` not theorem-read) |
| `0015` | S5 / 0006 | B5: `ULTRA_WIDE` shape in `functions/hybrid/rules.py` | Python planner | None |
| `0016` to `0019` | S6 / 0009 | `NEMOFLASH_CARD_BYTES` rooms, H200 `start.py`/`fit.py`, `kept_gib` past $2^{34}$ | Planner/prover/setup | None (memory/disk placement) |
| `0020` | S7 / 0008 | `run/setup.py --gains FILE` custom gain loader | Setup | None |
| `0021` | S8 / 0012 | `run/write.py` 8 GiB/card KV cache cap | Writer | None |
| `0022` to `0023` | S9 / 0010 | `examples/ultra-bf16.*` (1K, 8K) and `tests/unseen/ultra.*` | Specs / tests | None |
| `0024` | S10 / 0014 | `tests/ultra_scan.py` CPU scan inputs at 256 live heads | Tests | None |
| **`0025`** | **S11 / 0011** | `proved/FV/{Exe/Lower,Sources}.lean`, `run/ultra_build.sh`, `tests/ultra_lower.sh` | **Proved lowerer** | **TCB binding:** binds `fv` to fork `KL`; `FV.lower*` unchanged |
| **`0026`** | **S12 / 0018** | `run/ultra_ingest.py` reversible 0.27% rescaling + `run/ultra-1k-8.par` | Ingest / params | **Attribution TCB:** modifies 15 shards; zero Lean/protocol edit |
| `0027` | S13 / 0019 | `run/ultra_files.py` (`--ultra-files`) materializing 949 direct BF16 views | Provider layout | None (identical bits; completeness only) |
| **`+1`** | 27 Dec bundle | `verify/published.patch`: adds `"--published"` to `run/ultra_files.py:202` | Setup flag | **Drops weight hiding** for `eight-replies`; zero verifier edit |

---

## Appendix B. Archive and job-ID provenance manifest

**Table B.1. Provenance manifest for cited runs, archived logs, and private-archive records.**

| Job ID or artifact | Description | Location in `nemoflash-ultra-proofs.tar.gz` |
| --- | --- | --- |
| `job 21101` (`JOB-1`) | 24 Dec Proof 1 setup, control, run, prove (Machine-A) | `records/one-reply/{setup,prove}.{log,json,timing.json}`, `{control,run}.{json,timing.json}`, `report.json`, `proofs/one-reply/` |
| `job 21384` (`JOB-2`) | 24 Dec Proof 1 `take` + CPU verify (Machine-B) | `records/one-reply/verify.{log,json,timing.json}`, `take.{json,timing.json}` |
| 24 Dec `control`/`run`/`take` raw logs | Raw stdout logs from 24 Dec writer/take steps | Not preserved (excluded; JSON manifests and timings are in `records/one-reply/`) |
| `job 21950` (`JOB-4`) | Post-Proof-1 GPU card test (`148.2 GB`/card cleared) | `records/one-reply/card-test-after.log` |
| `job 19762` (`JOB-9`) & `21949` | 23 Dec Machine-C `vk` + 24 & 27 Dec Lean rechecks | `records/key-machine-C.log`, `records/one-reply/recheck-machine-C.log`, `records/recheck-both-machine-C.log` |
| 27 Dec `eight-replies` | Proof 2 `--published` setup + prove + verify (Machine-A) | `records/eight-replies/{setup,ask-write-prove-verify}.log`, `proofs/eight-replies/` |
| 27 Dec overhead runs | 8-slot and 112-slot logs + 11 vLLM runs + `traffic.json` | `overhead/{prove-8,prove-112}.log`, `fit-112.json`, `traffic.json`, `vllm-*.jsonl`, `report-output.txt`, `code/` (30 proofs excluded) |
| 27 Dec arm64 `--quick` | Unmodified `c0b9013` Docker check (arm64 Mac) | `records/quick-check-arm64.log`, `verify/{Dockerfile,recheck.py,published.patch}` |
| `job 14049`, `14267`, `14124`, `14139`, `14196`, `14280` | 22 Dec `lean/tools/check.sh`, `proved/check.sh`, CUDA build, card test, MIR check | Private run archive only (summarized in `fork/README.md` [34]) |
| `job 12249`, `12344`, `natconvert-14102`, `17935`, `17438` | Rescaling search, 96-gain/`bf16_mixed.py`, full derivation, 4,097-prompt sweep, tmpfs walk | Private run archive only (summarized in RFC 0018 and RFC 0019 [34]) |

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

Requires x86-64 Linux (`elan` Lean 4.33.1 `819816b2`, `rustup`, Python 3.12, `g++` 13, ~70 GB disk, `45.98 GiB` RAM). Running `sh proved/build.sh plain` before `./build.sh road verifier proved` builds pure Aeneas `fv` without unproved `fast/` files:

```sh
(
set -eu; W=$(mktemp -d); cd "$W"
git clone https://github.com/Lucid-Computing/NemoFlash && cd NemoFlash
git checkout ddcbb2da438468a1dfede6096ce909125d4f2f8d
python3 tools/fork.py materialize "$W/fork" && cd "$W/fork"
test "$(git rev-parse HEAD)" = 23533063368f5e9a627ba44c50f2dce65a63660d
git diff c0b901329435f3060a9b98720529ef1d5575ae69..HEAD -- lean/ proved/FV/ examples/ultra-bf16.model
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

Reproducing `49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a` requires 8x H200 (>=3.3 TiB NVMe, 2+ TiB RAM) and NVIDIA's pinned checkpoint (`ce700824...`):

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
