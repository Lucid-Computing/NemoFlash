# NemoFlash

**Full end-to-end zero-knowledge proofs of native BF16 inference for NVIDIA Nemotron 3 Ultra (550B-A55B), built by Lucid Computing on Anthropic's FlashProve.**

<p>
  <a href="paper/nemoflash.pdf"><img alt="Research paper PDF" src="https://img.shields.io/badge/paper-26--page%20PDF-1B3BFF?style=for-the-badge&logo=adobeacrobatreader&logoColor=white"></a>
  <a href="https://lucid-computing.github.io/NemoFlash/"><img alt="Docs" src="https://img.shields.io/badge/docs-GitHub%20Pages-1B3BFF?style=for-the-badge&logo=readthedocs&logoColor=white"></a>
  <a href="https://github.com/Lucid-Computing/NemoFlash/discussions/71"><img alt="Proof archive" src="https://img.shields.io/badge/proofs-Discussion%20%2371-0B0B0B?style=for-the-badge&logo=github&logoColor=white"></a>
  <a href="https://github.com/anthropics/FlashProve/tree/c0b901329435f3060a9b98720529ef1d5575ae69"><img alt="Upstream FlashProve" src="https://img.shields.io/badge/FlashProve-v0.20.0%20%7C%20c0b9013-0B0B0B?style=for-the-badge"></a>
  <a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498"><img alt="Model" src="https://img.shields.io/badge/model-Nemotron%203%20Ultra%20550B--A55B-76B900?style=for-the-badge&logo=nvidia&logoColor=white"></a>
  <a href="LICENSE"><img alt="Licence Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-D22128?style=for-the-badge&logo=apache&logoColor=white"></a>
</p>

[Research paper (PDF)](paper/nemoflash.pdf) · [Technical write-up](docs/blog/proving-nemotron-3-ultra.md) · [Docs site](https://lucid-computing.github.io/NemoFlash/) · [Proof archive (Discussion #71)](https://github.com/Lucid-Computing/NemoFlash/discussions/71) · [Verify the proofs](#verify-the-proofs-yourself) · [Spec](docs/SPEC.md) · [RFCs](rfcs/README.md) · [Roadmap](docs/ROADMAP.md)

NemoFlash extends Anthropic's [FlashProve](https://github.com/anthropics/FlashProve) (v0.20.0, pinned at `c0b901329435f3060a9b98720529ef1d5575ae69`) with a 27-patch fork to generate and verify full end-to-end zero-knowledge proofs of native BF16 inference for NVIDIA Nemotron 3 Ultra 550B-A55B (549.3B backbone / 560.5B stored parameters; 55.0B active per token) on a single 8× NVIDIA H200 node. To our knowledge as of 28 December 2026, Ultra is the largest model with an open-source, publicly verifiable, full end-to-end cryptographic zero-knowledge inference proof covering all 108 blocks (60 FlashProve layers, embedding to logits): 1.37× the total parameters and 3.2× the active parameters per token of Meta Llama 4 Maverick (400B total / 17B active), the prior largest model proved end to end in open-source ZK systems (VerInf and FlashProve). It is also the largest model publicly reported as proved end to end in native BF16 without weight quantisation, and at 55.0B active parameters per token, the highest active compute per token reported for an end-to-end ZK inference proof.

In closed-source commercial work without public code, a public verifier or downloadable proof artefacts, [Attestable reported on 4 December 2026](https://attestable.com/blog/provable-security-survive) proving a modified integer-quantised GLM-5.3 (754B-class MoE, ~40B active, up to 1M context, ~3.5 MB proof, ~200 ms single-thread CPU verify on 8× H200) and integer-quantised Llama 4 Maverick (400B / 17B active). Our two 18.4 MB batch proofs cover distinct commitment modes: `one-reply` (27 patches) is a weight-hiding zero-knowledge proof under a secret PRF key, while `eight-replies` (27 patches plus `verify/published.patch`) is a public-weight succinct validity proof under FlashProve's `--published` key. Both verify to exact match (`score G = 0`) on CPU without weights or GPUs across three Lucid-operated machines, including with Lean on a verifier key derived from scratch on a separate host (no external third-party audit yet), and are published with commitment proofs, run logs and verification scripts in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71).

> [!IMPORTANT]
> This claim covers open-source, publicly verifiable, full end-to-end cryptographic zero-knowledge proofs (zkSNARKs / IOPs) with downloadable proof artefacts, public verifiers and open Lean 4 proofs. It is distinct from closed-source commercial reports without public proofs (such as Attestable's 4 December 2026 modified integer-quantised GLM-5.3 benchmark), isolated component-only benchmarks such as ZK-DeepSeek (`arXiv:2511.19902`, which benchmarks 8 isolated DeepSeek-V3 submodules with no full forward-pass proof), hardware TEE attestation (NVIDIA Confidential Computing, Phala, Tinfoil), optimistic fraud proofs (opML) and activation-hash checks (TOPLOC).
>
> The committed weights are a bit-for-bit reversible power-of-two rescaling of 0.27% of Ultra's routed expert neurons (336,168 pairs across 3 layers; exact for stored shard round-trips and unclamped tested BF16 logits, while FlashProve's non-homogeneous fixed floor/clamp operator was spot-checked on one prompt in `bf16_mixed.py`). Linking the commitment to NVIDIA's release rests on our run records. Both published proofs cover single next-token greedy outputs (`limit = 1`, `temp = 0`) at 1K context, use an unlisted verifier key built from widened Lean predicates in our fork that no outside party has audited yet, and use FlashProve's stand-in safeguard placeholder. Full caveats are in [Scope and limitations](#scope-and-limitations).

## Research paper

*NemoFlash: Formally Verified Zero-Knowledge and Public-Weight Inference Proofs for a 550B-Parameter Hybrid Mamba-2 and Mixture-of-Experts Model in Native BF16* (Lucid Computing, 28 December 2026).

| Artefact | Contents |
| --- | --- |
| [26-page two-column PDF (`paper/nemoflash.pdf`)](paper/nemoflash.pdf) | Compiled via `tectonic` from LaTeX (0 warnings, 0 overfulls); also hosted live at [lucid-computing.github.io/NemoFlash/nemoflash.pdf](https://lucid-computing.github.io/NemoFlash/nemoflash.pdf) |
| [LaTeX source (`paper/nemoflash.tex`)](paper/nemoflash.tex) & [BibTeX (`paper/references.bib`)](paper/references.bib) | Complete two-column LaTeX source with 47 live-verified BibTeX entries |
| [Markdown manuscript (`paper/nemoflash.md`)](paper/nemoflash.md) & [vector figures (`paper/figures/`)](paper/figures/) | Stage 4.5-verified manuscript source and 4 publication vector PDF figures ([fig1](paper/figures/fig1_landscape_scaling.pdf) to [fig4](paper/figures/fig4_overhead_and_memory.pdf)) with reproducible scripts in [paper/README.md](paper/README.md) |
| [Auditable process record (`paper/PROCESS_RECORD.md`)](paper/PROCESS_RECORD.md) | Provenance across Stages 1 to 6: 5-seat peer review, 3-gate re-review and Stage 4.5 fresh integrity pass with 0 blocking defects across all 7 AI failure modes |

New formal results and systems analyses in the paper beyond the companion blog post:

- Squared-ReLU gauge theory under FlashProve's non-homogeneous operator `Phi_e` (Proposition 3): proves exact stride-4 mid-range homogeneity on `[2^-13, 2^15)`, deterministic Cauchy-Schwarz clamp exclusion (`>= 7.92×` margin on all realisable post-RMSNorm inputs), and a pre-square floor residual bound below `2^-32` (`2^(2 e_def - 32) ||D_{i,j}||_2`) on `[0, 2^-13)`.
- Lean 4 BCS random-oracle soundness and formal theorem chain (Sections 3 and 4): derives exact ROM soundness inequalities from pinned upstream Lean, reconciles the 0.30-bit gap between `plan/audit` (`2^-120.93`) and `klv keep` (`2^-121.23`), and maps the three-layer formal chain (`lean/KL/`, `proved/FV/`, `readable/`) for unlisted kept keys.
- Complete toolchain TCB, roofline scaling and governance (Sections 6 and 7): enumerates the executable toolchain TCB (`Lean-to-C/clang` for `klv`, `rustc` for `fv` and `verifier/`, Charon/Aeneas MIR checking), fits `T(B) = 7.85 + 1.780 B` s reconciled with two-pass overlapped DMA, and models 8× H200 cloud unit economics alongside CT/Sigstore transparency-log governance.

See [Citation and licence](#citation-and-licence) below for the `lucid2026nemoflash` BibTeX entry.

## Headline results

Both verified proofs share one 8-slot verifier key (`run/ultra-1k-8.par`, `Key(length = 1024, slots = 8)`, `prime128_binary128`, Reed-Solomon, BLAKE2b, `work = 23`, 128-bit security target, audited at 120.93 bits overall and 101.72 bits without proof-of-work):

- Verifier key (`vk`): `fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409`
- Fork commit (27 patches on `c0b9013`): `23533063368f5e9a627ba44c50f2dce65a63660d` (tree `2c5cfee58cfa3f1f63b626e98c81454be6913895`; `eight-replies` setup also applied the 1-word `verify/published.patch`)

### Verified end-to-end proofs (8-slot key, published in Discussion #71)

| Metric | `one-reply` (24 Dec 2026) | `eight-replies` (27 Dec 2026) |
| --- | --- | --- |
| Proof mode & weight key | Weight-hiding ZK (secret random PRF key; 27 patches) | Public-weight validity (`--published` key; 27 patches + `published.patch`) |
| Requests proved (8-slot batch) | 1 real request + 7 filler slots | 8 real multilingual requests (EN/JA/PL), 0 fillers |
| Tokens in / out (`limit = 1`, `temp = 0`) | 30 in / 1 out (`"4"`) | 7,923 in (989 to 991 each) / 8 out (1 next token each) |
| `model` commitment | `2c410b667e88...3fe7ff7f` | `49179085a94e...85595b5a` |
| Score | `G = 0, K = 0, E = 0` (1 exact) | `G = 0, K = 0, E = 0` on all 8 (8 exact) |
| Batch proof (`given/proof`) | 18.44 MB (`18,435,474 B`, `00a9437ce99a...b8c7243b`) | 18.43 MB (`18,433,394 B`, `49915a808d76...67ca783d`) |
| Full `given/` bundle (proof + keep + receipts) | 27.30 MB (`27,300,323 B`) | 27.36 MB (`27,358,336 B`) |
| Prove time on 8× H200 (whole cmd incl. load) | 200.7 s (unfitted peak 149.98 GB / 139.68 GiB HBM/card, 1.19 TB RSS) | 192 s (peak HBM/RSS unrecorded) |
| CPU verify (with Lean + proved `fv` without `fast/`) | 25.6 s (Machine-B, 64 threads, 2.22 GB RSS) | 25 s (Machine-A; verify RSS/threads unrecorded) |
| One-time setup (per site and key) | 3h 50m (`13,820.8 s`, fresh conversion) | 1h 02m (`3,726 s`, reused converted weights) |
| Cross-host Machine-C Lean recheck (Lucid) | Passed (`with fast/`); mutated reply & proof byte rejected (exit 1) | Passed (`with fast/`); mutated reply & proof byte rejected (exit 1) |
| Quick check (`--quick`, unmodified `c0b9013`) | Passed (arm64 Mac Docker; generic IOP check only, trusts bundle `vk`) | Passed (arm64 Mac Docker; generic IOP check only, trusts bundle `vk`) |

Both Machine-B (`one-reply`) and Machine-A (`eight-replies`) full checks built `fv` without `fast/` (pure Aeneas-translated Rust core alongside compiled Lean `klv`) and returned exit code `0` with the verbatim verdict:

```text
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)
```

In internal cross-host replay on a third Lucid-operated machine (Machine-C, x86-64 Linux, 96 CPU threads), we derived the verifier key from scratch from the three public texts and index seals in 1h 57m 14s (45.98 GiB / 49.37 GB peak RSS, 13 GB disk), yielding byte-for-byte the same key. Machine-C then verified both proofs with Lean (`klv`) and `fv` (`with fast/`, substituting three unproved SIMD/threading files so its verdict adds `its fast build in part unproved`) and rejected a mutated reply and a flipped proof byte on each proof (exit code `1`, 23 s combined across all six runs). No external third party has audited the fork or re-verified either proof yet. The 27 December `eight-replies` run added one word (`--published`) to the flag allowlist in `run/ultra_files.py` (`verify/published.patch` in the archive), which drops weight hiding for that commitment and changes no proof verification.

### Steady-state proving overhead (unverified timing runs)

On 24 December, running `write` (118.6 s) plus `prove` (200.7 s) took 2.65× an unproved control run (120.6 s). That ratio is a cold-load artefact: all three commands loaded 1.1 TB of BF16 weights from disk (~113 s of load against ~5.4 s of generation). Steady-state proving throughput was measured separately on 27 December on Machine-A (8× H200, 140.40 GiB / 150.75 GB HBM per card) over 15 batches of 1,001-token synthetic requests (`501` prompt + `500` given reply tokens), against vLLM 0.35.0 BF16 prefill on the same node (`steps=8192`, TP=8, EP on, `enforce_eager=True`, `NCCL_NVLS_ENABLE=0` because NVLS failed on this machine):

| Workload (Machine-A, 8× H200) | Mean batch time (batches 1 to 9) | Total throughput | Per-GPU throughput | Proof size (unverified) | Slowdown vs vLLM BF16 prefill | Est. slowdown (traffic-free vLLM) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM 0.35.0 BF16 prefill (128 prompts/round, 1,024 tok; eager, NVLS off) | 7.395 s / 131,072 tok | 17,725 tok/s | 2,216 tok/s/GPU | n/a | 1.0× | 1.0× |
| Prover at 112 req/proof (114,688 pos/batch; self-check only) | 207.2 s (206.6 to 207.8 s) | 541 tok/s | 68 tok/s/GPU | 28.7 MB (unarchived) | 32.8× | ~39× `[est]` |
| Prover at 8 req/proof (8,192 pos/batch; self-check only) | 22.1 s (21.9 to 22.3 s) | 363 tok/s | 45 tok/s/GPU | 18.4 MB (unarchived) | 48.9× | ~59× `[est]` |

Run `python3 tools/overhead/report.py` to recompute the overheads from the stored logs. It requires the five original prefill attempts and all six attempts from the second pass. For a separate first-pass measurement, supply just its file and a prover log as described in the script. The report lists the actual attempt and memory failure counts.

Every timing figure in this table recomputes directly from the archived logs in `$PKG/overhead/` via `overhead/code/report.py` (`fit-112.json` checks a pre-launch `cudaMemGetInfo` floor of 143.7 GB free HBM/card with 2.0 GB spare and 1,350 GB host RAM, distinct from Proof 1's unfitted 149.98 GB `nvidia-smi memory.used` peak). Setup, weight loading, reply generation and client verification are excluded. None of the 30 timed proof binaries is archived or client-verified: all 30 passed only the prover's unproved self-check, and no 112-request 28.7 MB proof has ever been checked by the client verifier on CPU. Because NVLS was disabled and vLLM ran with `enforce_eager=True`, `traffic.json` estimates traffic-free vLLM prefill at ~1.20× (~21,314 tok/s). This 32.8× ratio is not directly comparable to Anthropic's 12 to 22× BF16 figure, which measured Maverick (400B / 17B active) on H100s against vLLM with FP8 experts.

## Why Ultra broke FlashProve and what we built

For the full engineering write-up, see [docs/blog/proving-nemotron-3-ultra.md](docs/blog/proving-nemotron-3-ultra.md).

### Extending FlashProve to a 550B hybrid model

Nemotron 3 Ultra is the largest open model whose every block kind already exists in FlashProve's `functions/hybrid` BF16 route: 48 Mamba-2 blocks, 48 LatentMoE blocks (512 routed experts, top-22, latent 2,048, non-gated squared-ReLU experts plus one shared expert, sigmoid router with FP32 selection bias) and 12 NoPE GQA attention blocks, grouped into 60 FlashProve layers with 1.099 TB of BF16 backbone weights (excluding the 11.2B MTP head).

Our 27-patch fork (`fork/patches/` on `c0b9013`, indexed in [fork/README.md](fork/README.md)) leaves the underlying zkSNARK/IOP protocol, exact-sums BF16 arithmetic and DiFR scoring untouched, and lifts the five size bounds that blocked Ultra into a new `UltraWide` shape:

| Bound | Upstream limit | Ultra | Fork change |
| --- | ---: | ---: | --- |
| B1: FlashProve layers | `<= 48` (Python) | 60 | Raised Python cap to 64 ([RFC 0007](rfcs/0007-depth-beyond-48.md)) |
| B2: Mamba-2 heads (`d_inner`) | `< 256` (`< 2^14`) | 256 (`2^14`) | Raised to `<= 256` / `<= 2^14` in Python, `scan_steps.cu` and Lean (`Scan.ok`, internal `MixScanTop.wide`, 8 proof files; [RFC 0005](rfcs/0005-mamba2-wide-heads.md)) |
| B3: Mamba-2 heads per group | `<= 16` | 32 | Two-pass `addStates` kernel in `scan_folds.cu` (44 KiB static smem vs 116 KiB single-pass), plus Lean `Dsl.sized` (bf16) and non-theorem `cards` ([RFC 0005](rfcs/0005-mamba2-wide-heads.md)) |
| B4: Shared expert hidden | `<= 2^13` (8,192) | 10,240 | Raised to `<= 2^14` in Python and Lean (`Experts.ok`, `MixExpertsTotal.total.size`: 4 bits overall headroom under `2^272`, ~44 bits on the shared term; [RFC 0006](rfcs/0006-latent-moe-at-ultra-widths.md)) |
| B5: Per-card expert rows | `<= 2^18` (262,144) | 327,680 | Raised to `2^19` rows/card (`pool * max <= 2^22`) in Python and non-theorem `cards` ([RFC 0006](rfcs/0006-latent-moe-at-ultra-widths.md)) |

Beyond size bounds, the queue adds NemotronH config normalisation ([RFC 0004](rfcs/0004-checkpoint-ingestion-and-source-text.md)), H200 card-aware memory and disk budgets (`NEMOFLASH_CARD_BYTES`, [RFC 0009](rfcs/0009-prover-memory-plan.md)), and standalone file materialisation for 949 direct BF16 weight views ([RFC 0019](rfcs/0019-ultra-weight-files.md), patch 0027), cutting the OS page-cache walk from 2.162 TB to 1.101 TB so Ultra fits in 2 TiB of host RAM.

Only 6 of the 27 patches touch `.lean` files (`0009` to `0012`, `0014`, `0025`, spanning 12 files in `lean/KL/` and 2 files in `proved/FV/`): patches `0009`, `0011` and `0012` widen theorem-read bounds (`Scan.ok`, internal `MixScanTop.wide`, `Dsl.sized` for bf16, `Experts.ok`), `0010` and `0014` update non-theorem `cards` checks in `DslWalkFloats.lean`, and `0025` binds `proved/FV` source marks to the fork's `KL` while leaving all three lowering functions checksum-identical. Zero top-level soundness theorem statements in `lean/KL/FinalTop.lean`, `lean/Library/Face/Final/BareCompiled.lean` or `lean-spec/` changed relative to upstream `c0b9013`. On 22 December 2026, `lean/tools/check.sh` passed from scratch on two separate Lucid x86-64 Linux machines (64 min and 65 min, identical sum `61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55`), checking 3,428 files and 121,409 theorems with 0 `sorry` and only Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Patch 0027 modifies nothing under `lean/`.

### Squared-ReLU gauge rescaling for three refusing expert layers

With all five bounds lifted, FlashProve's unmodified converter (`functions/hybrid/experts_frame.py`) still refused Ultra's pinned BF16 checkpoint in 3 of 48 routed expert layers (checkpoint blocks 1, 3 and 5; frame layers 0, 1 and 2). For each expert layer, the converter chooses one layer-wide power-of-two gain exponent `e` that must keep peak squared activations below the `2^15` clamp while holding faint-row contributions below `2^-12` of the usual sum. In block 1, the lowest clamp-safe exponent is `e = -10`, where the faint total is already `1.23617e-16` against an allowed `1.91977e-27`. Lowering `e` breaks the clamp; raising `e` only adds nonnegative faint terms. No single exponent satisfies both inequalities on those three layers.

Rather than weakening the converter or changing the proof check, [RFC 0018](rfcs/0018-reversible-ultra-ingest.md) (patch 0026) uses the degree-2 positive homogeneity of squared ReLU, `max(U · x, 0)^2 · D`. For any integer `q`, scaling an up-projection row by `U -> 2^q U` and its paired down-projection column by `D -> 2^(-2q) D` cancels in unclamped real arithmetic (`2^(2q) · 2^(-2q) = 1`). Because both factors are exact powers of two, rescaling shifts only the 8-bit BF16 exponent while leaving the 7-bit mantissa untouched for weights in normal range.

Rescaling 336,168 routed expert neuron pairs (0.27%) across 15 of 232 shards (targets `e = -23, -20, -11` in blocks 1, 3 and 5; 1,376,944,128 BF16 words modified; 217 shards linked unmodified) passes all 96 gain checks across 108 blocks in the untouched FlashProve converter. Inverting `(+q, -2q)` recovers NVIDIA's exact published SHA-256 on all 15 modified shards, safetensors headers included. Across 4,097 prompts × 131,072 vocab = 537,001,984 next-token logits in an unclamped PyTorch BF16 evaluator (BF16 products with FP32 residual stream across all 108 blocks), original and rescaled weights produced 0 bit differences (4,096 prompts are synthetic questions from 12 templates spanning 20 distinct top tokens, and shifted-neuron activation counts on those prompts were not recorded). Inside FlashProve's non-homogeneous fixed floor/clamp operator `Phi_e`, lowering layer gain `e_def -> e_new` shifts effective floor and clamp thresholds asymmetrically (`e_new` for unshifted `q = 0` neurons; `e_new - q <= e_def` for shifted `q < 0` neurons), while any floor quantisation residual `delta` inside `Phi` is multiplied by `2^(-2q)` (up to `2^32`) via `2^(-2q) D` and counterbalanced by the layer output factor `2^(2 e_new)` for net `2^(2(e_new - q)) * delta <= 2^(2 e_def) * delta`. A 1-prompt spot-check in `reference/bf16_mixed.py` produced 0 final logit differences (with blocks 3 and 5 pre-rounding diffs unrecorded), leaving full corpus calibration to [RFC 0008](rfcs/0008-numerics-calibration.md).

## Verify the proofs yourself

Both proofs, their commitment proofs, receipts, run records and overhead logs are published in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71). Because GitHub caps Discussion attachments at 25 MB per file and each proof's `given/` directory alone is ~27.1 MB compressed, `nemoflash-ultra-proofs.tar.gz` (71,854,631 bytes / 68.53 MiB, 130 checksummed files) is split into four store-mode `.zip` parts (`part01.zip` to `part04.zip`, each under 20 MB) that reassemble bit-for-bit.

### 1. Reassemble and verify the archive checksums

Download `nemoflash-ultra-proofs.tar.gz.part01.zip` through `part04.zip` from [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71) into an empty directory, then reassemble and verify all 130 files (on macOS, replace `sha256sum` with `shasum -a 256`):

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
echo "769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3  nemoflash-ultra-proofs.tar.gz" | sha256sum -c -
tar -xzf nemoflash-ultra-proofs.tar.gz
cd nemoflash-ultra-proofs
sha256sum -c SHA256SUMS
export PKG="$PWD"
```

### 2. Quick check on unmodified upstream FlashProve (laptop, ~3 min)

This validates generic IOP transcript consistency against the prover-supplied verifier key shipped in the bundle using Anthropic's unchanged FlashProve `c0b9013` listed builds, with no GPUs and no weights (needs git, Docker with 8 GB RAM and network for the build; tested on arm64 Mac Docker). It skips Lean and the proved verifier, so it does not check Ultra's model semantics or our B1 to B5 Lean invariants:

```sh
(
set -eu
cd "$(mktemp -d)"
git clone https://github.com/anthropics/FlashProve
git -C FlashProve checkout c0b901329435f3060a9b98720529ef1d5575ae69
docker build -f "$PKG/verify/Dockerfile" -t flashprove-check FlashProve
for p in one-reply eight-replies; do
  docker run --rm -v "$PKG:/pkg:ro" flashprove-check \
    python3 -I -B /pkg/verify/recheck.py /pkg/proofs/$p /fp /tmp/work --quick
done
echo ALL DONE
)
```

Expected result: `ALL DONE` at the end, `, the listed builds` on the `fv`/`road` line, `exit code 1` on both negative controls (`changed reply` and `changed proof byte`), and twice:

```text
RECHECKED WITHOUT LEAN, ON THE KEY FROM THE BUNDLE: the verifier passed this proof and refused both changed copies.
```

### 3. Full check with Lean and from-scratch key derivation

To derive the verifier key from scratch yourself and run Lean (`klv`, compiled via Lean 4.33.1's bundled `clang`) with the proved Rust verifier (`fv`, compiled via `rustc`), use an x86-64 Linux machine with elan, rustup, Python 3.12 and `g++` 13 (~2 hours on 96 CPU threads, 45.98 GiB / 49.37 GB peak RAM and 13 GB disk for key derivation; ~3 hours on 46 cores, 38 GB RAM and 45 GB disk for Lean's programs; plus ~65 min if re-running `lean/tools/check.sh`). Materialise the 27-patch fork via `python3 tools/fork.py materialize "$W/fork"` (checking `git rev-parse HEAD` equals `23533063368f5e9a627ba44c50f2dce65a63660d`, produced identically from `main` at `7c14aa0` and PR #69 commit `05bde2f`), audit the diff against `c0b9013` and optionally run `lean/tools/check.sh`, run `sh proved/build.sh plain` before `./build.sh road verifier proved` (so `fv` builds without `fast/`), run `run/ultra_build.sh`, check text digests for both `one-reply/key` and `eight-replies/key`, then run `verify/recheck.py` without `--quick`. Copy-pasteable commands are in `START-HERE.md` inside the archive, in [docs/blog/proving-nemotron-3-ultra.md](docs/blog/proving-nemotron-3-ultra.md) and in [Discussion #71](https://github.com/Lucid-Computing/NemoFlash/discussions/71).

To recompute the steady-state overhead table from the logs using only Python:

```sh
cd "$PKG/overhead" && python3 -I code/report.py vllm-first-five.jsonl,vllm-six-more.jsonl traffic.json 8=prove-8.log 112=prove-112.log | diff - report-output.txt && echo SAME
```

## Scope and limitations

- `vk = fbb40e66...` is unlisted on FlashProve's `client/kits.txt`, so Anthropic's Rust-verifier theorem is not claimed for it. Full Lean verification requires our 27-patch fork, all cross-host checks so far ran on Lucid-operated machines, and nobody outside Lucid has audited the widened Lean predicates or independently verified either proof yet.
- Both verified proofs cover single next-token outputs (`limit = 1`, `temp = 0`) at 1K context scored to exact match (`G = 0`) under FlashProve's BF16 exact-sums function, which rounds differently from PyTorch or vLLM (`state space drops old tokens, and floors and clamps go untold`). `one-reply` is a weight-hiding zero-knowledge proof (1 real reply plus 7 filler slots under a secret PRF key); `eight-replies` is a public-weight validity proof (8 cut-off multilingual prompts of 989 to 991 tokens each, 1 continuation token each) under `--published` (`verify/published.patch`), which does not hide weights. Neither satisfies SPEC S1 (at least 30 real replies in one 112-slot batch) or 8K context.
- Only a cryptographic commitment (`model` digest) is visible to the verifier, not NVIDIA's checkpoint name. Both proofs have different commitments because they used different commitment keys, and tying the 0.27% rescaled weights to NVIDIA's pinned release (`77df655d`) rests on our run records (`--published` lets an 8× H200 verifier recompute `49179085...` from the rescaled copy, trusting `ultra_ingest.py`).
- FlashProve's stand-in safeguard placeholder is used in both proofs and detects nothing.
- Two fork verification items remain open: `readable/` is not adapted yet (two proofs in `readable/Mixed/` still expect `heads < 256`), and `proved/check.sh` passed all 428 proof files, axioms, replay and tests before stopping at upstream's `../SUMS` build list. Upstream's full `start.py test` suite has not run on the fork.
- Timing logs for the 30 overhead batches (8-slot and 112-slot) are archived in `$PKG/overhead/`, whereas the 30 timed proof binaries passed only the prover's unproved self-check and are neither archived nor client-verified. No 112-request 28.7 MB proof has been checked by the client verifier.
- Full corpus numerics calibration ([RFC 0008](rfcs/0008-numerics-calibration.md)) and adversarial score evaluation ([RFC 0013](rfcs/0013-score-calibration-and-adversarial-evaluation.md)) have not run yet.

## What comes next

Phase 1 on Ultra still has four open gates ([docs/ROADMAP.md](docs/ROADMAP.md)): verifying a 30+ reply batch on the 112-slot key (S1), running full corpus calibration ([RFC 0008](rfcs/0008-numerics-calibration.md)) and adversarial evaluation ([RFC 0013](rfcs/0013-score-calibration-and-adversarial-evaluation.md)), shipping 8K context keys ([RFC 0010](rfcs/0010-ultra-specs-and-keys.md)), and updating `readable/` alongside external review of the widened Lean predicates.

Beyond Phase 1 ([RFC 0017](rfcs/0017-beyond-phase-one.md)), our systems roadmap targets four tracks:

- Extending FlashProve across open-weights architectures beyond Mamba-2 + LatentMoE hybrids, adding support for the attention, linear-attention and native quantised blocks used in DeepSeek, Qwen, GLM and Kimi-class checkpoints.
- Porting the Hopper-only prover (`sm_90a`) to NVIDIA Blackwell (`sm_100`, B200/B300), where more than 100 of FlashProve's ~1,450 CUDA kernels currently compile to traps and `sm_100` BF16 MMA rounding must be checked before long BF16 proving can move across.
- Profiling proving workloads across GPU hardware regimes to map compute, HBM bandwidth and interconnect bottlenecks across batch sizes and precisions.
- Exploring disaggregated verifiable inference architectures that separate serving and proving pools by hardware profile; pairing FP8/NVFP4 serving on Blackwell with Hopper or Blackwell BF16 proving remains an open research hypothesis contingent on [RFC 0013](rfcs/0013-score-calibration-and-adversarial-evaluation.md) cross-precision score calibration (or an aligned `int_hybrid` port) and pre-sampling signed transcript commitments.

## Repository map

| Path | Contents |
| --- | --- |
| [paper/README.md](paper/README.md) | Standalone 26-page research paper (`nemoflash.pdf`, `nemoflash.tex`, 47-entry `references.bib`, `nemoflash.md`, 4 vector PDFs in `figures/`, `PROCESS_RECORD.md`) |
| [docs/blog/proving-nemotron-3-ultra.md](docs/blog/proving-nemotron-3-ultra.md) | Full technical write-up of the Ultra port, Lean re-proofs, RFC 0018 rescaling, proofs and overhead analysis |
| [docs/SPEC.md](docs/SPEC.md) | Technical specification: architecture, bounds, hardware plan and success criteria |
| [rfcs/README.md](rfcs/README.md) | 19 RFCs covering every design change, including [RFC 0018](rfcs/0018-reversible-ultra-ingest.md) and [RFC 0019](rfcs/0019-ultra-weight-files.md) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Milestone tracker (M0 to M6) mirroring GitHub issues |
| [docs/research/](docs/research/) | Evidence notes: [model survey](docs/research/01-model-selection.md), [system map](docs/research/02-flashprove-system-map.md), [limits](docs/research/03-limits-and-gaps.md), [resource model](docs/research/04-resource-model.md), [Mamba spike](docs/research/05-mamba-spike.md), [B5 spike](docs/research/06-b5-spike.md) |
| [fork/README.md](fork/README.md) | The 27-patch queue (`fork/patches/`) on upstream `c0b9013` and `fork/ultrawide-limits.json` |
| [configs/README.md](configs/README.md) | Unmodified NVIDIA `config.json` files, `ultra-checkpoint.sha256` and `flashprove-limits.json` |
| `tools/` | Parameter model, HBM estimator, docs linter, fork queue replay, manifests, pipeline, calibration, performance records and [overhead scripts](tools/overhead/) |
| [perf/overhead/](perf/overhead/) | Reduced prover logs, vLLM prefill rounds and the traffic trace for [RFC 0015](rfcs/0015-performance-targets.md#implementation-status) |
| `texts/`, `schemas/`, `eval/`, `ops/` | Source texts (`nemotron-ultra.model`, mini-Ultra toys, `ultra-bf16`), JSON schemas, RFC 0013 evaluation harness, generated runbooks |
| `tests/` | Linux unit tests and opt-in checks against the pinned fork |
| [AGENTS.md](AGENTS.md) | Contributor and agent rules, evidence tags and verification discipline |

Web documentation is published at [https://lucid-computing.github.io/NemoFlash/](https://lucid-computing.github.io/NemoFlash/).

## Local tools

These commands use Python 3.10+ with no third-party dependencies, GPUs or weights.
Collecting new timings requires the FlashProve fork, vLLM and eight H200s.

```sh
python3 tools/nemotron_params.py configs/nemotron-3-ultra.json
python3 tools/nemotron_params.py configs/nemotron-3-ultra.json --overlay fork/ultrawide-limits.json
python3 tools/hbm_estimate.py configs/nemotron-3-ultra.json
python3 tools/overhead/report.py
python3 tools/check_docs.py
python3 -m unittest discover -s tests -v
```

`nemotron_params.py` reproduces NVIDIA's stored total (`560,524,578,816` parameters) and backbone count (`549,308,968,960` total, `54,985,076,736` active per token), and checks every FlashProve bound against `configs/flashprove-limits.json`. `hbm_estimate.py` ports upstream's per-card memory formula and estimates `15 / 7 / 3 / 1` slots per H200 at 1K to 8K under proportional scaling (`14` planned and measured at 1K under [RFC 0009](rfcs/0009-prover-memory-plan.md)'s additive room rule). On macOS, 11 manifest and pipeline tests in `tests/` read `/proc/cpuinfo` and expect Linux (CI runs on `ubuntu-24.04` with Python 3.12).

## Citation and licence

```bibtex
@misc{lucid2026nemoflash,
  title  = {NemoFlash: Formally Verified Zero-Knowledge and Public-Weight Inference Proofs for a 550B-Parameter Hybrid Mamba-2 and Mixture-of-Experts Model in Native BF16},
  author = {{Lucid Computing}},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/Lucid-Computing/NemoFlash},
  note   = {26-page technical paper (paper/nemoflash.pdf) and public proof archive (Discussion \#71)}
}
```

Led by [Lucid Computing](https://lucidcomputing.ai). NemoFlash builds directly on Anthropic's [FlashProve](https://github.com/anthropics/FlashProve) (v0.20.0, `c0b9013`) and targets NVIDIA's [Nemotron 3 Ultra 550B-A55B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16).

| Component | Licence | Notes |
| --- | --- | --- |
| Repository code, patch queue and docs | Apache-2.0 ([LICENSE](LICENSE)) | Includes all 27 patches in `fork/patches/` |
| Upstream FlashProve | Apache-2.0 | With the exceptions listed in upstream's `THIRD_PARTY.md` |
| Nemotron 3 Ultra weights, configs and tokenizer | OpenMDW-1.1 | `configs/` holds unmodified NVIDIA config files ([configs/README.md](configs/README.md)) |
