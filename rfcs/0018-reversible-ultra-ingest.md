---
rfc: 0018
title: Ingest a reversible representation of Ultra experts
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-22
updated: 2026-12-26
depends-on: [0004, 0008, 0010, 0011]
supersedes: []
milestone: M3
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0018: Ingest a reversible representation of Ultra experts

## Summary

[ours] Add a separate, opt-in input step before native BF16 conversion. It checks every original file, rescales selected squared-ReLU neurons and pins the resulting checkpoint under a new digest. The stock converter still decides whether to accept it. This draft leaves the project success criteria in [SPEC](../docs/SPEC.md) unchanged.

## Motivation

[up] A latent gain must preserve the norm, leave room for the largest sum and limit the contribution from faint lines. See `upstream:functions/hybrid/experts_frame.py:53–68`. The last two conditions can demand incompatible powers of two. See also [RFC 0008, section 6](0008-numerics-calibration.md).

[measured] The pinned BF16 checkpoint fails the native control in three early expert blocks. The previous CPU experiment recorded the shift schedules and rechecked the default converter on those blocks (job 12249, `report/block-{1,3,5}.json`). These are component measurements. The table uses checkpoint block numbers starting at zero.

| Block | Frame layer | Original exponent | Target exponent | Selected neuron pairs |
|---|---|---|---|---|
| 1 | 0 | -7 | -23 | 7,570 |
| 3 | 1 | -4 | -20 | 72,094 |
| 5 | 2 | -3 | -11 | 256,504 |

[measured] The same reports give the smallest exponent that fits the clamp. At that exponent the faint-line total already exceeds its limit. A smaller power fails the clamp. A larger power can only add nonnegative terms to the faint total while its limit stays fixed [up, `upstream:functions/hybrid/experts_frame.py:61–67`]. Therefore supplying a different single gain for each layer cannot fix these blocks.

| Block | Lowest clamp-safe exponent | Faint total there | Maximum allowed |
|---|---|---|---|
| 1 | -10 | 1.23617e-16 | 1.91977e-27 |
| 3 | -7 | 5.60334e-14 | 1.16927e-24 |
| 5 | -6 | 1.56427e-12 | 5.25936e-15 |

[measured] The all-layer component run (job 12344, `rounding/gates/summary.json`) measured weights across 108 checkpoint blocks and passed all 96 gain checks with the three schedules. Its scope excluded a full frame write. These two experiments do not establish numerical fidelity on a corpus.

## Goals / Non-goals

[ours] The operator must be able to reproduce the derived checkpoint from the [release pins](../configs/ultra-checkpoint.sha256) and recover all bytes of the originals. The target is a native proof on an accurately identified derived member. This does not certify equal floating-point activations or equal replies on arbitrary texts. Corpus calibration remains an independent task under RFC 0008.

## Design

[hf] The input is [the Ultra BF16 release at the pinned revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498). Its `config.json` specifies `relu2`. [ours] Require the exact 232-file roster and full SHA-256 verification. Check both the normalized architecture and the absence of supplied gains or partial model settings. First reproduce each original converter refusal. An unexpected pass or a different refusal stops the derivation.

[ours] For a row `U` and its paired column `D`, replace them with `2^q U` and `2^(-2q) D`. For a positive usual sum `s`, use `q = min(0, 4 floor((target - frexp(s).exponent) / 4))`. For zero use `q = 0`. Positive scaling commutes with ReLU and squaring doubles its exponent. In real arithmetic the factors cancel. For the stored BF16 words require exact representability, equality on inversion, and the original SHA-256 of every restored shard including the header.

[ours] Each `block-N-shifts.npy` has columns for expert, neuron and signed exponent in little-endian 16-bit integers. `run/ultra_ingest.py` pins all three tables. Write 15 whole new shards. Link the remaining 217 files to the read-only originals. Keep the original mount at the same path. `run/ultra_ingest.py fill` refuses a partial output without the final `identity.json`. The setup of RFC 0019 doesn't read that file: it checks the derived files' own digests.

| Identity | SHA-256 |
|---|---|
| [ours] Source list including its original comments | `ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8` |
| [ours] Derived list, sorted by filename and written in sha256sum format | `d3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847` |
| [ours] Separate `run/ultra-1k-8.par` with eight whole 1K slots | `dce2de178bc575cc409f7b1096bf8df9f880b708a1944e137b75835d5c437943` |

[measured] The prediction for the derived list combines the 15 replacement digests from job 12249 (`report/roundtrip.json`) with 217 unchanged entries from the original pin. Each edited file has a recorded inverse matching its release digest. The sum of the 15 file sizes is 74,790,087,896 bytes.

[ours] `fill` verifies the derived pins again in a separate process. Its source label identifies the required release. The evidence that the actual input matched that release comes from `derive` and the independent checks. It obtains the conversion settings from the planner's prefix, applies the normal token permutation and invokes `Filler.fill()` on a fresh output. It includes both ends and the default stand-in safeguard. This reproduces the conversion portion of `upstream:run/setup.py:301–325` [up]. The temporary layout must agree with the actual emitted headers before any key is used. A real setup must independently pin the derived files and run its own normal checks.

## Soundness, hiding and trust impact

[ours] **The member identity changes.** No proof predicate, verifier, scoring rule, protocol algorithm or Lean theorem changes in this series. The eight-slot parameter file specifies a distinct key, so rerun the text checks, plan, index commitments and seals, Lean keep, lowering and independent client checks. New weights and a safeguard require fresh native commitments. Neither a SHA-256 receipt nor a proof about this member alone establishes its descent from NVIDIA's bytes. A verifier that wants that association needs independent reproduction or the evidence described in RFC 0011.

[ours] This step runs before provider setup. It makes no hiding claim. Keep all intermediate files, checksums and operator records private. The conversion metadata named `weights/private.json` is a layout descriptor. Never copy a provider's `SITE/private`.

## Resource impact

[est] One complete original occupies 1,121,078,233,729 bytes. The 15 new payload files add about 69.65 GiB. One complete set of transposed expert matrices alone takes `48 × 512 × 2 × 5120 × 2048 × 2 = 1,030,792,151,040` bytes. The forecast for all conversion binaries is 1,040,442,245,072 bytes, plus text and path-dependent layout data. On a 2,688 GiB CPU allocation this leaves about 605 GiB for work buffers and other costs. Do not copy the other shards. This estimate excludes the provider's trees, keys, software and GPU work.

[measured] The CPU run below used no GPUs. The timings cover input processing. The first proof's times and size are under Implementation status.

## Test and acceptance plan

[ours] In a fresh, reviewed fork checkout with the original mount read-only, run the following under Linux with Python 3.12, PyTorch 2.9.1, tokenizers 0.22.2 and NumPy 2.3.5. Use fresh destinations and ordinary unprivileged user permissions.

```sh
python3 -I -B tests/ultra_ingest.py -v
python3 -I -B -u run/ultra_ingest.py derive "$ORIGINAL" "$PINS" "$DERIVED"
python3 -I -B -u run/ultra_ingest.py fill "$DERIVED" "$FRAME"
(cd "$FRAME" && sha256sum --quiet -c converted.sha256)
```

[ours] Go on only after `derive` and `fill` end with exit code 0. Both write their list under its final name line by line, so a run that broke off leaves a shorter list, and `sha256sum -c` passes on it. An ordinary `run/setup.py --pinned` checks only the files that a list names, so it accepts an unfinished `derived.sha256`. So compare the SHA-256 of `derived.sha256` with the table above first. Keep the folder with the lists closed to other writers while `derive` runs, because it reads the source list more than once.

[ours] The output inventory only detects changes since it was created. It is not an independent reference. All original and derived digests must match the input pins. Require 336,168 changed pairs and 1,376,944,128 changed words. Compare the 15 revised files independently by integer BF16 arithmetic and all 96 transposed expert stacks by their raw words, with the length tables. Check every up row against its same-neuron down column using the independent +q and −2q exponent rules. Require both independent checks to pass alongside conversion. Check the 60-layer frame, 108 blocks, both ends and guard. Preserve the output inventory. A conversion pass does not complete the end-to-end rung in RFC 0014.

[ours] The subsequent native path must check the precise named inputs and real generated headers, use a freshly kept key and a separately verified commitment, and bind the one request to its proof. Report proof verification, score and client verdict separately.

## Alternatives considered

[ours] One layer-wide gain cannot fix incompatible bounds. Editing the converter threshold would change the acceptance rule. A different arithmetic range requires the independent review described by RFCs 0005 and 0006. This proposal instead changes and identifies the input data.

## Risks and open questions

1. [ours] The model owner must decide whether to adopt a derived member for a release. Retain the original pin and disclose the distinction in all measurements.
2. [ours] The operator must compare the provisional layout against the real planned headers and check the whole native frame before using a site.
3. [ours] The verifier operator must establish the exact member-to-commitment association, including a separate release or independent reconstruction decision.

## Implementation status

[ours] The draft is in series 12, patch 0026. [measured] Job 14098 on a Linux x86-64 CPU allocation passed the first five pinned shard checks, the native guard layout and the 31,006,720-word round trip for block 1 (`natprefix-14098/first5.log`). That component test covered one block.

[measured] Full run `20261222T084017Z-P2-natconvert-2-job-14102` on fork `8910397ad2566173c7a865a3eed2a2d7f176113d` finished in 4,807.5 s on a 128-CPU, 2,688 GiB allocation. The private run log is `out-mi355x-02/logs/20261222T084017Z-P2-natconvert-2-job-14102.log`. Timings below are wall seconds for individual commands from `natconvert-14102/*.time`. They exclude the wrapper and preflight.

| Stage | Seconds | Evidence under `natconvert-14102/` |
|---|---:|---|
| Prepare the source files, including 220 network transfers | 2,312.20 | `transfer.json`, `verified.jsonl` |
| Check all source pins, derive 15 shards, reverse and recheck | 372.55 | `derived/identity.json` |
| Compare the changed BF16 words and unmodified bytes in all 15 shards independently | 19.04 | `words.json` |
| Check all derived pins, run the unmodified filler and hash the output | 1,866.28 | `fill.log`, `conversion.json`, `converted.sha256` |
| Verify the derived pins, routed stacks and length tables independently | 221.66 | `stacks.log`, `stacks/summary.json` |

[measured] All 232 files matched the original pins. The predicted derived list matched the actual list. The total changed was 336,168 neuron pairs and 1,376,944,128 BF16 words. Filling took 1,674.70 s within the fourth stage. The 60-layer frame includes 108 blocks, both ends and a stand-in safeguard. The 714 binary files took 1,040,442,245,072 bytes, excluding the path-dependent layout and text files. The independent stack check matched all 49,152 routed matrices across 48 blocks, or 515,396,075,520 BF16 words. It ended with `PASS`.

[ours] The run retained hashes and measurement records. The large files were in temporary job memory. This measured a full conversion using the planner prefix. A serving site still needs its own pinned setup with the actual programs. By itself this run does not establish logit equivalence, a calibration corpus pass, a model commitment or an inference proof. The next section records what came after it.

### The first proof and the comparison with the release

[measured] The derived member has one native proof, made on 2026-12-24 with fork commit `23533063368f5e9a627ba44c50f2dce65a63660d`. Its tree `2c5cfee58cfa3f1f63b626e98c81454be6913895` is what the 27 patches give on the upstream pin. Job 21101 proved the request on eight H200 cards and job 21384 verified it on 64 CPU threads of another machine (`results-21101-21384/result.md` in the run records). The verdict was "PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)".

| Quantity | Value |
|---|---|
| Request | 30 prompt tokens, 1 reply token; one real request and 7 fillers in 8 slots of 1,024 |
| Score G | 0 |
| Proof | 18,435,474 bytes |
| Write the reply to be proved, whole command | 118.569 s |
| Prove, whole command | 200.673 s |
| Verify, whole command | 25.648 s |
| The same request without a proof, whole command | 120.632 s |
| Reply and proof together | 319.242 s, 2.65 times the request without a proof |
| Setup, once per site and key | 13,820.782 s |

[measured] A third machine derived the verifier key from the three source texts and the prover's index seals (job 19762), byte for byte the same key. It then checked the proof with Lean and refused a changed reply and a changed proof (job 21949). Its build of the fast verifier was in part unproved. [ours] No check has been made outside the project's own machines.

[measured] Job 21101 itself ended with exit code 1. The proof was made and handed over by then, but the container took more than 45 s to shut down. The card test ran afterwards in job 21950 and passed (`cards-after-21950.log` in the run records).

[measured] Job 19762 ran `run/index.py` with `--kept --hiding` and ended with exit 0. Its log says `Completeness and hiding are checked for: the key`, for the verifier key of this proof. [ours] This key has eight slots. It is not the 112-slot key that SPEC calls `ultra-bf16`, though the run records of the eight-slot key also carry that name, and SPEC's S1 (at least 30 replies in one batch) doesn't fit it. The check covers the key's plan. [up] The theorem for the proved verifier is claimed only for the keys and builds that `proved/README.md` lists (`upstream:guide/known-limits.md:15`). [ours] This key isn't listed. The check says nothing about the GPU prover's code, the operator's records or the stand-in safeguard.

[measured] Two comparisons of the release with the derived member found no difference:

| Arithmetic | Prompts | Next-token scores | Differences | Evidence |
|---|---:|---:|---:|---|
| BF16 products with FP32 between blocks, in a separate PyTorch evaluator | 4,097 | 537,001,984 | 0, bit for bit | job 17935, `full.jsonl` |
| FlashProve's, in its Python reference | 1, the proved one | 131,072 | 0 | job 12344, `rounding/replay/summary.json` |

[measured] Of the 4,097 prompts, 4,096 are short synthetic questions from 12 templates, and all of them together have only 20 distinct top tokens. In FlashProve's arithmetic the release ran with the gain that the converter refuses. There 1,385,209 of 3,379,200 squared values inside block 1 differ, all under the rounding floor, and none after the next rounding. The next-token scores are equal on all 4,097 prompts in the PyTorch evaluator, and on the one prompt run in FlashProve's arithmetic. [ours] That proves nothing about other texts, and it is not RFC 0008's corpus calibration.

## Recording one derived request

[ours] For this member, use the `checkpoint` directory and its sibling `derived.sha256` from the same derivation. Supply the latter to setup with `--pinned`. Begin each of the six run manifests with `--weights converted`, and those of setup and prove with `--heavy --secret-log` too. Use `--rescaled-ultra` on each `tools/time_stage.py` call and on `tools/one_request.py report`. Omit it on `inputs`, which records the same verifier input snapshot for either member.

[ours] Capture checks both file lists before and after setup. The report checks both recorded digests for setup, and the model label at each of the six stages. Capture refuses a site that already exists, because setup keeps weights that a site already has, whichever checkpoint they came from. The report can only see that setup's manifest resumes no other run. The default continues to require the release. Checking lists alone says nothing about the bytes read by the prover. Setup must still check the files, and the client needs independent commitments for the derived weights and a kept verifier key.

## References

- [ours] [RFC 0008](0008-numerics-calibration.md) and [RFC 0011](0011-lean-keep-listing-and-trust.md).
- [up] [Native expert conversion at the pin](https://github.com/anthropics/FlashProve/blob/c0b901329435f3060a9b98720529ef1d5575ae69/functions/hybrid/experts_frame.py#L53-L68).
