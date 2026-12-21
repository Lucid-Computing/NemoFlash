---
rfc: 0008
title: Numerics calibration on Ultra activations
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-21
depends-on: [0004]
supersedes: []
milestone: M1
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---

# RFC 0008: Numerics calibration on Ultra activations

## Summary

The bf16 hybrid function departs from a GPU's bf16 in a fixed set of places: floors, clamps, windows, grids and powers of two. Their ranges were fitted to the models upstream had, Maverick and Super. Upstream says plainly that whether those ranges hold a given model "is the converter's formula, and isn't proved" [up: `spec/MIXED.md:52`].

This RFC does four things:
- lists every fitted range that Ultra's run passes through;
- defines a calibration run that measures Ultra's activations against each range: a float32 forward over a fixed corpus on P1, plus the function's own reference on a sample;
- sets decision rules that turn the measurements into one of three outcomes: accept, a per-model data change, or a Lean change routed through RFCs 0005/0006;
- fixes the outputs as versioned data files.

Calibration changes nothing that is proved. It decides how faithfully the proved function tracks the model Ultra's authors trained, and whether the converter accepts Ultra at all.

## Motivation

1. **The converter refuses models it judges unsafe, and the judgement is fitted.**
   - `experts_frame.py` asserts, for each layer's latent and shared gains, that `sizes.max() * reach < power * 2**15 and faint <= usual / 2**12`, else "floor or clamp would change this model" [up: `functions/hybrid/experts_frame.py:65-67`].
   - That check works from weight norms (`lengths()`, the gain, and `reach = 1.01·sqrt(numel)` [up: `functions/hybrid/experts_frame.py:122-125`]), not from activations.
   - The check is skipped for drawn models and for frames marked `unlike` [up: `experts_frame.py:66`].
   - So it can pass a model whose real sums still reach the clamp on some text, or refuse one that would be fine. It needs an activation-side check next to it.
2. **Ultra is wider than what the ranges were fitted on.**
   - Ultra has 256 Mamba heads, 32 a group, against Super's 128 and 16.
   - Its `out_proj` reduces over 16,384 channels against 8,192.
   - Its experts are 5,120 wide over a 2,048 latent, with top-22 of 512 [ours: `configs/nemotron-3-ultra.json`].
   - Longer reductions move sums' magnitudes. More heads a group move B/C row maxima and the group norm's statistics.
3. **Upstream may already have looked at Ultra.**
   - `THIRD_PARTY.md` lists Nemotron 3 Ultra as a source on which "17 constants… may depend", "and so may the bucket of 8 octaves in lean/KL, readable/Protocol, functions/hybrid, reference/bf16_mixed.py, spec/MIXED.md and semantics/bf16_mixed.md" [up: `THIRD_PARTY.md:18`].
   - That is a hint, not a measurement we can cite. We measure.
4. **Several departures are silent.**
   - "Nothing tells of these, or of relu2's ends" [up: `spec/semantics/bf16_mixed.md:48`]. "The step's two clamps aren't reported" [up: `functions/hybrid/FUNCTION.md:52`].
   - A proof never flags a clamped value. Only calibration can say how often they happen.

## Goals / Non-goals

**Goals**
1. Measure every fitted range of §1 on Ultra, per layer, with stated headroom.
2. Decide, by rule, the outcome for each range.
3. Produce the inputs the converter needs (e.g. gain exponents), as reviewed data files.
4. Give RFC 0013 a per-range fidelity baseline, so that pass-rate anomalies can be traced.

**Non-goals**
- Score calibration and pass rates (RFC 0013).
- The writer's store points (RFC 0012, V4).
- Changing any range on our own authority. A changed constant is a Lean change and goes through RFC 0005 or 0006.

## Design

### 1. Inventory of fitted ranges

"Fixed in" says where a change would land:
- **Lean**: a constant of the function, its proofs and the GPU kernels;
- **data**: a per-model input to the converter;
- **public**: a public number in the spec text.

| # | Quantity | Range as specified | Fixed in | Source |
|---|---|---|---|---|
| E1 | Squared sum `h = max(a,0)^2`, floor | "Sums under 2^-13 round toward 0, in steps of 2^-20" | Lean | [up: `functions/hybrid/FUNCTION.md:12`; `spec/MIXED.md:52`] |
| E2 | Same, clamp | "from 2^15 on h stays just under 2^30" | Lean | same |
| E3 | Latent gain power p, shared gain power q | Gains divided by powers of two from 2^-24 to 2^24, squares into scale and lift; exponent `e = min(max(frexp(sizes.max())[1], -24), 24)` unless given | data (`gain_bits_by_layer`) | [up: `functions/hybrid/experts_frame.py:53-70,126-128`; `FUNCTION.md:16,24`] |
| E4 | Router score `s(router sum)` | "0 under -88 and 1 from 18 on", error bands by input | Lean | [up: `FUNCTION.md:8`] |
| E5 | Bonus (`e_score_correction_bias`) | "no bits of a bonus under 2^-133" | Lean | [up: `FUNCTION.md:24`] |
| E6 | Share factor | `1 / (picks' scores + 2^-66)`, rounded down to ≥ 19 bits; share grid `SHARE_GRID = -24` | Lean | [up: `FUNCTION.md:10`; `functions/hybrid/experts_format.py:198`] |
| E7 | Scale of the routed sum | "a scale of 8 bits" (Ultra's `routed_scaling_factor` 5.0) | Lean | [up: `FUNCTION.md:24`; ours: config] |
| M1 | Step `softplus(W n + bias)` | "held between 2^-40 and 2^14.5"; clamps not reported | Lean | [up: `FUNCTION.md:33,52`; `bf16_mixed.md:48`] |
| M2 | Nemotron's least step 0.001 | "isn't kept"; the source must declare `time_step_min = 0.001` | public (dropped) | [up: `FUNCTION.md:52`; `statement/source.py:38`] |
| M3 | Decay | "0 under 2^-30 and 24 from 32 on" | Lean | [up: `FUNCTION.md:34`] |
| M4 | Key window, the 8-octave bucket | "window 2^(-8 b)… 0 from b = 3"; "a key is dropped 16 to 24 octaves of decay back"; `BUCKET = 8, WINDOWS = 3, LEAST = -40` | Lean | [up: `FUNCTION.md:38,52`; `functions/hybrid/scan.cuh:10`] |
| M5 | B, C to a row unit | Least power of two from 2^-133 leaving 128 entries under 2^14 units; "an entry… off by up to 2^-14 of its row's largest" | Lean | [up: `FUNCTION.md:32,52`] |
| M6 | Gate output g | "to a multiple of 2^-29"; "8 bits only from 2^-22 on" | Lean | [up: `FUNCTION.md:39,52`] |
| M7 | Group norm | "epsilon is at least 2^-20"; "a norm's group is that of B and C" | public / Lean | [up: `FUNCTION.md:52`] |
| M8 | Positions | "at most 8,192 positions a slot" | Lean | [up: `FUNCTION.md:52`] |
| A1 | Accumulation lengths | Longest reduction 16,384 (`out_proj`); then shared down 10,240, d_model 8,192 | Lean (`plan/bounds.py` proves "that no rule can wrap") | [up: `plan/bounds.py:3`; ours] |

Ultra's own values against the public ones:
- M7: `norm_eps` 1e-5 ≈ 2^-16.6 ≥ 2^-20, and Ultra has 8 Mamba groups. Its gated norm is per group, which matches "a norm's group is that of B and C".
- M2: Ultra's `time_step_min` is 0.001, as the source reader requires [ours: `configs/nemotron-3-ultra.json`; up: `statement/source.py:38`].
- E7: 5.0 is 1.01 × 2^2.32; whether it fits 8 bits is checked by `pieces(scale, 2)` in the converter [up: `functions/hybrid/experts_frame.py:99`].

### 2. Corpus

A fixed, versioned, licensed set of texts, rendered with Ultra's chat template exactly as upstream renders it (`enable_thinking=False`, RFC 0012 §7):

| Slice | Texts | Length | Purpose |
|---|---|---|---|
| Chat prompts with the writer's replies, 8 languages (en, zh, es, fr, de, ja, ru, ar) | 1,200 | ≤ 1K | The service's typical load |
| Code (Python, C++, Rust, JS, SQL) with replies | 300 | ≤ 1K | Sharp activations in code tokens |
| Math and structured data (LaTeX, JSON, tables) | 100 | ≤ 1K | Outliers in numbers and symbols |
| Long contexts (documents + question) | 300 | 1K–8K | Decay, window and positions (M3, M4, M8) |
| Stress texts: repeated tokens, random token strings, long whitespace, mixed scripts | 100 | 1K–8K | Worst cases for clamps and windows |
| **Total** | **2,000** | ~4–5 M tokens [est] | |

Rules:
- Replies come from RFC 0012's writer at the service's settings. The scored tokens are replies, so they must be in the corpus.
- The corpus manifest lists each text's source, license and SHA-256. It is disjoint from RFC 0013's held-out evaluation set.
- A "dev" tenth is fixed for iterating on tools. Decisions use the whole set.

### 3. Reference forward (float32, P1)

**What runs.** Ultra's own architecture from its pinned Hugging Face code (`modeling_nemotron_h.py` at the pinned revision; RFC 0004), with:
- bf16 weights upcast to float32;
- float32 matmuls, TF32 off;
- the reference Mamba-2 scan (not the fused kernel), with its 0.001 step floor **off**, so the step is measured unclamped;
- hooks at every quantity of §1.

This is the model's meaning at high precision, not the proved function. The proved function is sampled separately (§5).

**How it fits.** Ultra's 1.1 TB of bf16 weights cannot sit in 8 × 141 GB with activations. The run is **layer-major**:
1. Load one block's weights onto the eight cards.
2. Run every corpus token through it in float32.
3. Keep the residual stream on the host: ~4.5 M tokens × 8,192 × 4 B ≈ 150 GB [est].
4. Update the statistics, and move on.

KV and Mamba state per text are recomputed within the block, so no cross-block state persists.

**Cost [est].** Active compute is ≈ 2 × 55e9 × 4.5e6 ≈ 5e17 FLOP. Float32 without tensor cores at ~30% of ~60 TFLOP/s a card, times eight, takes ~8 h. Weight loads add 108 × ~10 GB, which is minutes. We budget **one P1-day**, inside RFC 0003's half P1-week for M1.

**Code.**
- `tools/calibrate/` (new, ours): the driver, the hooks and the statistics, with a unit test on Nano (`configs/nemotron-3-nano.json`) on P3.
- The driver records the git commit, the HF revision, the corpus hash and the torch/CUDA versions in its manifest.

### 4. Statistics

For each layer ℓ and quantity q of §1, over all tokens (and neurons, heads or rows as the quantity has):

1. **A log2 histogram**: one-octave bins from 2^-180 to 2^40, plus counts of exact zeros, negatives where they matter, and non-finite values. These are exact counts.
2. **Extremes**: max and min of |q| with the token that reached them (text id, position), so outliers can be replayed.
3. **Headroom**: `log2(range end / observed extreme)` in octaves, at each end that applies.
4. **Hit counts**: tokens where q is past a range end (a clamp or floor acts).
5. **Mass measures**, where a quantity's effect is a sum rather than a value:
   - E1: the "faint" share, Σ h over sums under the floor ÷ the layer's usual sum. This is the activation-side twin of the converter's `faint <= usual/2**12` [up: `experts_frame.py:62-67`].
   - M4: the share of the scan output carried by keys 16–24+ octaves back. Computed exactly from the unclamped decays as Σ over dropped keys of |C·B x| ÷ Σ over all.
   - M5: the share of a B/C row's norm in entries under 2^-14 of the row's largest.
   - M6: the share of g's entries under 2^-22.
6. **Router agreement**: for each token, whether the top-22 set under E4's sigmoid (evaluated by the function's table, `reference/bf16_mixed.py`) equals the float32 top-22; and the score margin between the 22nd and 23rd pick. "Near ties may go otherwise" [up: `FUNCTION.md:16`]; we count how often.
7. **Gains**: per layer, the exponent the converter would choose (`frexp` of the largest usual sum, E3), and the exponent that would centre the observed activation peak 4 octaves under the clamp.

### 5. Sampled check against the proved function

For 64 texts (8 per language, ≤ 1K) and 8 texts at 8K:
- run `./fp eval` on the converted Ultra member [up: `reference/README.md`, "./fp eval MODEL CONSTRAINTS [PAR] WEIGHTS REQUESTS"];
- compare its logits with the float32 forward's: KL divergence per token, and top-1 agreement.

Upstream's reference has run at full size only on 24 tokens [up: `reference/README.md`, "What has run"], so this is also a test of the reference at Ultra's size. Its run time is recorded. If it is too slow on P2, the sample shrinks to 16 texts and the run is filed as a finding.

The check ties §4's per-range numbers to an end-to-end number. A range with low hit counts but high KL near its hits is a range that matters.

### 6. Decision rules

Applied per range, over all layers. The thresholds are ours. They copy the converter's own margin (2^-12) where one exists.

| Range | Accept | Data change | Lean change (RFC 0005/0006) |
|---|---|---|---|
| E2 clamp | headroom ≥ 2 octaves in every layer, and 0 hits | headroom 0–2 octaves, or hits on stress texts only: choose `gain_bits_by_layer` one or two powers higher for those layers, which stores a smaller gain (§7), and re-measure | hits on non-stress texts after the gain shift, or headroom < 0 with no exponent that clears both E1 and E2 |
| E1 floor | faint share ≤ 2^-12 of usual in every layer | faint share in (2^-12, 2^-10]: shift the gain up, if E2 allows | faint share > 2^-10 after shifts |
| E3 gains | the converter's own choice satisfies E1 and E2 | an override is needed (§7) | — |
| E4/E6 router | top-22 agreement ≥ 99.9% of tokens; every disagreement within the stated error band | — | agreement < 99% |
| M1 step | 0 hits at 2^14.5; hits at 2^-40 only where the step's effect (decay) is < 2^-30 | — | hits that change outputs by > 2^-12 relative |
| M2 least step | report the share of positions where the step < 0.001, and their output effect | — | never: the drop is a documented departure. A large effect is a finding for RFC 0013 |
| M3/M4 window | dropped-key share ≤ 2^-12 at 99.99% of positions, at 1K and 8K | — | over that at either length: a wider bucket or a fourth window (`WINDOWS = 3`) |
| M5 B/C | sub-unit share ≤ 2^-12 per row at 99.99% of rows | — | over that |
| M6 g | share under 2^-22 ≤ 2^-12 | — | over that |
| M7 norm | public epsilon ≥ 2^-20 (holds: 1e-5) | — | — |
| A1 lengths | `plan/bounds.py` passes at Ultra's sizes (run in M1 planning on toys at full width) | — | it fails |
| End-to-end (§5) | median per-token KL ≤ that of Super's hidden-bf16 member, measured the same way in M0 | — | over 2× Super's: open an investigation before any Lean change |

Three rules hold throughout:
- A range in the **Lean** column is never changed in place. The finding opens or amends RFC 0005 (Mamba ranges) or RFC 0006 (expert ranges). Those RFCs carry the proof plan through `lean-bound-change` (`.claude/skills/lean-bound-change/SKILL.md`), and the fork carries the patch (RFC 0002, patch 7).
- **Super is the control.** The whole run of §3–§5 is also done on Super in M0/M1 (~1/4.5 the cost). Super is the model upstream fitted on; its numbers are the bar.
- **No silent tuning.** Every override is in a data file with its reason, and the converter refuses data it was not given.

### 7. Outputs

All under `calibration/ultra/<hf-revision>/` in this repository. Each is small (< 50 MB in all), text or `.npz`, and has no weights:

| File | Content |
|---|---|
| `manifest.json` | Corpus SHA-256 and per-text hashes, HF revision, fork commit, tool versions, hardware record id |
| `histograms.npz` | §4.1, per layer and quantity |
| `summary.json` | Extremes, headroom, hit counts, mass measures and router agreement, per layer and quantity |
| `gain_bits_by_layer.json` | `[[p, q], …]` per MoE layer: the converter's choice and, where §6 overrides it, ours, with a reason per entry |
| `eval-sample.json` | §5's KL and top-1 numbers |
| `verdict.md` | The table of §6, filled, with one line per range: accept / data / Lean (RFC link) |

**How the gains reach the converter.** The converter reads `gain_bits_by_layer` from the model's config when present [up: `functions/hybrid/experts_frame.py:126`]. Upstream uses it for drawn models (`functions/hybrid/drawn.py:22`). The fork's ingest step (RFC 0004) writes the reviewed file's pairs into the converted member's config. `lowered()` then takes each as `given` and asserts it loses no bit [up: `experts_frame.py:68`].

## Soundness, hiding and trust impact

- **Soundness: none.** "The function is defined, and has a witness, for all such words": any gains, any activations [up: `spec/MIXED.md:52`]. A proof is of the rounded function whatever calibration finds. Calibration is about fidelity to the trained model, and about the converter accepting it.
- **Hiding.** Ultra's weights are public, and the gains are functions of public weights. Publishing calibration files reveals nothing the checkpoint does not. Gains stay private words in the spec (RFC 0010), as the language requires beside latent experts [up: `spec/TAKEN.md:42`]. A provider of a private fine-tune must not publish its calibration files, and the runbook says so (RFC 0016).
- **Trust.** The decision thresholds are ours and unproved. They are reviewed like code, and RFC 0013's pass rates are the end-to-end check on them.

## Resource impact

| Item | Cost [est] |
|---|---|
| Reference forward, Ultra | ~1 P1-day (8 GPUs), ~150–300 GB host RAM for the residual stream |
| Same on Super (control) | ~0.25 P1-day |
| `./fp eval` sample | P2, hours to a day, depending on the reference's speed at full size |
| Corpus build | Writer time on P1: 2,000 replies, < 1 h |
| Storage | < 50 MB in the repo; the residual stream (~150 GB) is scratch and deleted |

## Test and acceptance plan

1. **Tool tests.** `tools/calibrate/` on Nano (P3). Hooks match the HF model's outputs bit-for-bit with statistics off. Histograms sum to token counts.
2. **Control.** On Super, the converter's chosen exponents (E3) equal those `run/` used for Super's hidden-bf16 member. Super's headroom and hit counts are recorded as the bar.
3. **Acceptance (M1 exit for RFC 0008, required for M3 by SPEC §9).**
   - Every range in §1 has a filled row in `verdict.md`.
   - No range is in the Lean column, or each that is has an accepted amendment to RFC 0005/0006.
   - The converter accepts Ultra with the reviewed `gain_bits_by_layer.json`.
   - §5's sample meets the end-to-end rule.

## Alternatives considered

| Option | Why not |
|---|---|
| Trust the converter's weight-side check alone | It bounds sums by norms, not by what texts do; it cannot see M1–M6 at all |
| Calibrate on the proved function (`./fp eval`) for the whole corpus | Upstream's reference has run at full size on 24 tokens; 4.5 M tokens is far beyond that. We use it for §5's sample |
| bf16 reference forward | It would hide the very floors (E1) and windows (M4) we measure under bf16's own rounding |
| Widen every clamp pre-emptively | Each is a Lean change on the critical path (M2); widen only on evidence |

## Risks and open questions

1. **Stress texts may hit E2 where real traffic never does.** The rule (§6) moves gains first, and counts stress-only hits separately.
2. **`./fp eval` at full size is unmeasured.** Mitigation: the sample is small, and the run is recorded.
3. **Super-fitted M4 (8-octave bucket).** Ultra's 32 heads a group may change decay spectra. If M4 fails at 8K, 8K keys (M5) slip behind a Lean change. Owner: RFC 0005.
4. **Open.** The source requires `time_step_min = 0.001` and the function drops it (M2). Does the GPU writer apply it? RFC 0012's V4 dumps settle this. If it does, M2's effect is also a writer-versus-prover gap in RFC 0013.
5. **Open.** Do upstream's Super gain exponents come from `frexp` alone, or were some given? The control (test 2) settles it.

## Implementation status

Written; the torch forward run on CPU at toy size (below).
- Converter: series 7, `[rfc0008 1/1]` in `fork/patches/`: `run/setup.py --gains FILE` reads `{"gain_bits_by_layer": [[p, q], ...], "reasons": [...]}`, one entry per MoE block, and maps it onto upstream's per-layer list (`functions/hybrid/gains.py`). Its checks are unit-tested in isolation by `tests/ultra_gains.py` [ours], and on 2026-12-20 it ended ok on the whole queue, on CPU as an unprivileged account [ours: the queue's `NEMOFLASH.md`, open items; no RFC 0016 manifest]; no conversion has run.
- Tools: `tools/calibrate/` holds §1's ranges with their citations, mergeable statistics, §6's rules and §7's files [ours: `tests/test_calibrate.py`]. It writes `gains.json` in exactly the form `--gains` takes, which the fork's `gains.py` reads for Ultra's 108 blocks as 60 layer entries, 48 of them MoE [ours]. The float32 torch driver has run, on CPU, at toy size; no range has been measured:
  - `python3 -m tools.calibrate parity --upstream PIN` builds a tiny random NemotronH in Ultra's form with transformers' own `NemotronHForCausalLM`: 9 blocks of all three kinds, 4 Mamba heads a group, latent MoE with top 3 of 8 and a shared expert, GQA. `save_pretrained` writes it under the released tensor names, and `forward.py`'s `Driver` and transformers each run it in float32 [ours, 2026-12-21; a 4-core CPU container; the writer venv of `run/writer.txt`: torch 2.13.0, transformers 5.19.0].
  - With transformers' 0.001 step floor switched off (forward.py leaves it off by design, §3), each block's contribution agrees to within 2.1e-6 of its largest value, the logits to 9.8e-7, and all 61 argmax tokens agree (seed 0, texts of 21 and 40 tokens): `parity: PASSED`, exit code 0. Seed 7 with texts of 64 and 9 tokens passes too, at 2.0e-6.
  - With the floor left on, 5 of 1,952 steps fall under 0.001. The outputs then differ by 1.1e-4 to 5.8e-4 relative and the run fails, exit code 1. So the comparison sees a change that small, and the floor's effect on outputs is of that order in the toy.
  - Test plan 1's other half holds on the toy: each of the 37 always-fed hooks' histograms sums to exactly the number of values the sizes and token counts give (50,449 at seed 0), none non-finite [ours, same runs].
  - Test plan 1 itself has not run: Nano's real weights on P3, bit for bit.
- Found while implementing:
  - §6 E2 had the direction wrong (fixed above): the converter's clamp check is `sizes·reach < 2^e·2^15` [up: `functions/hybrid/experts_frame.py:66`], so relieving it needs a higher exponent.
  - §7's pairs are per MoE block, but upstream indexes `gain_bits_by_layer` by frame layer [up: `functions/hybrid/experts_frame.py:126`; `functions/hybrid/frame.py:105`]: 60 entries for Ultra, not 48. `gains.py` maps one to the other.
  - §6 has no rule for E5, E7, M8, or E1 when a shift leaves the faint share in (2^-12, 2^-10]; the tool calls these "review".
  - Nano has no `moe_latent_size`, so its E3 is partly unmeasured.

## References

- [docs/SPEC.md](../docs/SPEC.md) §5.3, §6.4, §9
- [docs/research/02-flashprove-system-map.md](../docs/research/02-flashprove-system-map.md), [docs/research/03-limits-and-gaps.md](../docs/research/03-limits-and-gaps.md)
- [RFC 0004](0004-checkpoint-ingestion-and-source-text.md), [RFC 0005](0005-mamba2-wide-heads.md), [RFC 0006](0006-latent-moe-at-ultra-widths.md), [RFC 0010](0010-ultra-specs-and-keys.md), [RFC 0012](0012-serving-with-vllm.md), [RFC 0013](0013-score-calibration-and-adversarial-evaluation.md)
- `upstream:functions/hybrid/FUNCTION.md:5-52`, `upstream:functions/hybrid/experts_frame.py:53-70,99,122-128`, `upstream:functions/hybrid/scan.cuh:10`, `upstream:functions/hybrid/experts_format.py:198`, `upstream:spec/MIXED.md:52`, `upstream:spec/semantics/bf16_mixed.md:48`, `upstream:THIRD_PARTY.md:18`, `upstream:plan/bounds.py:3`, `upstream:statement/source.py:38`, `upstream:reference/README.md`
