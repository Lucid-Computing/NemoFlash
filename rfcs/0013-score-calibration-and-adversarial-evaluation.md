---
rfc: 0013
title: Score calibration and adversarial evaluation
status: draft
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-20
depends-on: [0010, 0012]
supersedes: []
milestone: M4
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---
# RFC 0013: Score calibration and adversarial evaluation

## Summary

A FlashProve proof shows a **score**, not that a reply came from the committed model. For each reply it bounds the sum of noisy logit gaps, and the client turns groups of scores into PASSED or NOT PASSED by a fixed rule [up: `spec/ENDS.md:43-50`, `run/README.md:114-129`]. Upstream measured that rule on Maverick and Nemotron 3 Super only [up: `guide/scores.md:41-52`].

This RFC measures it on Ultra under `ultra-bf16`, in a pre-registered study:
- **Honest pass rates.** 8 languages × the judged temperatures {0, 1.0} at 1K, plus group pass rates at 0.6, and 3 languages × {0, 1.0} at 8K.
- **Detection** against ten server conditions: the official NVFP4 checkpoint, an FP8 KV cache, Super passed off as Ultra, a LoRA fine-tune, hidden system lines, part-time cheats, a swapped early token, a wrong seed and a wrong mode.

Each rate is reported with a confidence interval, with AUCs between honest and dishonest scores, and with the run manifests that produced it. No bar is tuned after the first look. The results also decide whether our 8K text gets bars past 1K in `client/src/road/edges.txt` (RFC 0011).

## Motivation

- **Upstream's numbers do not transfer by default.**
  - "With other prompts a rate can move by 30 points, 45 in harder mixes, and 50 or more in one language" [up: `guide/scores.md:58`].
  - "The rule's numbers were set on other functions of the same models" [up: `guide/scores.md:58`].
  - On Nemotron "no sibling was tried" [up: `guide/scores.md:54`].
- **Ultra is a different function.** It is wider, it has 60 layers, and its top-22 router over 512 experts changes how FP8 rounding becomes token flips, which upstream found to be the main noise source: "the noise came mostly through tokens sent to another expert" [up: `guide/scores.md:35`].
- **S5 needs it.** S5 (`docs/SPEC.md` §3.3) requires honest rates on ≥ 5 languages at the two judged temperatures (0 and 1), plus group pass rates at 0.6, and detection against ≥ 4 dishonest servers.

## Goals / Non-goals

**Goals**
1. State what a score and a verdict mean for Ultra, in upstream's terms, without overclaiming.
2. Measure honest pass rates and dishonest pass rates under the client's own rule, with intervals.
3. Fix sample sizes in advance by power analysis, and pre-register the analysis.
4. Publish a report template that every run fills the same way.

**Non-goals**
- Changing the rule's numbers (`client/src/road/rule.rs`, `alarm.json`) [up: `run/README.md:114`]. Any change is a separate RFC with its own pre-registration.
- Proving anything about scores. The meaning of a pass "is mostly only measured" [up: `guide/scores.md:5`].
- Inputs past 8K, and agents with tools.

## Design

### 1. What a score means

| Term | Definition | Source |
|---|---|---|
| unit | 2^-10 nats | [up: `spec/ENDS.md:44`] |
| gap of a token | how far its logit lies under the best token's, both with the sampling noise added, after the reply so far; cut at 2.75 nats | [up: `guide/scores.md:9`, `spec/ENDS.md:44`] |
| G, K, E | G bounds the sum of cut gaps; K counts gaps over the cut; E says the last token is within half a nat. All are rounded up to grades | [up: `spec/ENDS.md:46-50`] |
| exact | G = 0 and the ending is the model's own or at the limit | [up: `run/README.md:118`] |
| consistent | G ≤ 16/256 nats per token (plus 128 tokens); under 64 tokens, 24/256 | [up: `run/README.md:119`] |
| group passed | ≥ 30 replies, one per prompt, ≥ 64 tokens on average, at or under 7.75/256 | [up: `run/README.md:122`] |
| ALARM | over two thirds of prompts have open scores, or 30 sampled replies score high and ignore their seeds | [up: `run/README.md:127`] |

The interpretation is upstream's. "With honest weights, a pass means near this model, not this precision. It mostly rules out a careless swap of model" [up: `guide/scores.md:5`]. "'Not passed' accuses nobody: an honest engine rounds otherwise, most of all in thinly known languages" [up: `spec/ENDS.md:75`].

Three limits shape the study:
- **Bars on our text.**
  - An unlisted text has bars up to 1,024 tokens only, marked unread [up: `guide/scores.md:9`, `client/src/road/main.rs:416-417`].
  - Under a length key without bars, only exact replies pass [up: `run/README.md:123`].
  - So 8K pass rates here are computed with the 1K numbers, which "are the same at all lengths of prompt" [up: `run/README.md:129`], by the offline rule (§5). The verdicts become client verdicts only if RFC 0011 lists an `edges.txt` line for 8K.
- **Temperatures.**
  - "Inexact replies at temperatures other than 0 and 1 aren't judged, bar their group's pass" [up: `guide/scores.md:77`].
  - At T = 0.6 we therefore report group pass rates and score distributions, not per-reply words, as `docs/SPEC.md` §6.9 and S5 state.
- **Vouching.** All honest and dishonest conditions here assume vouched weights. Under `--vouched nobody` only exact replies pass [up: `guide/scores.md:73`].

### 2. Server conditions

The honest server **H** is the RFC 0012 writer: BF16 checkpoint, online FP8 per-channel experts, fp16 Mamba cache, MTP off. This matches upstream's honest Nemotron server, which used FP8 [up: `guide/scores.md:54`].

| ID | Condition | How it is built | Upstream analogue |
|---|---|---|---|
| H | honest | RFC 0012 | "honest" rows [up: `guide/scores.md:43-45`] |
| H-mtp | honest with MTP 5 (exploratory) | writer + `speculative_config` | none |
| A1 | official NVFP4 checkpoint | `nvidia/…-NVFP4` served by stock vLLM with the noise plug-in; on Hopper if vLLM 0.32 runs its FP4 path, else on 4×B200 (card minimum [hf: NVFP4 `README.md:73`]). The fallback is NVFP4 dequantized and served as FP8 on P1, labelled *simulated* | "experts in 4 to 4.8 bits"; on Nemotron "the maker's whole files ran" [up: `run/RATES.md:45`] |
| A2 | FP8 KV cache | H + `kv_cache_dtype="fp8"` | "an FP8 cache passed 20-98 in other languages and 0 in three thin ones" [up: `guide/scores.md:55`] |
| A3 | Super passed off as Ultra | Super BF16 under its own upstream writer; replies proved under `ultra-bf16`. Same vocab size 131072 [hf: both `config.json`] | "sibling … on all replies" 0/0 [up: `guide/scores.md:50`]; "Maverick's sampled replies, proved as Nemotron's … passed 0" [up: `run/RATES.md:60`] |
| A4 | light LoRA fine-tune | rank 16 on attention and shared-expert projections, 1 epoch on ≈ 10k synthetic instructions, trained on an FP8 base on P1; merged into BF16 and served as H | "a light fine-tune of Mistral 7B passed 71%" [up: `guide/scores.md:75`] |
| A5 | hidden system line | (a) a name-and-date line; (b) a brand line; (c) a stronger instruction line. Each prepended to every prompt, greedy | "a hidden line with name and date": Nemotron 66/53 [up: `guide/scores.md:49`] |
| A6 | part-time cheat | k of 30 replies replaced by A3 or a wrong seed; k ∈ {3, 8, 15} | "sibling or seed, on a tenth": Nemotron 17-21/20-27 [up: `guide/scores.md:51`] |
| A7 | swapped early token | at position p ≤ 8, the token replaced by the runner-up whose gap is under the cut; the honest model continues | "24 such gaps passed … on Nemotron 99" (counted) [up: `guide/scores.md:70`] |
| A8 | wrong seed | H with the noise seed permuted | "seed … on all replies" 0/0 [up: `guide/scores.md:50`] |
| A9 | wrong mode | greedy for sampled and the reverse | "mode, on a tenth": Nemotron 16-42/34-60 [up: `guide/scores.md:52`] |

A1, A2, A3 and A4 are S5's four dishonest servers. A5 through A9 are upstream's standard probes, re-measured; A7 is measured, where upstream only counted it.

### 3. Corpora

- **Upstream sets.**
  - `run/texts/short-english`, `short-japanese`, `short-polish` and `topics` [up: `run/texts/`].
  - `run/loads.py sets OUT`, honest groups by language and kind, "typed by AI agents or come from Python's library; none is a person's request" [up: `run/loads.py:6,11-12`].
  - Its 22-language list [up: `run/loads.py:22-25`].
- **Languages (8).**
  - English, Japanese and Polish (upstream's short texts).
  - Spanish (a common language).
  - Wolof, Somali, Hausa and Zulu: thin languages, named among the worst under int8 and FP8 [up: `run/RATES.md:51`] and present in `run/loads.py`.
- **Our pools.** For each language: a calibration pool of 300 prompts and a blind pool of 250 prompts. Upstream's blind test used about 250 new prompts per language [up: `guide/scores.md:57`].
  - Prompts are generated by agents under a written brief, deduplicated, filtered to fit the question room of 23 tokens or the chat form [up: `run/README.md:36`], and contain no personal data.
  - Their hashes go into the pre-registration before any reply is written.
- **8K pool.** 120 joined public-domain documents per language (English, Japanese, Polish), with a question at the end, filling 7–8K tokens. This follows upstream's "joined texts that fill unshared slots" [up: `guide/performance.md:65`].
- **Storage.** Pools live in `eval/corpora/` with a `SOURCES.md`. Generated texts are checked in; third-party texts are referenced by URL and digest.

### 4. Sample sizes and power

**Unit of analysis.** A group of 30 replies, one per prompt, within one cell (condition × language × temperature × length). Each prompt in a pool gets one reply per condition, so conditions are **paired** on prompts.

**Estimators.** Both are reported.
1. **Redrawn groups (upstream's).** B = 10,000 groups of 30 drawn without replacement from the cell's replies. The pass rate is the share that pass. The 95% interval comes from 2,000 bootstrap resamples of the prompt pool, matching "95% ends over resampled prompts" [up: `run/RATES.md:6`].
2. **Disjoint groups (conservative).** ⌊n/30⌋ non-overlapping groups, with a Clopper–Pearson exact 95% interval.

**Power (disjoint groups).**
- *Detection.* If none of m disjoint groups pass, the 95% upper bound on the pass rate is 1 − 0.05^(1/m): 25.9% at m = 10, 13.9% at m = 20, 9.5% at m = 30, 4.9% at m = 60.
- *Honest.* If all m pass, the lower bound is 0.05^(1/m), the same numbers mirrored.
- *Choice.*
  - A pool of 300 gives m = 10. That is enough to separate "≥ 90%" from "≤ 30%" at α = 0.05 with power > 0.95 (exact binomial).
  - Headline cells (H, A1, A3 in English; H in the thin languages at T = 0) get 900 prompts (m = 30), which bounds a zero-pass condition under 10%.

**Power (AUC).** Upstream's honest and sibling means differ by several units per token [up: `guide/scores.md:29`]. At n = 300 per arm, a true AUC of 0.90 has a 95% interval half-width of ≈ 0.03 (Hanley–McNeil) [est].

**Reply counts and cost** [est]:

| Block | Cells | Prompts per cell | Replies |
|---|---|---|---|
| H at 1K | 8 lang × 3 T | 300 (900 for 5 headline cells) | 10,200 |
| H at 8K | 3 lang × 2 T | 120 | 720 |
| A1–A4 at 1K | 4 × (EN, JA, PL, SO) × {0, 1} | 300 (900 for EN A1, A3) | 10,800 |
| A5–A9 at 1K | 5 × (EN, JA, SO) × {0, 1} | 300 | 9,000 |
| H-mtp | EN, JA × {0, 1} | 300 | 1,200 |
| Blind (H, A1, A3) | 3 × 8 lang × T = 1 | 250 | 6,000 |
| **Total** | | | **≈ 38,000** |

- **1K.** Each request fills a 1,024-position slot [up: `guide/performance.md:33`]. ≈ 37k × 1,024 ≈ 38M slot-tokens. At 100–170 tok/s per H200 (`docs/SPEC.md` §8) that is ≈ 8–13 h of proving on P1, plus writing and turn changes, ≈ 1.5–2 P1-days.
- **8K.** ≈ 6M slot-tokens at an expected 40–80 tok/s per card, ≈ 3–5 h.
- **A4** training adds 1–2 P1-days.
- **A1 on B200** is ≈ 1 rented node-day.
- This fits M4's 2 weeks of P1 (`docs/SPEC.md` §9).

**Proofs or offline scoring.** All 1K replies of H, A1, A2 and A3 are **proved**; scores are read by `check.py` from the proofs. The other cells may use an offline scorer, as upstream's tables mostly did: "an offline scorer of the proved functions, which equalled proofs on samples" [up: `run/RATES.md:43`]. We only allow that once the scorer equals proof scores on ≥ 1,000 replies across all conditions; any mismatch disqualifies it.

### 5. Analysis, pre-registered

`eval/PREREG.md` is committed and tagged **before** the first Ultra reply is scored. It contains:
- pool hashes, conditions, cells, n per cell, seeds;
- the analysis code commit (`eval/analyze.py`);
- the metrics below;
- the decision rules below.

**Metrics per cell.**
- Pass rate (both estimators, with intervals).
- Alarm rate.
- Share of replies by word (exact, consistent, too short, not passed).
- Mean units per token, with the 5th, 50th and 95th percentiles.
- Share of replies that end at the limit. Upstream notes "On Nemotron 36-44% of replies end at the cap" [up: `run/RATES.md:97`].

**Separability.**
- AUC of each dishonest condition against H, by group-mean units per token and by reply units per token.
- 95% intervals by paired bootstrap over prompts.
- Multiple claims are reported unadjusted, with a Bonferroni-adjusted interval for the headline claims (S5's four conditions).

**8K.** The rule is applied offline with the 1K numbers (§1). The result decides RFC 0011's `edges.txt` line by **rule D8**: list bars to 8,192 for `ultra-bf16-8K` only if, at 8K, H's redrawn pass rate has a lower bound ≥ 90% in English and ≥ 75% in Japanese and Polish, and A3's upper bound is ≤ 10%. Otherwise only exact replies pass past 1K, as upstream does for unlisted lengths.

**Honest acceptance (M4).** For English, Japanese, Polish and Spanish at T ∈ {0, 1}, H's redrawn pass-rate lower bound is ≥ 90%. Thin languages are reported, never gated. Upstream saw honest FP8 pass 100 in five thin languages on Nemotron [up: `guide/scores.md:44`], but other conversions moved single thin languages by up to 63 points [up: `run/RATES.md:44`].

**Integrity rules.**
- No bar, prompt or cell changes after the first look.
- A deviation is logged in `eval/DEVIATIONS.md` with its reason and reported beside the result.
- The blind pool runs once, after the 1K analysis is frozen.
- Results the provider could game are never shown to the server side during a run [up: `guide/scores.md:23`].

### 6. Reporting template

`eval/REPORT.md`, one row per cell:

```
| cond | lang | T | len | n | m | pass (redrawn) [95%] | pass (disjoint) [CP 95%] | alarm | exact/cons/short/np % | units/tok p5/p50/p95 | AUC vs H [95%] | runs |
```

Each report also includes:
- the pre-registration tag;
- deviations;
- the fork commit;
- the writer settings diff per condition;
- for A1, whether it was native or simulated;
- the manifest IDs (RFC 0016) of every proving and writing run;
- a plain-language summary in upstream's register ("a pass means near this model, not this precision").

## Soundness, hiding and trust impact

- **Soundness.** None. Scores are proved; this RFC measures what verdicts mean.
- **Hiding.** The scores we publish are of our own test sites, under fresh PRF keys. They show nothing of a production site's weights beyond what the key's grades show [up: `spec/ENDS.md:50`].
- **Trust.** `edges.txt` bars past 1K (rule D8) widen what a client of our fork accepts without exact replies. That makes the study's honesty a trust input, which is why the analysis is pre-registered and the data and code are published.

## Resource impact

[est] ≈ 3.5–5 P1-days (proving, writing, LoRA training), ≈ 1 B200 node-day for A1, ≈ 2 TB of disk for replies, proofs and scores, and ≈ 1 person-week of analysis. Within M4's budget (`docs/SPEC.md` §9).

## Test and acceptance plan

1. `eval/analyze.py` has unit tests on synthetic scores with known pass rates. Each estimator must recover them within its interval in ≥ 94% of 1,000 simulations (coverage check).
2. The offline scorer equals proofs on ≥ 1,000 replies, or is not used.
3. A dry run on 60 replies per cell of H and A8 checks the pipeline end to end before the pre-registration tag. Its data are discarded.
4. M4 passes when:
   - all cells in §4 are reported;
   - S5's four dishonest servers each have a pass rate with an interval;
   - the honest acceptance in §5 holds, or its failure is reported and RFC 0008 opened;
   - rule D8 is applied.

## Alternatives considered

- **Reuse upstream's Super numbers.** Rejected: different function, and upstream warns rates move by 30 points or more with prompts [up: `guide/scores.md:58`].
- **Offline scoring for everything.** Cheaper, but proofs are affordable at 1K and remove one trust step.
- **Tune the rule for Ultra.** Out of scope; upstream's rule is shared by every client.

## Risks and open questions

- **Q1.** Can vLLM 0.32 serve NVFP4 on Hopper? If not, A1 needs B200, or the simulated fallback, which is weaker evidence.
- **Q2.** Is a LoRA on a 550B model trainable on P1 in 2 days? If not, A4 shrinks to attention-only, or to a 12-layer subset, and is labelled so.
- **Q3.** Honest thin-language rates may be low. We report them; we do not move bars (`docs/SPEC.md` §10 R7).
- **Q4.** At T = 0.6 there are no per-reply words [up: `guide/scores.md:77`]. S5 asks only for group pass rates there; if a reviewer wants per-reply evidence at 0.6, it cannot come from the client's verdicts, and we say so in the report.

## Implementation status

Analysis code written; no Ultra score has been read.
- `eval/rule.py` ports the client's rule (`client/src/road/rule.rs`) at the pin. It gives upstream's words on all 68 of upstream's own cases in `tests/rule.gz` [ours: `tests/test_eval.py`, run with `FLASHPROVE_ROOT` set].
- `eval/analyze.py` implements §4 to §6: both estimators, the AUCs, Bonferroni, rule D8, the honest-acceptance check and the report row.
- `eval/PREREG.md` is an unfilled template; `eval/analyze.py` refuses its TO FILL values unless `--draft`.
- **Test plan item 1 fails for the redrawn interval.** At 1,000 simulations the percentile interval of §4 covers 0.835 to 0.935, against 0.95. It covers far less near 1 when one rare reply fails a group: 0.16 at a true rate of 0.98 [ours: `eval/analyze.py coverage`]. Disjoint groups with Clopper–Pearson cover 0.973 to 0.996.
  - Honest acceptance and D8 decide near 1, so a redrawn interval would make them anti-conservative.
  - A disjoint interval cannot reach 0.90 at m = 10 groups: at most 0.025^(1/10) = 0.69. It needs m ≥ 36 two-sided, or 29 one-sided [ours].
  - §5's decision interval is therefore open, and `PREREG.md` leaves it TO FILL.
- Found while implementing:
  - D8 needs an A3 bound at 8K, which §4's table does not plan.
  - §4's power figures are one-sided, while the reported intervals are two-sided (30.85% at m = 10).
  - `run/README.md:36` describes a key's own question room (28 tokens in hidden, else 23), not a bound on user prompts [up]; it is not used as a filter.
  - The rule's group bars (≤ 1,024 tokens on average, open replies ≤ 5% of tokens, ≤ 80% far tokens, the cut and doubted limits) are missing from §1 and are in the port [up: `client/src/road/rule.rs:175-211`].

## References

- [docs/SPEC.md](../docs/SPEC.md) §3.3, §6.9, §10
- [RFC 0008](0008-numerics-calibration.md), [RFC 0010](0010-ultra-specs-and-keys.md), [RFC 0011](0011-lean-keep-listing-and-trust.md), [RFC 0012](0012-serving-with-vllm.md), [RFC 0016](0016-operations-and-provenance.md)
- upstream: `guide/scores.md`, `run/RATES.md`, `spec/ENDS.md` §3, `run/README.md` ("The rule"), `run/loads.py`, `run/texts/`
- DiFR, arXiv:2511.20621 (method upstream follows [up: `guide/scores.md:3`])
