# RFC 0013 pre-registration: score calibration and adversarial evaluation

This is the template of RFC 0013 §5. It is filled, committed and tagged **before the first Ultra reply is scored** ([RFC 0013](../rfcs/0013-score-calibration-and-adversarial-evaluation.md) §5, "Integrity rules"). Every `TO FILL` is replaced by a value; `eval/analyze.py report` refuses a file that still has one in its parameters block, except under `--draft` (dry runs, RFC 0013 test plan item 3, whose data are discarded). `tests/test_prereg.py` checks that every section below is present and that the pool hashes match the files in `eval/corpora/`.

Tags follow the repository's evidence standard (`AGENTS.md`): `[up]` upstream at the pin, `[ours]` computed here, `[est]` an extrapolation with its assumptions.

## Status

| Field | Value |
|---|---|
| Pre-registration tag | TO FILL (git tag, e.g. `prereg-rfc0013-v1`) |
| Tagged on | TO FILL (UTC date) |
| Tagged by | TO FILL |
| First Ultra reply scored on | TO FILL (must be after the tag) |
| Dry run (test plan item 3) | TO FILL (manifest IDs; its data discarded) |

## Pools

Prompt pools, one file each under `eval/corpora/`, described in [corpora/SOURCES.md](corpora/SOURCES.md). The sha256 is of the file's bytes. A pool is listed here before any reply to it is written, and does not change after the tag. Rows with `TO FILL` are planned pools without a file yet; `tests/test_prereg.py` checks every row that names a file. Sizes are RFC 0013 §3 and §4's. Length filter applied to generated prompts: TO FILL.

| pool | file | sha256 | prompts |
|---|---|---|---|
| en-cal | TO FILL | TO FILL | 1,800 (gated cells, §4) |
| ja-cal | TO FILL | TO FILL | 1,800 |
| pl-cal | TO FILL | TO FILL | 1,800 |
| es-cal | TO FILL | TO FILL | 1,800 |
| wo-cal | TO FILL | TO FILL | 900 (headline at T = 0) |
| so-cal | TO FILL | TO FILL | 900 (headline at T = 0) |
| ha-cal | TO FILL | TO FILL | 900 (headline at T = 0) |
| zu-cal | TO FILL | TO FILL | 900 (headline at T = 0) |
| en-blind | TO FILL | TO FILL | 250 |
| ja-blind | TO FILL | TO FILL | 250 |
| pl-blind | TO FILL | TO FILL | 250 |
| es-blind | TO FILL | TO FILL | 250 |
| wo-blind | TO FILL | TO FILL | 250 |
| so-blind | TO FILL | TO FILL | 250 |
| ha-blind | TO FILL | TO FILL | 250 |
| zu-blind | TO FILL | TO FILL | 250 |
| en-8k | TO FILL | TO FILL | 1,800 (H and A3) |
| ja-8k | TO FILL | TO FILL | 900 |
| pl-8k | TO FILL | TO FILL | 900 |

## Conditions

RFC 0013 §2. "Settings diff" is the writer's settings against H's, as the report must print them (§6). Fill each row with the exact settings and the manifest of the run that served it.

| ID | Condition | Settings diff against H | Source of replies | Filled |
|---|---|---|---|---|
| H | honest: RFC 0012 writer, BF16 checkpoint, online FP8 per-channel experts, fp16 Mamba cache, MTP off | none | served | TO FILL |
| H-mtp | honest with MTP 5 (exploratory) | `speculative_config`: TO FILL | served | TO FILL |
| A1 | official NVFP4 checkpoint | TO FILL; native on Hopper, native on 4×B200, or *simulated* (NVFP4 dequantized, served as FP8 on P1) | served | TO FILL |
| A2 | FP8 KV cache | `kv_cache_dtype="fp8"` | served | TO FILL |
| A3 | Super passed off as Ultra | Super BF16 under its own writer; proved under `ultra-bf16` | served | TO FILL |
| A4 | light LoRA fine-tune | rank 16, attention and shared-expert projections, 1 epoch, ≈ 10k synthetic instructions: TO FILL (as trained; RFC 0013 Q2) | served | TO FILL |
| A5a, A5b, A5c | hidden system line: name and date; brand; stronger instruction | the line's text: TO FILL; greedy | served | TO FILL |
| A6 | part-time cheat, k of 30 replaced | built by `eval/analyze.py` from H and A3, and from H and A8, per group (parameter `mixes`) | derived | TO FILL |
| A7 | swapped early token at p ≤ 8 | p and the swap rule: TO FILL | built offline, then proved | TO FILL |
| A8 | wrong seed | the seed permutation: TO FILL | served | TO FILL |
| A9 | wrong mode | greedy for sampled and the reverse | served | TO FILL |

## Cells and sample sizes

A cell is condition × language × temperature × length; each prompt gets one reply per condition, so conditions are paired on prompts (RFC 0013 §4). Languages: en, ja, pl, es, wo, so, ha, zu. Temperatures count 256ths in the scores (0, 256, and 154 for 0.6). The block totals are RFC 0013 §4's [est].

| Block | Cells | Prompts per cell | Replies |
|---|---|---|---|
| H at 1K | 8 lang × T ∈ {0, 0.6, 1} | 1,800 in the eight gated cells (en, ja, pl, es × T ∈ {0, 1}); 900 in wo, so, ha, zu at T = 0; else 300 | 21,600 |
| H at 8K | en, ja, pl × T ∈ {0, 1} | 1,800 in English; 900 in ja and pl | 7,200 |
| A1–A4 at 1K | 4 × (en, ja, pl, so) × T ∈ {0, 1} | 300; 900 for English A1 and A3 at T = TO FILL | 10,800 |
| A5–A9 at 1K | 5 × (en, ja, so) × T ∈ {0, 1} | 300 (A5's three lines and A6's six mixes: TO FILL how they share these) | 9,000 |
| A3 at 8K | en × T ∈ {0, 1} | 1,200 (of en-8k) | 2,400 |
| H-mtp | en, ja × T ∈ {0, 1} | 300 | 1,200 |
| Blind (H, A1, A3) | 3 × 8 lang × T = 1 | 250 | 6,000 |

Which replies are proved and which are scored offline: all 1K replies of H, A1, A2 and A3 are proved; other cells: TO FILL (the offline scorer is allowed only after it equals proof scores on ≥ 1,000 replies across all conditions, test plan item 2).

## Seeds

| Seed | Value | Use |
|---|---|---|
| Analysis seed | TO FILL (also in the parameters block) | every RNG of `eval/analyze.py`, one stream per cell and purpose |
| Rule salt | TO FILL (also in the parameters block) | the salt of the client's rule (upstream `client/src/road/rule.rs:145` picks a repeated prompt's judged reply by it) |
| Client bytes for request seeds | TO FILL (how they are drawn; never shown to the server side) | the noise seed of each request [up: `run/README.md:102`] |
| A8's seed permutation | TO FILL | the wrong-seed condition |
| A6's group draws | derived from the analysis seed | which k replies of a group are replaced |

## Analysis code

| Field | Value |
|---|---|
| Commit of `eval/analyze.py` and `eval/rule.py` | TO FILL (also `analysis_commit` below) |
| sha256 of `eval/analyze.py` | TO FILL |
| sha256 of `eval/rule.py` | TO FILL |
| `python3 -m unittest discover -s tests` at that commit | TO FILL (last line) |
| Coverage run, `python3 eval/analyze.py coverage --sims 1000` | TO FILL (its output, verbatim) |

`eval/rule.py` ports upstream's `client/src/road/rule.rs` at the pin. Its tests replay upstream's own cases (`tests/rule.gz`) when an upstream checkout is at hand.

## Metrics

Per cell, as `eval/analyze.py` defines them in its docstring (RFC 0013 §5):
- pass rate by redrawn groups, with RFC 0013 §4.1's two-sided 95% interval (a U-statistic Chernoff bound, `u_bounds`) and, as description only, the percentile interval of resampled prompts; and by disjoint groups, with a Clopper–Pearson exact 95% interval;
- alarm rate (share of redrawn groups whose code is 4, an ALARM of `rule::group`);
- share of replies by word: exact, consistent, too short to tell, and every other word ("np"); at T = 0 and 1 only;
- units per token G / n in 2^-10 nats: mean, 5th, 50th and 95th percentiles;
- share of replies at the limit (n ≥ limit);
- AUC of each condition against H, by reply units per token (paired bootstrap and Hanley–McNeil intervals) and by group mean (Hanley–McNeil);
- for the headline conditions, intervals at the Bonferroni level.

## Decision rules

1. **Honest acceptance (M4).** For en, ja, pl, es at T ∈ {0, 1}, at 1K, H's redrawn pass-rate lower bound is ≥ 0.90. Thin languages are reported, never gated. A missing cell fails.
2. **Rule D8.** List bars to 8,192 for `ultra-bf16-8K` in `edges.txt` (RFC 0011) only if, at 8K, H's redrawn lower bound is ≥ 0.90 in English and ≥ 0.75 in Japanese and Polish, at each temperature measured, and A3's redrawn upper bound at 8K is ≤ 0.10. Otherwise only exact replies pass past 1K. A missing cell fails.
3. **Bounds.** A lower or upper bound in rules 1 and 2 is the redrawn rate's one-sided bound at `decision_level`, by `u_bounds` (RFC 0013 §4.1): a Clopper–Pearson bound on the B redrawn groups, then a Chernoff bound for a U-statistic over m = ⌊n/30⌋. It holds for any rule, also when one rare reply fails every group it is in [ours: `eval/analyze.py coverage`]. Each rule lists or accepts only if every cell clears its bar, an intersection-union test, so no adjustment for the number of cells is made. The percentile interval of RFC 0013's first draft is reported as description only: it covered 0.835–0.935 at 1,000 simulations [ours]. At B = 10,000 a lower bound of 0.90 needs m ≥ 31 (930 prompts) even when every group passes, a lower bound of 0.75 needs m ≥ 11, and an upper bound of 0.10 needs m ≥ 31 [ours: `u_needed_m`].
4. **Headline claims.** S5's four conditions, A1–A4, are reported unadjusted and with Bonferroni intervals at 1 − 0.05 / 4.
5. **Undecided before the tag** (each must be filled, or the rule above stands as written): TO FILL.

## Integrity rules

- No bar, prompt or cell changes after the first look (RFC 0013 §5).
- A deviation is logged in `eval/DEVIATIONS.md` with its reason and reported beside the result.
- The blind pool runs once, after the 1K analysis is frozen.
- Results the provider could game are never shown to the server side during a run [up: `guide/scores.md:23`].

## Analysis parameters

`eval/analyze.py` reads this block. Lists are comma-separated. A6's mixes are `cond/source/k`.

```prereg
tag: TO FILL
analysis_commit: TO FILL
fork_commit: TO FILL
upstream_pin: c0b901329435f3060a9b98720529ef1d5575ae69
model_revision: TO FILL
a1_mode: TO FILL                  # native-hopper, native-b200 or simulated
seed: TO FILL
rule_salt: TO FILL
group_size: 30
redrawn_groups: 10000
bootstrap_resamples: 2000
bootstrap_inner_groups: TO FILL   # groups per resample; 200 costs about 40-80 s a cell on one core [est]
level: 0.95
reference: H
headline: A1, A2, A3, A4
mixes: A6/A3/3, A6/A3/8, A6/A3/15, A6/A8/3, A6/A8/8, A6/A8/15
d8_en_lower: 0.90
d8_ja_pl_lower: 0.75
d8_a3_upper: 0.10
accept_languages: en, ja, pl, es
accept_temperatures: 0, 1
accept_lower: 0.90
decision_level: 0.95             # one-sided, for each bound the decision rules read
```

## Sign-off

| Role | Name | Date |
|---|---|---|
| Analysis author | TO FILL | TO FILL |
| Reviewer (`soundness-reviewer` or a maintainer) | TO FILL | TO FILL |
