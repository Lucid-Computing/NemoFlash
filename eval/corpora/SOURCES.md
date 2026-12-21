# Prompt pools: sources

The prompt pools of [RFC 0013](../../rfcs/0013-score-calibration-and-adversarial-evaluation.md) §3 live in this folder, one file per pool. Their sha256 digests go into [PREREG.md](../PREREG.md), section Pools, before any reply to them is written; `tests/test_prereg.py` checks that the two agree, and that every pool file here is listed there.

**Status: no pools yet.** Every pool below is empty, and the hash check passes vacuously until the first file lands.

## Rules

- **Generated texts are checked in.** Agents write them under a written brief (the brief is checked in beside the pool), they are deduplicated, filtered by length to fit their slot with the chat form (the filter: TO FILL, in PREREG.md), and hold no personal data. RFC 0013 §3 cites a "question room of 23 tokens" [up: `run/README.md:36`]; that line, among the notes on keys, reads "The question has room for 28 tokens in hidden, and else 23, with the chat form". We read it as the room of a key's own question, not a bound on user prompts, so it is not used as the filter here until a maintainer settles it.
- **Third-party texts are referenced, not copied:** by URL, licence, access date and the sha256 of the bytes fetched. The 8K pool's joined public-domain documents are built by a script from those references; the built file's digest goes into PREREG.md.
- **A pool does not change after the tag.** A fix is a new pool, with a new name and a deviation in `eval/DEVIATIONS.md`.
- **No weights, replies, proofs or scores here.** Those stay under `out/`, outside git (`AGENTS.md`, safety rule 4).

## File format

One JSON object per line (UTF-8, `\n` line ends, no trailing blank line):

```
{"prompt_id": "en-cal-0001", "lang": "en", "pool": "en-cal", "kind": "generated", "text": "..."}
{"prompt_id": "en-8k-0001", "lang": "en", "pool": "en-8k", "kind": "joined", "parts": ["gutenberg-1342"], "question": "..."}
```

- `prompt_id` is unique across all pools; the scores' `prompt_id` (see `eval/analyze.py`) names it.
- `kind` is `generated` or `joined` (third-party parts, by reference).

## Pools

| pool | file | lang | kind | prompts | brief or build script | status |
|---|---|---|---|---|---|---|
| en-cal | `en-cal.jsonl` | en | generated | 1,800 (§4) | TO FILL | empty |
| ja-cal | `ja-cal.jsonl` | ja | generated | 1,800 | TO FILL | empty |
| pl-cal | `pl-cal.jsonl` | pl | generated | 1,800 | TO FILL | empty |
| es-cal | `es-cal.jsonl` | es | generated | 1,800 | TO FILL | empty |
| wo-cal | `wo-cal.jsonl` | wo | generated | 900 | TO FILL | empty |
| so-cal | `so-cal.jsonl` | so | generated | 900 | TO FILL | empty |
| ha-cal | `ha-cal.jsonl` | ha | generated | 900 | TO FILL | empty |
| zu-cal | `zu-cal.jsonl` | zu | generated | 900 | TO FILL | empty |
| en-blind … zu-blind | `<lang>-blind.jsonl` | each | generated | 250 each | TO FILL | empty |
| en-8k, ja-8k, pl-8k | `<lang>-8k.jsonl` | en, ja, pl | joined | 1,800 (en; H and A3), 900 (ja, pl) | TO FILL | empty |

## Third-party sources

| id | URL | licence | accessed | sha256 of the bytes | used in |
|---|---|---|---|---|---|
| (none yet) | | | | | |
