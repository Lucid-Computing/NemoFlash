---
name: nemotron-model-fit
description: Use when checking whether a NemotronH (model_type nemotron_h) checkpoint fits FlashProve's bf16 hybrid shape, when adding a new model config to configs/, when a bound in configs/flashprove-limits.json must be added or moved, or when someone asks "how big is model X / does it fit / how many slots per card".
---

# Fitting a Nemotron model to FlashProve

## 1. Run the tools

```
python3 tools/nemotron_params.py configs/<model>.json            # pattern, layers, params, bound verdicts
python3 tools/nemotron_params.py configs/<model>.json --json     # machine-readable
python3 tools/hbm_estimate.py configs/<model>.json --hbm 80 141 192
```

Neither tool needs third-party packages. `nemotron_params.py` refuses any config whose `model_type` isn't `nemotron_h`. For other architectures use the `model-scout` workflow.

## 2. Read the report

- **Pattern.** The blocks in FlashProve's alphabet: M = Mamba-2, E = MoE, * = attention, - = dense MLP. Both config forms are read: `hybrid_override_pattern` (Nano, Super) and the `layers_block_type` list (Ultra).
- **FlashProve layers.** The blocks grouped as one mixer plus an optional following half. Two mixers can't share a layer, because they read the same input (`upstream:spec/MIXED.md:8`). Super gives 48, Ultra 60. This is the number compared with the depth bound.
- **Params.**
  - Backbone, MTP, the HF stored total and active parameters per token.
  - The FP32 router bias is counted apart, because HF's `total_parameters` leaves it out.
  - The stored total must equal the checkpoint's `model.safetensors.index.json` `metadata.total_parameters`. If it doesn't, the model is wrong: fix the tool, not the expectation.
- **Verdicts.** `ok` or `OVER`, one line per bound, each with its level:
  - `python` — a refusal in Python. Lifting it is engineering, but sizes past it are untried.
  - `lean` — a Lean `ok` predicate. Lifting it means changing definitions and re-proving (use the `lean-bound-change` skill).
  - `memory` — a sizing rule. Lifting it needs a memory plan, not a proof.
- **HBM table.** Slots per card at 1K/2K/4K/8K, for a card room scaled from upstream's 88e9 bytes on an 80 GB H100. This is an **extrapolation** of a fitted formula; label every number from it `[est]`. A `0` means no slot of that length fits.

## 3. Sanity checks that must hold

```
python3 -m unittest discover -s tests -v
```

The tests pin these facts:
- Super passes every bound.
- Ultra exceeds exactly B1–B5 (`docs/SPEC.md` §5.2).
- The class bounds reproduce upstream's listed 13/6/2/1 slots per card.
- Both config forms give identical counts.

If a change breaks one of these, the change is suspect.

## 4. Add a new model config

1. Download the raw `config.json` from Hugging Face at a pinned revision. Get the sha from `https://huggingface.co/api/models/<repo>`, then save it unmodified as `configs/<short-name>.json`.
2. Add a row to `configs/README.md`: file, source repository **and revision**, license.
3. Run section 1. If the stored total can be checked against the index's metadata, add a test to `tests/test_tools.py` that pins it.
4. Record conclusions in `docs/research/` with `[hf]` and `[ours]` tags. Never retype a number the tool prints; quote the tool.

## 5. Add or move a bound in `configs/flashprove-limits.json`

Each entry is:

```
{"key": "<a key the tool computes>", "min" | "max" | "max_exclusive" | "equals" | "multiple_of": N,
 "level": "python" | "lean" | "lean-check" | "kernel" | "memory", "where": "upstream path:line (what it says)"}
```

- **Locate it first.** Open the upstream line (`upstream-flashprove` skill), and give both the Python and the Lean side when both exist, as two entries.
- **New key.** If the bound reads a quantity the tool doesn't compute yet, add it to `sizes()` or `check_limits()` in `tools/nemotron_params.py`, with a test.
- **A bound the fork proposes to move** goes in `fork/ultrawide-limits.json` (an overlay, `--overlay`), not here.
- **Moving a bound** because the fork changed it: record the fork's commit and the RFC in `where`, keep the upstream entry's history in git, and update `tests/test_tools.py::test_limits_super_fits_ultra_does_not`.
- Non-size constraints (dtype, cards, context, proof size) go in `not_size_bounds`.

## 6. Report

Give:
- the model and revision;
- block counts and FlashProve layers;
- backbone and active params;
- every `OVER` with its level and location;
- HBM slots `[est]`.

End with a one-line verdict: fits as is / needs Python lifts / needs Lean re-proofs / needs new kinds.
