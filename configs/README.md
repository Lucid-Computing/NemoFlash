# configs/

Unmodified `config.json` files of the NVIDIA Nemotron 3 checkpoints NemoFlash
studies, fetched from Hugging Face on 2026-12-20. They hold sizes only, no weights.

| File | Source repository | License of the model |
|---|---|---|
| `nemotron-3-ultra.json` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` (the Base-BF16 config is identical) | OpenMDW-1.1 |
| `nemotron-3-super.json` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | NVIDIA Nemotron Open Model License |
| `nemotron-3-nano.json` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | NVIDIA Nemotron Open Model License |

`flashprove-limits.json` is ours. It records every size bound of upstream
FlashProve's bf16 hybrid route (`functions/hybrid`) and int_hybrid route
(`functions/super` in `menu`) that a NemotronH model must fit, each with:
- its location at the pinned upstream commit;
- its level: `python` (a check in Python), `lean` (a predicate that Lean's
  definitions and theorems use), `text` (the listed class text) or `memory`
  (a sizing rule).

`tools/nemotron_params.py` reads both kinds of file.

Ultra's config has no `hybrid_override_pattern` and no `num_hidden_layers`.
It lists its 108 blocks in `layers_block_type`, and its MTP head in
`mtp_layers_block_type`. Any converter must accept both forms (RFC 0004).
