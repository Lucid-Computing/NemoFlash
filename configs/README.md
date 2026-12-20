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
- its level: `python` (a refusal in Python), `lean` (a predicate that Lean's
  theorems use), `lean-check` (a check in Lean's text walk that no theorem
  reads), `kernel` (a GPU kernel's layout or capacity) or `memory` (a sizing
  rule). The file's `levels` key defines each.

`tools/nemotron_params.py` reads both kinds of file. The table also holds the hybrid
route's Python lower bounds (`min`, from `functions/hybrid/takes.py:10-16`).
Proposed changes to it are not made here but in an overlay,
`fork/ultrawide-limits.json`, read with `--overlay`.

Ultra's config has no `hybrid_override_pattern` and no `num_hidden_layers`.
It lists its 108 blocks in `layers_block_type`, and its MTP head in
`mtp_layers_block_type`. Any converter must accept both forms (RFC 0004).

`ultra-checkpoint.sha256` pins the Ultra checkpoint at revision
`77df655d5e9f8362164ed14dd8b48f8bce657498`: 225 safetensors shards (SHA-256
from Hugging Face's LFS records) and 7 small files (SHA-256 of the bytes we
downloaded), in `sha256sum -c` format. `tools/pin_checkpoint.py` made it
(RFC 0004, section 1). Its `config.json` line matches `nemotron-3-ultra.json`.
