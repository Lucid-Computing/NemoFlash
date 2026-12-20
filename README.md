# NemoFlash

**Proving NVIDIA Nemotron 3 Ultra (550B-A55B) inference with FlashProve.**

[FlashProve](https://github.com/anthropics/FlashProve) lets whoever serves a language model show how near each reply lies to weights committed ahead of time. The proofs keep those weights secret, and a Lean-verified verifier checks them on a CPU. Today it runs at full size on Llama 4 Maverick (400B) and, in two specs, on Nemotron 3 Super (120B).

NemoFlash takes it to **Nemotron 3 Ultra**: 549B backbone parameters and 55B active per token. That is 1.37× Maverick's total and 3.2× its active compute. Ultra is the largest open model whose every block kind FlashProve already proves:
- Mamba-2;
- attention without RoPE;
- latent MoE with squared-ReLU experts.

What separates it from FlashProve is size, not kind.

## Status

**Phase 1, design, with M1's CPU-only code written.** The specification and RFCs are drafts for review. No run has been made on Ultra, and none of the fork's code has run.

Written and tested here, without GPUs, Lean or weights:
- the NemotronH config normaliser and a port of upstream's source-text writer (RFC 0004), with Ultra's text in `texts/`;
- the mini-Ultra toy family (RFC 0014), checked against upstream's bounds and the proposed UltraWide bounds;
- run manifests (RFC 0016);
- the fork's patch queue (RFC 0002): series for RFC 0004 and RFC 0007 (depth to 64), replayed on the pin and linted in CI, in `fork/`.

Still to come:
- the Lean re-proofs of RFCs 0005 and 0006;
- the Mamba kernel (RFC 0005);
- the expert-table capacity;
- every GPU run. Every number in these documents is tagged as one of:
- documented upstream;
- read from Hugging Face;
- computed by our tools;
- estimated.

## What we found

| | |
|---|---|
| Target | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` at `77df655d`. 108 blocks (48 Mamba-2, 48 latent MoE, 12 attention), which form 60 FlashProve layers. d_model 8192 |
| Route | FlashProve's bf16 hybrid shape (`functions/hybrid`). The integer route is Super-specific through and through |
| Blockers | Ultra exceeds 5 bounds of the hybrid shape. Two are Lean predicates, which must be re-proved; reading the proofs suggests the work is light. Mamba d_inner is exactly 2^14 against a strict `< 2^14`, and the shared expert is 10240 against 2^13. The other three are a Python depth cap (60 > 48), a kernel's tiling (32 Mamba heads a group > 16) and an expert-table capacity |
| Hardware | 8×H200, 4 TB RAM. On 80 GB H100s no 8K slot fits, and the FP8 writer doesn't fit either. H200 is the same sm_90 instruction set, so the prover runs unchanged |
| Upstream hint | FlashProve already credits Ultra as a possible source of some fitted constants (`THIRD_PARTY.md:18`) |

## Read this first

1. [docs/SPEC.md](docs/SPEC.md): the specification (what and why).
2. [rfcs/README.md](rfcs/README.md): 17 RFCs (how), with the process and the dependency graph.
3. [docs/research/](docs/research/): the evidence, in four notes:
   - [model selection](docs/research/01-model-selection.md)
   - [FlashProve system map](docs/research/02-flashprove-system-map.md)
   - [limits and gaps](docs/research/03-limits-and-gaps.md)
   - [resource model](docs/research/04-resource-model.md)
4. [AGENTS.md](AGENTS.md): how agents and people work here, and the evidence standard.

## Tools

These need no dependencies:

```
python3 tools/nemotron_params.py configs/nemotron-3-ultra.json    # exact params, layer grouping, bound verdicts
python3 tools/hbm_estimate.py configs/nemotron-3-ultra.json       # per-card slots on 80/141/192 GB cards (estimate)
python3 tools/check_docs.py                                       # RFC front matter, index, links
python3 tools/pin_checkpoint.py --help                            # SHA-256 pin of a checkpoint revision (network)
python3 tools/nemotron_source.py text configs/nemotron-3-ultra.json --start-token 10   # FlashProve source text
python3 tools/manifest.py --help                                  # run manifests (RFC 0016)
python3 tools/fork.py check                                       # the fork's patch queue, replayed on the pin (network)
python3 -m unittest discover -s tests -v
```

`nemotron_params.py` reproduces Hugging Face's stored totals exactly: 560,524,578,816 parameters for Ultra and 123,611,012,096 for Super. It also reproduces upstream's grouping of Super's 88 blocks into 48 layers. `hbm_estimate.py` ports upstream's per-card memory formula, and reproduces the slots of upstream's listed hidden-bf16 keys (13/6/2/1 per card at 1K to 8K).

## License

Apache 2.0 ([LICENSE](LICENSE)).

- FlashProve is Apache 2.0 with the exceptions its own `THIRD_PARTY.md` lists.
- Nemotron 3 Ultra is released by NVIDIA under OpenMDW-1.1.
- The files in `configs/` are NVIDIA's, unmodified; [configs/README.md](configs/README.md) gives their sources.
