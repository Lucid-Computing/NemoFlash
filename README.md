# NemoFlash

**Proving NVIDIA Nemotron 3 Ultra (550B-A55B) inference with FlashProve.**

[FlashProve](https://github.com/anthropics/FlashProve) lets whoever serves a language model show how near each reply lies to weights committed ahead of time. The proofs keep those weights secret, and a Lean-verified verifier checks them on a CPU. Today it runs at full size on Llama 4 Maverick (400B) and, in two specs, on Nemotron 3 Super (120B).

NemoFlash takes it to **Nemotron 3 Ultra**: 549B backbone parameters and 55B active per token. That is 1.37× Maverick's total and 3.2× its active compute. Ultra is the largest open model whose every block kind FlashProve already proves:
- Mamba-2;
- attention without RoPE;
- latent MoE with squared-ReLU experts.

What separates it from FlashProve is size, not kind.

## Status

**Phase 1: the MVP is written on paper.** The specification and RFCs are drafts for review. No run has been made on Ultra's weights. Of the fork's code and its tools, five things have run without a GPU, and all pass:
- upstream's CPU-only Python tests that the queue touches;
- M1's texts check (`tools/m1.py`, RFC 0010). The fork lowers Ultra's source to the very model of `texts/ultra-bf16/` (same digest), and `./fp check` takes its 1K and 8K texts on H200 cards. The pin refuses them for B1–B5 and memory alone, exactly as our limits table predicts, and refuses each mini-Ultra toy for exactly its predicted bounds;
- the Lean re-proofs of B2 and B4. All of the fork's `lean/` builds (22,731 jobs, no `sorry`); `check.sh`'s axioms walk passes by hand, and all 3,428 modules replay in Lean's kernel;
- the CUDA and C++ changes compile for sm_90a (`tools/fork.py compile`), with `addStates`'s shared memory as at the pin;
- RFC 0012's V1 (`tools/writer_v1.py`). In upstream's hash-pinned writer venv, transformers 5.19.0 and vLLM 0.32.0 read Ultra's config natively, 108 blocks in order, with no remote code.

`check.sh` itself has not run: it needs 16 GB free, and the container that ran these had 15 GB, so each of its steps ran by hand. No CUDA code has been linked or run, vLLM has not served, no full test suite has run, and nothing has run on a GPU.

The plan is tracked as GitHub issues, epic #3, with one epic per milestone; [docs/ROADMAP.md](docs/ROADMAP.md) mirrors it, with what each task waits on.

Written and tested here, without GPUs, Lean or weights:
- **The fork's patch queue** (RFC 0002), 9 series in 23 commits in `fork/`, replayed on the pin and linted in CI:
  - the config normaliser and `--pinned` (RFC 0004);
  - depth to 64 (RFC 0007);
  - Mamba2 to 256 heads, with Lean's `Scan.ok` and ten proofs edited and a two-pass kernel (RFC 0005);
  - shared hidden to 2^14 and 2^19 expert rows a card (RFC 0006);
  - card-aware rooms (RFC 0009), `--gains` (RFC 0008) and the writer's cache (RFC 0012);
  - Ultra's bf16 texts and rung 5 (RFC 0010);
  - the fork's own CI.
- **Tools** (`tools/`):
  - the NemotronH config normaliser and a port of upstream's source-text writer, with Ultra's text in `texts/`;
  - the mini-Ultra toy family (RFC 0014);
  - calibration statistics, decisions and a torch driver that has not run (RFC 0008);
  - the additive room rule (RFC 0009);
  - the writer's V1 check (RFC 0012);
  - release lines (RFC 0011);
  - perf records (RFC 0015);
  - the client's rule ported and the evaluation's analysis, in `eval/` (RFC 0013).
- **Operations:** run manifests and `tools/pipeline.py`, which orders every heavy step with its command, budget and expectation, and generates `ops/RUNBOOKS.md` (RFC 0016).

Still to come, and each needs a machine: the Lean builds that would show the re-proofs close; the kernel's compile and GPU tests; the calibration run; conversion, planning, commit and keep of `ultra-bf16`; and first light. Every number in these documents is tagged as one of:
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
python3 tools/check_docs.py                                       # RFC front matter, index, links, evidence tags (tools/evidence.py)
python3 tools/pin_checkpoint.py --help                            # SHA-256 pin of a checkpoint revision (network)
python3 tools/nemotron_source.py text configs/nemotron-3-ultra.json --start-token 10   # FlashProve source text
python3 tools/manifest.py --help                                  # run manifests (RFC 0016)
python3 tools/fork.py check                                       # the fork's patch queue, replayed on the pin (network)
python3 tools/fork.py compile FORK --pin PIN                      # compile the queue's C++/CUDA changes by upstream's Makefile (nvcc 13.4+, g++ 13)
python3 tools/pipeline.py plan --target m3                        # every step to first light, in order, with its command
python3 tools/m1.py all --fork FORK --pin PIN                      # M1: upstream's ./fp lower and ./fp check on Ultra and the toys (numpy, not root)
python3 tools/release.py --help; python3 tools/perf.py --help     # RFC 0011 release lines; RFC 0015 perf records
python3 -m unittest discover -s tests -v
```

`nemotron_params.py` reproduces Hugging Face's stored totals exactly: 560,524,578,816 parameters for Ultra and 123,611,012,096 for Super. It also reproduces upstream's grouping of Super's 88 blocks into 48 layers. `hbm_estimate.py` ports upstream's per-card memory formula, and reproduces the slots of upstream's listed hidden-bf16 keys (13/6/2/1 per card at 1K to 8K).

## License

Apache 2.0 ([LICENSE](LICENSE)).

- FlashProve is Apache 2.0 with the exceptions its own `THIRD_PARTY.md` lists.
- Nemotron 3 Ultra is released by NVIDIA under OpenMDW-1.1.
- The files in `configs/` are NVIDIA's, unmodified; [configs/README.md](configs/README.md) gives their sources.
