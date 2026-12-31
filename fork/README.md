# fork/

The FlashProve fork's patch queue (RFC 0002), kept here until the fork repository exists.

| Path | What |
|---|---|
| `patches/` | `git format-patch` files on upstream `c0b901329435f3060a9b98720529ef1d5575ae69` (v0.20.0), branch `ultra/0.20.0`, in order |
| `ultrawide-limits.json` | The bounds the queue proposes (status `proposed`), as an overlay on `configs/flashprove-limits.json` for `tools/nemotron_params.py --overlay` |

The series written so far (`NEMOFLASH.md` in the queue has a row for each, with the files it touches and its tests):

| Patches | Series | What |
|---|---|---|
| 0001–0002 | 1 `[rfc0002 1/2..2/2]` | `NEMOFLASH.md`, and the fork's own CI under `.github/` |
| 0003–0007 | 2 `[rfc0004 1/5..5/5]` | The NemotronH config normaliser at every `config.json` reader, `examples/nemotron-ultra.model`, `--pinned`, and tests 5 to 7 |
| 0008 | 3 `[rfc0007 1/1]` | The hybrid depth cap, 48 to 64 |
| 0009–0011 | 4 `[rfc0005 1/3..3/3]` | Mamba2 to 256 heads and 32 a group: Lean `Scan.ok` and ten proofs, a two-pass `addStates`, the Python bounds |
| 0012–0015 | 5 `[rfc0006 1/4..4/4]` | Shared hidden to 2^14 (Lean and Python), 2^19 expert rows a card, `ULTRA_WIDE` |
| 0016–0019 | 6 `[rfc0009 1/4..4/4]` | Rooms that grow by `NEMOFLASH_CARD_BYTES`; H200s taken; disk for kept trees |
| 0020 | 7 `[rfc0008 1/1]` | `run/setup.py --gains` |
| 0021 | 8 `[rfc0012 1/1]` | An 8 GiB KV cache a card for Ultra in the writer |
| 0022–0023 | 9 `[rfc0010 1/2..2/2]` | Ultra's bf16 texts (1K, 8K) and RFC 0014's rung 5 |
| 0024 | 10 `[rfc0014 1/1]` | `tests/ultra_scan.py` checks the scan test inputs on CPU, including 256 live heads with no padding |
| 0025 | 11 `[rfc0011 1/1]` | Bind the lowerer to the two changed KL fingerprints and check the branch's FV source identity and build products. This changes the tag of the proved verifier's sources, so the fork refuses upstream's bundled verifier programs (RFC 0002, risk 6) |
| 0026 | 12 `[rfc0018 1/1]` | Derive the reversible Ultra BF16 representation and run the unmodified native filler with a separate 1K, eight-slot profile |
| 0027 | 13 `[rfc0019 1/1]` | Store the 949 direct BF16 views as full files, so that the weight files that must fit in the host's memory before proving take 1.101 TB instead of 2.162 TB, measured in CPU jobs |
| 0028 | 14 `[rfc0020 1/1]` | `--ultra-files` accepts `--published` on request. With the same converted files and prover key, a second setup should reproduce the model commitment. This remains untested for Ultra. The option gives up weight hiding, and no upstream theorem then says that the safeguard or clients' requests stay hidden. It refuses linked plans or a site begun with the other key. |

## Checks on the queue

[ours] `tools/fork.py check` replays the patches on the pin, lints the queue and compiles changed Python files. The 2026-12-20 CPU checks covered `takes.py`, `spec.py`, `members.py`, `host.py` with H200 parameters and the queue's `ultra_*` tests. That environment used `PYTHONPATH=.:tests` and torch 2.9.1+cpu. The hash-pinned wheel check remains open in `NEMOFLASH.md`.

[measured] The following runs used Linux x86-64 on 2026-12-22. The first used the queue through 0025 (`c1f0619`). The others included 0026 (`8910397`). Logs are in the private run archive.

| Run | Result | Log |
|---|---|---|
| `20261222T081752Z-P3-natlean-1-job-14049` | Built KL, lower and emit. **`lean/tools/check.sh` passed:** 3,428 files built from nothing, 121,409 theorems resting on `propext`, `Classical.choice` and `Quot.sound` alone, all replayed. `kld check` returned `provable` for both Ultra parameter files. | `natlean-14049/build.log`, `check.log` and `small.log` |
| `20261222T085227Z-P3-natproof-1-job-14124` | `proved/check.sh`, the check of the fast verifier: its proofs (428 files), axioms, replay and tests passed, then `check.sh: FAILED: builds: not all are in ../SUMS`. That list holds upstream's builds and is unchanged. The steps after it, among them the stored toy through the builds, haven't run. | `natproof-14124/proofs.log` |
| `20261222T085021Z-P3-natcuda-1-job-14139` | Built the CPU and CUDA programs, including the dry planner and the SM90a prover. | `natcuda-14139/CPU.log`, `CUDA.log` and `dry.log` |
| `20261222T090041Z-P3-natcard-1-job-14196` | On one H200, the card test checked and cleared 3.2 GB. | `natcard-14196/health.log` |
| `20261222T093348Z-P3-nattrans-4-job-14280` | The verifier translation and compiler MIR comparison passed. | `nattrans-14280/translate.log` and `alike.log` |

[measured] The last line of `lean/tools/check.sh` in the first run was `check.sh: passed: text, build, axioms, replay of 3428 files, built from nothing, on Lean (version 4.33.1, x86_64-unknown-linux-gnu, commit 819816b2e0a3bf405af45ae5c7af2491d8f5bee6, Release); sum 61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55; 64 min`. A second build from nothing on another machine (job 14267, commit `8910397`) ended the same in 65 min, with the same sum. Patch 0027 touches nothing under `lean/`, so the sum is also that of the code that made the proof.

[measured] [RFC 0018](../rfcs/0018-reversible-ultra-ingest.md#implementation-status) records the full CPU conversion and its independent checks. [measured] The first commitment and the first verified reply came on 2026-12-24 with the queue through 0027; RFC 0018 has them. [ours] Still open: `python3 start.py test`, the last steps of `proved/check.sh`, a listed key and release approval.

```
python3 tools/fork.py check                  # replay on the pin (clones from GitHub) and lint; CI runs it
python3 tools/fork.py check --upstream DIR   # the same from a local clone of upstream
python3 tools/fork.py materialize DIR        # a working fork in DIR, branch ultra/0.20.0
python3 tools/fork.py export DIR             # rewrite patches/ from DIR's commits past the pin
```

To change a patch, materialize the queue, amend or add commits there with the subject tag and the `Why:`, `Touches:`, `Tests:` and `NemoFlash-RFC:` lines that RFC 0002 §3 asks for, then export and check. When the fork repository exists, `git am --keep-non-patch patches/*.patch` on `ultra/0.20.0` moves the queue there unchanged. Without `--keep-non-patch`, `git am` drops the `[rfcNNNN k/n]` tags.

The overlay changes only bounds that a series will move. The Lean entries change only when the series re-proves them (RFCs 0005, 0006), and the kernel entry only when RFC 0005's kernel lands.
