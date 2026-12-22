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
| 0025 | 11 `[rfc0011 1/1]` | Bind the lowerer to the two changed KL fingerprints and check the branch's FV source identity and build products |
| 0026 | 12 `[rfc0018 1/1]` | Derive the reversible Ultra BF16 representation and run the unmodified native filler with a separate 1K, eight-slot profile |

**Little of it has run.** The patches are replayed on the pin and linted by `tools/fork.py check`, and every Python file they change compiles. On CPU, upstream's `tests/takes.py`, `spec.py`, `members.py` and `host.py` (with an H200's card) and the queue's `ultra_*` tests end ok on CPU, run as an unprivileged account with upstream's `PYTHONPATH=.:tests` and torch 2.9.1+cpu, not the hash-pinned wheel [ours, 2026-12-20; the open item in `NEMOFLASH.md`]. `python3 start.py test` (all of `quick.sh`, which builds and proves toys), every Lean build, every compile of the CUDA and C++ changes, and every GPU run have not run. Running them needs the fork's machine and an unprivileged account (upstream's `AGENTS.md`).

```
python3 tools/fork.py check                  # replay on the pin (clones from GitHub) and lint; CI runs it
python3 tools/fork.py check --upstream DIR   # the same from a local clone of upstream
python3 tools/fork.py materialize DIR        # a working fork in DIR, branch ultra/0.20.0
python3 tools/fork.py export DIR             # rewrite patches/ from DIR's commits past the pin
```

To change a patch, materialize the queue, amend or add commits there with the subject tag and the `Why:`, `Touches:`, `Tests:` and `NemoFlash-RFC:` lines that RFC 0002 §3 asks for, then export and check. When the fork repository exists, `git am --keep-non-patch patches/*.patch` on `ultra/0.20.0` moves the queue there unchanged. Without `--keep-non-patch`, `git am` drops the `[rfcNNNN k/n]` tags.

The overlay changes only bounds that a series will move. The Lean entries change only when the series re-proves them (RFCs 0005, 0006), and the kernel entry only when RFC 0005's kernel lands.
