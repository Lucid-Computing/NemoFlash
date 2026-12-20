# fork/

The FlashProve fork's patch queue (RFC 0002), kept here until the fork repository exists.

| Path | What |
|---|---|
| `patches/` | `git format-patch` files on upstream `c0b901329435f3060a9b98720529ef1d5575ae69` (v0.20.0), branch `ultra/0.20.0`, in order |
| `ultrawide-limits.json` | The bounds the queue proposes (status `proposed`), as an overlay on `configs/flashprove-limits.json` for `tools/nemotron_params.py --overlay` |

The series written so far:

| Patches | Series | What |
|---|---|---|
| 0001 | `[rfc0002 1/1]` | `NEMOFLASH.md`: the series index and the fork's rules |
| 0002–0004 | `[rfc0004 1/3..3/3]` | The NemotronH config normaliser at every `config.json` reader, and `examples/nemotron-ultra.model` |
| 0005 | `[rfc0007 1/1]` | The hybrid depth cap, 48 to 64 |

**None of it has run.** The patches are replayed on the pin and linted by `tools/fork.py check`, and every Python file they change compiles. No upstream test or script has run on them. Running them needs the fork's machine and an unprivileged account (upstream's `AGENTS.md`).

```
python3 tools/fork.py check                  # replay on the pin (clones from GitHub) and lint; CI runs it
python3 tools/fork.py check --upstream DIR   # the same from a local clone of upstream
python3 tools/fork.py materialize DIR        # a working fork in DIR, branch ultra/0.20.0
python3 tools/fork.py export DIR             # rewrite patches/ from DIR's commits past the pin
```

To change a patch, materialize the queue, amend or add commits there with the subject tag and the `Why:`, `Touches:`, `Tests:` and `NemoFlash-RFC:` lines that RFC 0002 §3 asks for, then export and check. When the fork repository exists, `git am --keep-non-patch patches/*.patch` on `ultra/0.20.0` moves the queue there unchanged. Without `--keep-non-patch`, `git am` drops the `[rfcNNNN k/n]` tags.

The overlay changes only bounds that a series will move. The Lean entries change only when the series re-proves them (RFCs 0005, 0006), and the kernel entry only when RFC 0005's kernel lands.
