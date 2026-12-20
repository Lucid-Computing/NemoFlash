---
name: full-size-run
description: Use only when the task explicitly names a heavy step on real hardware: FlashProve route 5, a conversion, a commit, planning (run/kit.py plan), a Lean build, keep or klq, a GPU prove or a served call, on P1 (8xH200), P2 (CPU node) or P3. Covers pre-flight checks, background execution with logs and a manifest, resuming, and faithful reporting. Do not use it to decide whether to start such a run.
---

# Running a heavy step

These runs take minutes to hours, and P1 costs real money. Start one only when the task names it. If the task is ambiguous, ask first.

## 1. Pre-flight

All of these must pass before starting; report any that fail and stop.

```
nvidia-smi -L                                    # 8 GPUs on P1, all the expected model (H200 per RFC 0003)
nvidia-smi -q | grep -A2 "ECC Mode"              # Current: Enabled on every GPU
swapon --show                                    # must print nothing: no swap (the prover refuses swap)
free -g; df -h <run disk>                         # RAM and disk against the step's budget (RFC 0009)
nproc; uname -r                                   # Linux >= 6.2
git -C <fork> rev-parse HEAD                      # fork commit; the upstream pin is in configs/flashprove-limits.json
```

Upstream's own readiness check is `python3 start.py` with no arguments, run in the fork. It lists the routes ready on this machine. Note that upstream checks for the string "H100" (`start.py:141`); on H200 that check needs RFC 0009's change.

Confirm the step's budget from its RFC: disk, peak RAM, HBM, expected wall time. If the machine is short, do not start.

**One heavy run at a time per machine**; two don't fit in memory. Check that none is running (`pgrep -af "fp |kit.py|lean|prover|vllm"`).

## 2. Manifest first

Create `out/runs/<id>/` (`<id>` = `YYYYMMDD-HHMM-<step>`) and write `MANIFEST.json` before starting:

```
{"id": "...", "step": "plan|commit|prove|keep|...", "command": "<exact command line>",
 "fork_commit": "...", "upstream_pin": "c0b9013...", "model": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16@77df655...",
 "machine": "P1", "gpus": "<nvidia-smi -L>", "ram_gb": N, "started": "<UTC>", "rfc": "NNNN",
 "budget": {"wall_h": N, "ram_gb": N, "disk_gb": N}}
```

`out/` is git-ignored. Logs and manifests are archived per RFC 0016, never committed here.

## 3. Run in the background

```
nohup <command> > out/runs/<id>/run.log 2>&1 ; echo "exit code $?" >> out/runs/<id>/run.log
```

Start it as a background command, then poll with `tail -n 20 out/runs/<id>/run.log`, at an interval matched to the step: minutes, not seconds. Record peak memory while it runs: `/usr/bin/time -v` around the command, or sample `free -g` and `nvidia-smi --query-gpu=memory.used --format=csv` into the run folder.

## 4. If it stops

- **Resume in place**, on the same folder, with the same command. Upstream steps resume.
- **Never delete a run folder** to start again.
- Never get past an error with `sudo`, `chmod`, `chown`, `rm` or a new flag. Never edit a source file to change a result.
- `--unkept` and `--toy` need the user's explicit consent.
- Never copy, back up or restore a provider's `SITE/private`, and never touch `--log` or HALTED files.

## 5. Report

Finish the manifest with `ended`, `exit_code`, `last_line`, `peak_rss_gb`, `peak_hbm_gb` and `wall_h`. Then report:
- the exact call;
- the exit code;
- the **full last line, brackets included**. The brackets say what was left out (e.g. "with Lean", "unkept").

Never paraphrase a verdict:
- `PASSED`, `NO`, `NOT PASSED`, `NO VERDICT`, `ALARM`, `PENDING` and `CONSISTENT` have exact meanings [up: `README.md` exit table].
- A toy's yes says nothing about Ultra.
- A pass on a key Lean hasn't kept is reported with that mark.

Add `measured` numbers to docs only with the run ID and log path, as `[measured]`.

## 6. Cost

Log GPU-hours (`8 × wall_h` on P1) in the manifest. A run that ends far outside its budget is reported as such, with the reason if known. Its numbers feed RFC 0015.
