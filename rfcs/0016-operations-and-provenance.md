---
rfc: 0016
title: Operations, runbooks and provenance
status: review
authors: [NemoFlash maintainers]
created: 2026-12-20
updated: 2026-12-31
depends-on: [0003]
supersedes: []
milestone: M0
upstream-pin: c0b901329435f3060a9b98720529ef1d5575ae69
---
# RFC 0016: Operations, runbooks and provenance

## Summary

Every heavy step runs by one discipline:
- detached with `nohup` and a log;
- one heavy run per machine;
- resumed in place, never restarted by deleting;
- reported by its call, exit code and full last line [up: `AGENTS.md:16-25,38-42`].

This RFC turns that discipline into runbooks for each step on P1 and P2: machine check, convert, plan, Lean keep, commit (setup), serve, prove, verify. It gives each step a `MANIFEST.json` with a JSON Schema, a log-retention policy that respects secret logs, a resumability contract, incident procedures (OOM, ECC, HALTED, FALSE), GPU-hour accounting, and publication of artifacts by digest. Every [measured] figure in our docs then points to a manifest.

## Motivation

- **Cost.** Full-size steps take hours and terabytes. A planning run takes 1.5–2.5 h and 150–300 GB per key, a commit ~50 min, and disk is ~5 TB at 1K (`docs/SPEC.md` §8). A lost or unreproducible run costs P1-days.
- **Hard rules.** Upstream's operational rules are strict and safety-relevant:
  - "Never delete it to start again".
  - "Never copy, back up or restore a provider's SITE/private, and never change a site's log (--log) or remove a file named HALTED".
  - "On secret weights the logs and files of a setup are secret too" [up: `AGENTS.md:16-34`].
- **Provenance.** S7 requires every number in `docs/` to cite a run, a file or a tool (`docs/SPEC.md` §3.3). Without manifests, measured numbers cannot be cited.

## Goals / Non-goals

**Goals**
1. A runbook per step, with preconditions, the command, resources, the expected last line, how to resume, and what to do on failure.
2. A manifest schema that CI validates.
3. Retention, incident and cost procedures.
4. A publication procedure that ties released artifacts to manifests and digests.

**Non-goals**
- Cluster schedulers or multi-node orchestration. P1 is one node (`docs/SPEC.md` §6.6).
- Production service operations beyond the test and evaluation sites of phase 1. Upstream's provider guide governs those.

## Design

### 1. Layout and identities

| Path (on P1/P2, git-ignored) | Holds | Secret? |
|---|---|---|
| `out/logs/<run-id>.log` | stdout+stderr of one run | yes if it touches `SITE/private` or secret weights |
| `out/runs/<run-id>/MANIFEST.json` | the manifest (§3) | no (no secrets by schema) |
| `out/runs/<run-id>/.exit` | the wrapper's run ID and command exit code | local to the tracker |
| `out/pk/<key>/` | prover keys we made (`kit.py plan`) | the PK is the provider's; never published [up: `run/README.md:55`] |
| `out/sites/<site>/` | `SITE` (`public`, `private`, `text`) | `private` is "as secret as the weights" [up: `run/README.md:59`] |
| `out/homes/<client>/` | client HOMEs | holds tokens; never shared [up: `run/README.md:100`] |
| `out/prof/`, `perf/`, `eval/` | profiles, results | no |

**Run ID.** `YYYYMMDDTHHMMSSZ-<machine>-<step>-<key-or-target>`, e.g. `20270115T081500Z-P1-commit-ultra-bf16`.

**Accounts.** On P1, one dedicated account runs setup, service and writer. The account holds the PRF keys, and vLLM's workers "listen on loopback without a secret" [up: `run/README.md:238`], so no other person or tenant has an account on P1. Python packages and Rust are installed per account [up: `AGENTS.md:14`].

### 2. The long-command contract

```
export NEMOFLASH_OUT=/absolute/path/to/out
mkdir -p "$NEMOFLASH_OUT/logs"
LOG="$NEMOFLASH_OUT/logs/$ID.log"
CMD='<command>'
python3 tools/manifest.py begin "$ID" --step <step> --machine P1 --fork-commit <sha> [--heavy] [--secret-log] -- sh -c "$CMD" || exit 1
nohup sh -c 'sh -c "$1"; code=$?
  printf "\nexit code %s\n" "$code" && printf "%s %s\n" "$2" "$code" > "$3"
' run "$CMD" "$ID" "$NEMOFLASH_OUT/runs/$ID/.exit" > "$LOG" 2>&1 &
python3 tools/manifest.py watch "$ID" --pid $! &
echo "started $ID"
```

Only after it has said `started`:

```
tail -n 2 "$LOG"
python3 tools/manifest.py end "$ID"  # after the wrapper writes .exit
```

- This is upstream's pattern [up: `AGENTS.md:18-23`] wrapped by `tools/manifest.py`, a new tool of this repository [ours].
- [ours] Put the whole command in `CMD`, including any `&&` or `;`. Only `begin` creates the run folder. If it refuses, stop without calling `end` for that ID.
- [ours] The command must wait for everything it starts. A child it leaves behind isn't tracked, and the run can close as `done` while that child still works.
- [ours] Run `begin` and the command in the same allocation. Use one absolute `NEMOFLASH_OUT` per machine across all checkouts. File locks cover only that directory. A heavy run requires an absolute path.
- [ours] `begin` refuses a GPU inventory that disagrees with [Slurm](https://slurm.schedmd.com/srun.html#OPT_SLURM_GPUS_ON_NODE) (accessed 2026-12-31). It checks `SLURM_GPUS_ON_NODE` first, then counts the IDs in `SLURM_STEP_GPUS` or `SLURM_JOB_GPUS`.
- [ours] For a custom log, set `LOG` to a new file name and pass `--log "$LOG"` to `begin` before `--`. Both the default and custom log must be absent at admission. The tracker keeps the chosen log's absolute path in a local `.log-path` file for every new run. `end` and `halt` refuse a different path.
- [ours] For the one-request experiment use `tools/time_stage.py` in place of the wrapper, sampler and `end`. Give `begin` the stage's `--log D/STAGE.log`, or the same file as `--private-log FILE` for setup and prove. The helper checks the log path, CPU count and source, allow-listed environment variables and exact command. It owns finalization until the capture ends. A failed launch with no child releases the reservation as `abandoned`.
- A sampler (`tools/manifest.py watch $ID --pid $!`, started after the `nohup` line, since `begin` runs before the command has a process) records peak RSS of the process tree and peak HBM per card every 10 s, from `/proc` and `nvidia-smi --query-gpu=memory.used`. A process that has ended but is not yet reaped counts as ended.
- [ours] The sampler sets `sampling_incomplete` before taking samples and clears it only on a clean exit. It keeps the flag if the process is already older than the greater of 10 seconds and the sampling interval, or if it cannot read RSS for a live process. A process that has exited leaves no gap.
- [ours] The sampler skips HBM on a run with no GPUs. After a failed HBM query it keeps recording RSS and retries HBM at the next interval. `tools/perf.py` omits both peaks while the flag is set. After the process has ended, `end` and `halt` wait up to 75 s for the sampler's last sample and refuse while it is still at work.
- [ours] `end` requires a newline-terminated `exit code N` as the log's last non-empty line and a matching `ID N` line in `.exit`. An inner command can print an exit code of its own. Only the wrapper writes `.exit`, after it writes the footer. `end` refuses a live tracked process, an active timing capture or a run that has already ended. `pipeline.py run --wait` checks the wrapper's status and records sampler failure before closing the manifest.
- [ours] If the command succeeds and only the sampler fails, `pipeline.py run --wait` reports the sampler failure and returns a nonzero status. The step is `done`, so dependent steps can proceed. The peaks remain incomplete.
- `begin` refuses a `setup` or `prove` run without `--heavy` and `--secret-log`. `abandon` closes the manifest of a command that never started, so that it doesn't hold the machine.
- **One heavy run per machine**, because "two don't fit in memory" [up: `AGENTS.md:18`]. Admission and sampler updates use a file lock under `out/runs`. Both running and resumed heavy runs hold the machine. The sampler records the PID, boot digest and process start ticks in a local `.process` file outside the manifest.

### 3. Manifest schema

The fields required by AGENTS.md are: the fork commit and upstream pin, the model revision, the hardware, the command, start and end time, peak RSS and HBM, exit code and last line. We add step, inputs and outputs by digest, cost, and links. The schema lives in `schemas/manifest.schema.json`:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://nemoflash.invalid/schemas/manifest.schema.json",
  "title": "NemoFlash run manifest",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "run_id", "step", "status", "heavy", "fork_commit", "upstream_pin",
               "model", "hardware", "command", "cwd", "started_at", "exit_code", "last_line",
               "peak_rss_bytes", "peak_hbm_bytes", "secret_log"],
  "properties": {
    "schema_version": {"const": 1},
    "run_id": {"type": "string", "pattern": "^[0-9]{8}T[0-9]{6}Z-P[1-3]-[a-z0-9-]+$"},
    "step": {"enum": ["machine-check", "convert", "plan", "lean-build", "lean-keep", "klq", "klr",
                      "spec-check", "emit", "make", "setup", "serve", "prove", "verify", "check",
                      "test", "suite", "unseen", "perf", "eval", "other"]},
    "status": {"enum": ["running", "done", "failed", "halted", "resumed", "abandoned"]},
    "heavy": {"type": "boolean"},
    "resumes": {"type": ["string", "null"], "description": "run_id this run continues in the same folder"},
    "fork_commit": {"type": "string", "pattern": "^[0-9a-f]{40}$"},
    "fork_dirty": {"type": "boolean"},
    "upstream_pin": {"type": "string", "pattern": "^[0-9a-f]{40}$"},
    "model": {
      "type": "object", "additionalProperties": false, "required": ["repo", "revision"],
      "properties": {
        "repo": {"type": "string"},
        "revision": {"type": "string", "pattern": "^[0-9a-f]{40}$|^none$"},
        "weights": {"enum": ["released", "drawn", "toy", "converted"]}
      }
    },
    "key": {"type": ["string", "null"], "description": "e.g. ultra-bf16, ultra-bf16-8K/to2K, mu-7"},
    "milestone": {"enum": ["M0", "M1", "M2", "M3", "M4", "M5", "M6"], "description": "SPEC §9; cost sums by it (section 8)"},
    "hardware": {
      "type": "object", "additionalProperties": false, "required": ["machine", "gpus", "host_ram_bytes", "cpu"],
      "properties": {
        "machine": {"enum": ["P1", "P2", "P3"]},
        "hostname_hash": {"type": "string"},
        "gpus": {"type": "array", "items": {
          "type": "object", "additionalProperties": false,
          "required": ["name", "memory_bytes", "ecc"],
          "properties": {"name": {"type": "string"}, "memory_bytes": {"type": "integer"},
                         "ecc": {"type": "boolean"}, "driver": {"type": "string"},
                         "uuid_hash": {"type": "string"}}}},
        "cuda": {"type": "string"},
        "cpu": {"type": "string"},
        "cores": {"type": "integer"},
        "allocated_cpus": {"type": "integer"},
        "cpu_count_source": {"enum": ["SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE", "SLURM_CPUS_PER_TASK", "affinity", "host"]},
        "host_ram_bytes": {"type": "integer"},
        "swap_bytes": {"type": "integer", "const": 0}
      }
    },
    "command": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    "env": {"type": "object", "additionalProperties": {"type": "string"},
            "description": "allow-listed variables only (PICK, JOBS, GB, GPUS, PROVE_BESIDE, KL, AHEAD, PLANNERS, NEMOFLASH_CARD_BYTES)"},
    "cwd": {"type": "string"},
    "started_at": {"type": "string", "format": "date-time"},
    "ended_at": {"type": ["string", "null"], "format": "date-time"},
    "wall_seconds": {"type": ["number", "null"]},
    "exit_code": {"type": ["integer", "null"]},
    "last_line": {"type": ["string", "null"]},
    "peak_rss_bytes": {"type": ["integer", "null"]},
    "sampling_incomplete": {"type": "boolean"},
    "peak_hbm_bytes": {"type": ["array", "null"], "items": {"type": "integer"}},
    "disk_bytes_written": {"type": ["integer", "null"]},
    "gpu_hours": {"type": ["number", "null"]},
    "cpu_core_hours": {"type": ["number", "null"]},
    "inputs": {"type": "array", "items": {"$ref": "#/$defs/artifact"}},
    "outputs": {"type": "array", "items": {"$ref": "#/$defs/artifact"}},
    "secret_log": {"type": "boolean", "description": "true if the log may hold secret-weight or SITE/private data"},
    "log_sha256": {"type": ["string", "null"], "pattern": "^[0-9a-f]{64}$"},
    "incident": {"type": ["string", "null"], "description": "incident id (section 6)"},
    "notes": {"type": "string"}
  },
  "$defs": {
    "artifact": {
      "type": "object", "additionalProperties": false, "required": ["name", "kind"],
      "properties": {
        "name": {"type": "string"},
        "kind": {"enum": ["checkpoint", "converted", "pk", "vk", "commitment", "text-digest",
                          "index-record", "lean-kept", "proof", "replies", "requests", "report", "other"]},
        "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "fp_digest": {"type": "string", "description": "digest as FlashProve prints it (not a sha256)"},
        "bytes": {"type": "integer"},
        "public": {"type": "boolean"}
      }
    }
  }
}
```

The schema does not hold paths inside `SITE/private`, PRF keys, tokens or addresses. VK and TEXT digests "aren't sha256 sums of files" [up: `run/README.md:58`], so they go in `fp_digest`. Manifests of [measured] numbers are copied into this repository under `runs/<run-id>.json`. They are small, and CI validates them (RFC 0014, `test_manifest.py`).

### 4. Runbooks

Each runbook lists, in order: machine, preconditions, command, resources [est unless cited], expected last line, resume, and failure handling.

**R0. Machine check (P1, P2).**
- *Commands.* `python3 start.py` ("what this machine can run" [up: `start.py:6`]), `nvidia-smi -q | grep -i ecc`, `swapon --show` (must be empty), `df -h out/`.
- *Upstream's machine.* "eight H100s of 80 GB with ECC on, 2 TB of memory, no swap, g++ 13, CUDA 13.4 with nvcc, CUTLASS 4.5" [up: `run/README.md:50`].
- *Ours.* P1 is the RFC 0003 machine.
- *Gate.* Route readiness lines are recorded in the manifest. Any ECC uncorrectable count above 0 blocks heavy runs (§6).

**R1. Build (P1).**
- *Commands.* `make -j CUTLASS=/path/to/cutlass build/prove` [up: `run/README.md:50`]; `python3 start.py build client verifier cpu gpu writer`.
- *Resources.* Light. One per fork commit.

**R2. Convert (P1 or P2).**
- *Command.* `./fp convert WEIGHTS DIR MODEL` [up: `guide/your-model.md:67`], or the convert step inside `start.py all`.
- *Preconditions.* The checkpoint at the pinned revision, with its sha256 list checked against Hugging Face (RFC 0004). transformers 4.57 in the prover venv [up: `run/README.md:35`].
- *Resources.* ≈ 1.1 TB out; hours; host RAM ≥ 1.2 TB [est].
- *Resume.* Same folder.

**R3. Plan (P2).**
- *Command.* `python3 run/kit.py plan PK --spec V` [up: `run/README.md:7`], or `./fp index MODEL CONSTRAINTS PAR KEYS --cards` on P1.
- *Resources.* 1.5–2.5 h, 150–300 GB per key (`docs/SPEC.md` §6.5) [est]. Upstream hidden-bf16: 55 min, 110 GB [up: `run/README.md:27-30`].
- *Expected.* Exit 0 and a pin printed [up: `RESULTS.md:46`].

**R4. Lean keep (P2).** RFC 0011 §2, steps 0–3 and 5–8, in order. One heavy call at a time; `lean.py build` "fills 32 GB … so run nothing beside it" [up: `run/README.md:154`].

**R5. Setup / commit (P1).**
- *Command.* `python3 run/setup.py CHECKPOINT PK SITE --log <file off-machine> --mark <other disk>` [up: `run/README.md:8,59`].
- *Resources.*
  - "setup asks 1,440 GiB" for hidden-bf16 [up: `run/README.md:27-30`]; Ultra ≈ 2–2.5 TB of disk per site [est] (RFC 0003);
  - each index 70 GB [up: `run/README.md:58`];
  - the commit ≈ 50 min [est].
- *Expected.* Setup "ends with both commitments and the digests VK and TEXT" [up: `run/README.md:58`].
- *Publication gate.* Nothing is published before the check has said yes to both commit proofs and a first batch on each open index, the safeguard has cleared a filler, the GPUs have passed a test, and each route has given a known batch the same proof [up: `run/README.md:61`].
- *Resume.* "A second call goes on behind the last step that ended, once a person has erased what a broken step left" [up: `run/README.md:58`]. The agent stops and asks; it never erases (§5).

**R6. Serve (P1).**
- *Commands.* `python3 run/service.py SITE SPOOL --pace SECONDS --seats 128` with `PROVE_BESIDE=1` (RFC 0012), and `python3 run/door.py SITE SPOOL` [up: `run/README.md:9-10`].
- *Stop.* Ctrl-C or SIGTERM "ends the service behind the turn, and a second one gives up the turn's proofs" [up: `run/README.md:70`].
- *Erasing.* `--hours` 24. While the service is down, `python3 erase.py SITE/private --watch` [up: `run/README.md:76`].

**R7. Prove (P1, without service).**
- *Commands.* `./fp run` then `./fp prove` on a request file, as in `tests/unseen.sh` [up: `tests/unseen.sh:33-35`]. Used for RFC 0015's timed runs.
- *Resources.* All eight cards and most host memory; one at a time.

**R8. Verify (any machine, as a client).**
- *Commands.* `run/call.py HOME open URL TOKEN WEIGHTS SAFEGUARD VK TEXT [--vouched WHO]`, `run/call.py HOME fetch`, then `python3 check.py HOME HOME/got/clients/NAME --show` [up: `run/README.md:11-13`].
- *Trusted inputs.* VK, commitments and TEXT come from `RELEASE.json` (RFC 0011), never from the provider [up: `AGENTS.md:30`].
- *Report.* Quote the call, the exit code and the last line in full. "`PASSED` means near the committed model" [up: `AGENTS.md:41`].

**Typical order at M3:** R0 → R1 → R2 → R3 → R4 (steps 0–3) → R5 → R4 (steps 5–6) → R6 with a 30-reply load → R8 → the one-byte flip (RFC 0014 rung 6).

### 5. Resumability

- [ours] Without a matching wrapper file and log footer the run stays active. The log time must fall between `begin` and the current time, allowing 20 ms for filesystem clock skew. If either check fails, confirm independently that the job and all its children have stopped, including any requeue. A PID check on another machine cannot establish that. Then run `python3 tools/manifest.py halt ID --confirmed-stopped`. If no log exists, explicitly add `--no-log`. The tool refuses a known live process or valid completion.
- [ours] For an older run with no log binding, default log or `.exit`, use `halt ID --confirmed-stopped --log FILE` with its original custom log. This records `halted` with unknown costs. An unbound custom log cannot establish completion.
- [ours] Use `end` for a complete log. If the timing helper died after command exit but before finalization, the persistent `.capture` marker makes manual `end` preserve the exit code while recording `halted`. The command returns a failure because the evidence is incomplete.
- [ours] For a missing or stale exit marker the interrupted manifest retains its peaks and any log digest. It records `halted`, the time of the operator's decision and null exit code, duration and costs. This releases the machine in the tracker. It neither certifies a step nor authorizes a restart. The operator must resolve any site incident first.
- A stopped run resumes by calling the same command on the same folder [up: `AGENTS.md:25`]. [ours] The pipeline refuses automatic resumption of a halted step. After incident resolution, for an operation that supports resuming, repeat §2 by hand with a fresh ID and log. Add `--resumes OLD_ID` before `--` in `manifest.py begin` and leave the site, command and provider state paths unchanged. The new status is `resumed`. Use a fresh capture for `time_stage.py`. Its evidence requires a running, unresumed manifest.
- [ours] For a pipeline step change only the timestamp in the ID. Keep the entire `-MACHINE-NAME` suffix, including every hyphen. For `P2:r3-plan`, use `manifest.py id --machine P2 --step r3-plan` with no `--target`. The manifest's `begin --step plan` stays the same. The pipeline picks the latest `started_at` among runs with that exact suffix.
- **Never delete a run folder.** If a step names a folder that a broken step left, stop and ask the user: "It can hold secret keys and unchecked proofs" [up: `AGENTS.md:25`].
- Never use `rm`, `chmod`, `chown` or `sudo` to get past an error [up: `AGENTS.md:29`].
- `SITE/private` is never copied, backed up or restored. "Never copy it or put an older state back: proofs would then show the weights" [up: `run/README.md:59`]. Backups therefore cover `out/runs`, `out/logs` (subject to §7), PKs and public outputs only.

### 6. Incidents

| Incident | Detection | Immediate action | Follow-up |
|---|---|---|---|
| **FALSE** (exit 4) from any test or verifier | exit code | Stop all runs; keep every file; no retry | Soundness review (soundness-reviewer agent and a human); RFC 0014 flake policy item 1; disclose upstream if it reproduces on the pin |
| **HALTED** | `SITE/private/HALTED` says why: a refused proof, a lost mask, a crash or a silent writer [up: `run/README.md:74`] | Do not remove HALTED; do not change `--log` [up: `AGENTS.md:31`]; record the reason and run ID in the incident report without private details. For a complete exit marker use `end` and preserve the actual exit status. For an interruption see §5. A manifest status never clears the site incident | A human reads the cause. HALTED/REFUSED "may go once the cause is mended" [up: `run/README.md:76`], and only by a maintainer |
| **OOM** (kernel OOM-kill or CUDA OOM) | exit code, `dmesg`, peaks in the manifest | Leave the folder; do not start a second run | Compare peaks with RFC 0009's plan; fix by fit/room or a larger machine, never by deleting state; then resume |
| **ECC** (uncorrectable or row-remap pending) | `nvidia-smi -q -d ECC,ROW_REMAPPER`, `dmesg` Xid 48/63/64/94/95 | Stop heavy runs on P1; mark affected manifests `incident` | Reset or replace the card; re-run the GPU test of R5's publication gate; results from the affected window are invalid unless re-verified |
| **Disk full** | `df`, write errors | Stop; free only non-run files (caches, old builds) | Re-plan the disk budget (RFC 0003) |
| **Silent writer** | service halts after 30 min plus the longest reply [up: `run/README.md:74`] | As HALTED | RFC 0012 V3 or V7 |

Each incident gets `incidents/<date>-<slug>.md` in this repository: timeline, manifests, cause, fix, and whether any published number was affected. Secret log content is never pasted into it.

### 7. Logs and retention

- **Secret logs.** Logs of runs on secret weights, or that read `SITE/private`, are secret [up: `AGENTS.md:32`]. They stay on P1 or P2 under the run account, are never committed, and are read by an agent only with the user's permission.
  - Our phase-1 sites use the public Ultra checkpoint, so their weights are not secret. Their PRF keys and `SITE/private` still are.
  - We set `secret_log: true` for every R5, R6 and R7 run.
- **Retention.**
  - Public-run logs: kept for 1 year.
  - Secret logs: until the site ends, then erased with the site.
  - Manifests: forever.
  - Upstream's `--hours 24` erasure of asks, replies and proofs is left at its default [up: `run/README.md:76`].
- **Digests.** `log_sha256` in the manifest lets a later reader check that an archived public log is the one the run wrote.

### 8. Cost tracking

- [ours] `gpu_hours` = wall hours × cards held. `cpu_core_hours` = wall hours × logical CPUs allocated to this run. Operation time starts at `begin` and ends at the final log write (the exit marker) or at child exit for `time_stage.py`. Keep the original log and its modification time intact. Delays before calling `end` do not count. Scheduler billing and the monotonic command measurement are separate. `hardware.cores` records the host size. `hardware.allocated_cpus` and `hardware.cpu_count_source` record the count used for cost. `JOBS` controls parallelism. Older records without the pair retain their original accounting.
- [ours] Use [Slurm’s CPU count for the current step on this node](https://slurm.schedmd.com/srun.html#OPT_SLURM_CPUS_ON_NODE) (`SLURM_CPUS_ON_NODE`, accessed 2026-12-31), then the job’s count on one node (`SLURM_JOB_CPUS_PER_NODE`). If both are absent, estimate from `SLURM_CPUS_PER_TASK` for a single task. Multiple tasks require a node count. Without these Slurm counts, estimate from process affinity, then host CPU count. A cgroup quota can be lower than either, so this estimate may overstate CPU-hours. Check `cpu_count_source` before using it for billing.
- `tools/manifest.py cost` sums them by milestone and step into `ops/COSTS.md`. [ours] Count a run ID only once across live and archived records. If copies disagree on accounting, resolve the conflict before reporting totals.
- **Budget** (`docs/SPEC.md` §9, RFC 0003 §9): ≈ 1 P1-week at M0, 0.5 at M1, 2–3 at M3, 2 at M4, 1 at M5, 0.5 at M6, i.e. ≈ 7–8.5 P1-weeks ≈ 9,400–11,400 GPU-hours, plus 25% contingency [est].
- A milestone that reaches 80% of its GPU budget triggers a review before more runs. [ours] The table flags runs with unknown costs. Reconcile them against scheduler accounting before using these totals for a budget decision. Until then use the interval from start to confirmed stop times allocated GPUs as a conservative upper bound for an interrupted single allocation.

### 9. Publication with digests

Public artifacts:
- VK;
- both commitments;
- the TEXT digest;
- index-record seals;
- `lean.sums` and `plans.sums` lines;
- proofs and replies of the evaluation sites;
- performance and evaluation results;
- manifests.

For each artifact:
1. Compute the sha256, or the FlashProve digest where the format defines one.
2. Record it in the producing run's `outputs`.
3. Add it to `RELEASE.json` (RFC 0011 §4).
4. Upload it to the release (Git LFS or a release asset; never into git for files over 10 MB).
5. Sign `RELEASE.json`.

A reader verifies any artifact by digest against the signed `RELEASE.json`, then the producing manifest, then the fork commit and pins. `SITE/text` "and TEXT name the model, so only clients get them" in upstream's provider setting [up: `run/README.md:59`]. For our public Ultra sites the model is public, and we publish TEXT's digest.

## Soundness, hiding and trust impact

- **Soundness.** None directly. These procedures protect soundness by keeping trusted inputs away from the provider (R8) and by treating FALSE as an incident.
- **Hiding.** The rule against copying `SITE/private` [up: `run/README.md:59`] is what keeps the proofs hiding; this RFC makes it operational.
- **Trust.** Manifests are claims by us, not proofs. They make our numbers auditable, not trustworthy by themselves.
- [ours] Interruption and allocation records change only the operator's accounting. **No proof, constraint, key or Lean definition changes.** No new keep, seal, klq or spec-check run is required. An interrupted record cannot satisfy a completion gate.

## Resource impact

- `tools/manifest.py`, plus the schema and its test: ≈ 2 person-days.
- Run-time overhead: one sampler at 0.1 Hz, negligible.
- Storage: manifests ≈ 10 KB each.

## Test and acceptance plan

- **M0.**
  - `schemas/manifest.schema.json` and `tools/manifest.py` exist.
  - `test_manifest.py` validates a fixture and rejects five malformed ones (missing field, bad hash, swap ≠ 0, secret path in the command, unknown step).
  - [ours] Run `python3 -m unittest discover -s tests -p test_manifest.py -v` on Linux. A missing exit marker must hold the machine until explicit recovery. A live tracked process must prevent `end`, `halt` and `abandon` even after a sampler failure. A 64-CPU allocation on a 192-CPU host must charge 64 CPU-hours per hour.
  - R0 and R1 are run on P1 with manifests.
  - Upstream's route 5 on Super (M0's gate) is run under R5 to R8, and every [measured] number from it cites a manifest.
- **Each later milestone.** All of its runs have manifests, and `ops/COSTS.md` is updated.

**Status (2026-12-20).** `schemas/manifest.schema.json` (§3's block, which `tests/test_manifest.py` checks is the same) and `tools/manifest.py` (`id`, `begin`, `watch`, `end`, `validate`, `cost`) exist. The validator is dependency-free and refuses schema keywords it doesn't read. `test_manifest.py` validates a fixture, rejects the five malformed manifests above and nine more, and runs a manifest's life on a short command [ours]. Notes from writing it:
- A run ID's middle part is a free label: §1's example `…-P1-commit-ultra-bf16` names no step value (a commit is the step `setup`).
- `cost` sums by milestone, machine and step. It lists unknown costs and estimated allocation counts separately.
- R0 and R1 are not run.

## Alternatives considered

- **An experiment tracker (MLflow, W&B).** It adds a service with network egress from P1, where secret logs live. A JSON manifest plus git is enough and stays offline.
- **Containers for every run.** That would help reproducibility, but upstream's builds and venvs assume per-account installs [up: `AGENTS.md:14`]. We pin by commit and venv lockfiles instead.

## Risks and open questions

- **Q1.** Are HBM peaks sampled at 10 s enough to catch short spikes before an OOM? Upstream's own fits can fill a card "to its last MB" [up: `guide/performance.md:16`]. The fallback is 1 s sampling during R5 and R7.
- **Q2.** Who may remove HALTED on our test sites? Proposal: two maintainers, recorded in the incident file.
- **R1.** Human error under time pressure: deleting a folder to "start clean". Mitigations: the contract in §2, AGENTS.md's rule, and the `full-size-run` skill.

## Implementation status

[measured] The 24 December one-reply archive contains manifests for P1 and P2. These historical records live with the proofs and are outside the cost tool’s default directories. In `records/one-reply/verify.json` (run `20261224T155553Z-P2-verify-ultra-JOB-2`, job number redacted, log `records/one-reply/verify.log`), the 28.0 s operation was charged at 192 host CPUs. `operator-client.json` records 64 allocated CPUs. [est] The corrected estimate is 28.0 × 64 / 3,600 ≈ 0.498 allocated CPU-hours. The archive retains the original 1.493. The verifier command itself took 25.648 s (`verify.timing.json`).
- Manifests gain an optional `milestone` (M0 to M6), and `tools/manifest.py cost` sums by it.
- `tools/pipeline.py` holds SPEC §9's steps as one table: machine, needs, command, budget, expectation and issue. It reads manifests to say which steps are done, ready or blocked. `run` wraps the long-command contract and refuses a heavy step without `--confirm MACHINE:NAME` [ours: `tests/test_pipeline.py`].
- `ops/RUNBOOKS.md` is generated from that table, and `ops/site.example.json` lists the site words.

## References

- [docs/SPEC.md](../docs/SPEC.md) §3.3, §6.6, §8, §9
- [AGENTS.md](../AGENTS.md) (long-running commands, manifest fields)
- [RFC 0003](0003-hardware-platform.md), [RFC 0009](0009-prover-memory-plan.md), [RFC 0011](0011-lean-keep-listing-and-trust.md), [RFC 0012](0012-serving-with-vllm.md), [RFC 0014](0014-test-strategy.md), [RFC 0015](0015-performance-targets.md)
- upstream: `AGENTS.md`, `run/README.md` (steps, Provider, Faults, Erasing), `start.py`
