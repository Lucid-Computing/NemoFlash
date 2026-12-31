#!/usr/bin/env python3
"""The phase-1 pipeline: RFC 0016's runbooks R0-R8 as one ordered, resumable plan over manifests.

Each step names its runbook, machine, manifest step, whether it takes the machine (heavy),
the steps it needs, its command (upstream's words, cited in the RFC it comes from), its budget,
the last line to expect, how to resume and what to do on failure. A target is an ordered set
of steps: m0 (Super baseline), m3 (ultra-bf16 at 1K, first light) and m5 (the 8K set).

  python3 tools/pipeline.py plan --target m3 [--site ops/site.json]     the steps in order, with commands
  python3 tools/pipeline.py status --target m3                          done / failed / running / ready / blocked, from manifests
  python3 tools/pipeline.py next --target m3                            the first step whose needs are done
  python3 tools/pipeline.py run STEP --target m3 --site FILE --fork-commit SHA [--confirm STEP]
                                                                        begin a manifest, start the command under nohup
                                                                        with a log, start the sampler; heavy steps need
                                                                        --confirm with the step's own name
  python3 tools/pipeline.py runbooks > ops/RUNBOOKS.md                  the runbooks, from the same table
  python3 tools/pipeline.py flip SRC DST [--offset N]                   copy a proof and flip one byte (RFC 0014 rung 6)

Rules it keeps (AGENTS.md, RFC 0016 §2, §5): one heavy run per machine (manifest.py begin refuses);
never deletes, erases or overwrites a folder or file; a step whose needs are not done is refused;
a heavy step runs only when the caller names it with --confirm (full-size runs cost real money and
start only when the task names them). Status is read from manifests alone: a step is done when its
latest manifest is `done` with exit code 0. Nothing here has run on P1, P2 or P3.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import string
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import manifest  # noqa: E402

OUT = Path(os.environ.get("NEMOFLASH_OUT", "out"))


@dataclass(frozen=True)
class Step:
    name: str            # label in run IDs: <stamp>-<machine>-<name>
    runbook: str         # R0..R8 (RFC 0016 §4), or a test rung
    machine: str         # P1, P2, P3
    step: str            # the manifest's step enum
    heavy: bool
    needs: tuple[str, ...]
    command: str         # a template over the site's words; "" if upstream gives no exact form
    budget: str          # [est] or [up] as the RFC gives it
    expect: str          # the last line to expect, in words
    resume: str
    failure: str
    milestone: str
    issue: int           # tracker issue
    secret_log: bool = False
    key: str | None = None
    weights: str = "released"
    notes: str = ""


RESUME_SAME = "Call the same command on the same folder; the new manifest gets --resumes <old run ID> (RFC 0016 §5)."
RESUME_STOP = "Stop and ask a person: a broken step's folder may hold secret keys and unchecked proofs; never delete it (upstream AGENTS.md, RFC 0016 §5)."
FAIL_LOG = "Read the log first; quote the call, the exit code and the full last line; one retry only for an environmental cause (RFC 0014 flake policy)."
FAIL_FALSE = "Exit 4 (FALSE) is a soundness incident: stop all runs, keep every file, no retry (RFC 0016 §6)."

_R0 = ("python3 start.py && nvidia-smi -q -d ECC,ROW_REMAPPER && test -z \"$(swapon --show)\" && df -h {out}",
       "light; minutes", "start.py's route lines; no uncorrectable ECC; swap empty")
_R1 = "make -j CUTLASS={cutlass} build/prove && python3 start.py build client verifier cpu gpu writer"

STEPS: dict[str, list[Step]] = {
    "m0": [
        Step("r0-check", "R0", "P1", "machine-check", False, (), _R0[0], _R0[1], _R0[2], RESUME_SAME, "ECC uncorrectable > 0 blocks heavy runs (RFC 0016 §6)", "M0", 16),
        Step("r0-check", "R0", "P2", "machine-check", False, (), _R0[0], _R0[1], _R0[2], RESUME_SAME, "As P1", "M0", 16),
        Step("r1-build", "R1", "P1", "other", False, ("P1:r0-check",), _R1, "light; once per fork commit", "exit code 0", RESUME_SAME, FAIL_LOG, "M0", 16),
        Step("rung2-quick", "rung 2", "P2", "test", True, ("P2:r0-check",), "python3 start.py test",
             "[up] up to 30 min on 12 cores, 8 GB (tests/README.md:5)", "exit code 0; every MISSING/skip with its reason", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M0", 17),
        Step("rung2-slow", "rung 2", "P2", "test", True, ("P2:rung2-quick",), "python3 start.py test slow",
             "[up] about 16 h, 64 GB (tests/README.md:6); run job by job with PICK", "exit code 0", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M0", 17),
        Step("route5-super", "R2-R8", "P1", "other", True, ("P1:r1-build",), "python3 start.py all {super_checkpoint} {site} --spec hidden-bf16",
             "[up] hours on 8 GPUs (start.py:10); hidden-bf16 plan 55 min, 110 GB (run/README.md:27-30)", "a client's yes: PASSED, with Lean",
             RESUME_STOP, FAIL_FALSE + " " + FAIL_LOG, "M0", 18, secret_log=True, key="hidden-bf16",
             notes="The M0 gate: throughput by RFC 0015's protocol, within 15% of 627 tok/s/H100 scaled to H200"),
    ],
    "m3": [
        Step("r0-check", "R0", "P1", "machine-check", False, (), _R0[0], _R0[1], _R0[2], RESUME_SAME, "ECC uncorrectable > 0 blocks heavy runs (RFC 0016 §6)", "M3", 16),
        Step("r0-check", "R0", "P2", "machine-check", False, (), _R0[0], _R0[1], _R0[2], RESUME_SAME, "As P1", "M3", 16),
        Step("r1-build", "R1", "P1", "other", False, ("P1:r0-check",), _R1, "light; once per fork commit", "exit code 0", RESUME_SAME, FAIL_LOG, "M3", 16),
        Step("pin-check", "RFC 0004 test 8", "P1", "check", False, ("P1:r0-check",),
             "cd {checkpoint} && sha256sum -c {nemoflash}/configs/ultra-checkpoint.sha256",
             "[est] reads 1.02 TiB once; tens of minutes", "225 shards and 7 files OK", RESUME_SAME,
             "A mismatch is never mended in place: download the revision again into a new folder", "M3", 22),
        Step("r2-convert", "R2", "P1", "convert", True, ("P1:r1-build", "P1:pin-check"),
             "./fp convert {checkpoint} {converted} {model}",
             "[est] ~1.1 TB out; hours; host RAM >= 1.2 TB (RFC 0016 R2)", "exit code 0", RESUME_SAME, FAIL_LOG, "M3", 52, key="ultra-bf16"),
        Step("r4-lean-build", "R4", "P2", "lean-build", True, ("P2:r0-check",), "python3 run/lean.py build",
             "[up] 3 h on 46 cores, 38 GB, 45 GB disk; run nothing beside it (run/README.md:154)", "exit code 0; the pins printed", RESUME_SAME, FAIL_LOG, "M3", 53),
        Step("r3-plan", "R3", "P2", "plan", True, ("P2:r4-lean-build",), "python3 run/kit.py plan {pk} --spec {spec}",
             "[est] 1.5-2.5 h, 150-300 GB (RFC 0010 §5)", "exit code 0 and a pin printed (RESULTS.md:46)", RESUME_SAME, FAIL_LOG, "M3", 52, key="ultra-bf16"),
        Step("r4-keep", "R4", "P2", "lean-keep", True, ("P2:r3-plan",), "python3 run/lean.py keep {pk} --own --hiding",
             "[est] <= 3 h, <= 200 GiB (RFC 0011 §2 step 2)", "exit code 0; the last line names the key", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M3", 53, key="ultra-bf16"),
        Step("r4-klq", "R4", "P2", "klq", True, ("P2:r4-keep",), "",
             "[est] <= 3 h, <= 200 GiB (RFC 0011 §2 step 3)", "exit code 0; the last line names the key", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M3", 53, key="ultra-bf16",
             notes="RFC 0011 §2 step 3 names klq on the plans but not its call; take it from `python3 run/lean.py -h` on the fork before the run"),
        Step("r5-setup", "R5", "P1", "setup", True, ("P1:r2-convert", "P2:r4-klq"),
             "python3 run/setup.py {checkpoint} {pk} {site} --pinned {nemoflash}/configs/ultra-checkpoint.sha256 --log {log_off_machine} --mark {mark}",
             "[est] ~2-2.5 TB disk a site; commit ~50 min (RFC 0016 R5)", "both commitments and the digests VK and TEXT (run/README.md:58)",
             RESUME_STOP, FAIL_LOG, "M3", 52, secret_log=True, key="ultra-bf16",
             notes="--pinned is NemoFlash's (fork series 2); publish nothing before run/README.md:61's checks"),
        Step("r4-keep-records", "R4", "P2", "lean-keep", True, ("P1:r5-setup",),
             "python3 run/lean.py keep {pk} --own --index-records {site}/public/keep --hiding",
             "[est] <= 1 h (RFC 0011 §2 step 5)", "exit code 0; the last line names the key", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M3", 53, key="ultra-bf16"),
        Step("make", "R4", "P2", "make", True, ("P2:r4-keep-records",), "python3 run/kit.py make {pk} {site}/public {vk}",
             "[est] <= 1 h (RFC 0011 §2 step 6)", "exit code 0 (audit, proof size, verifier programs, index records)", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M3", 53, key="ultra-bf16"),
        Step("r6-serve", "R6", "P1", "serve", True, ("P2:make",),
             "PROVE_BESIDE=1 python3 run/service.py {site} {spool} --pace {pace} --seats 128",
             "[est] all eight cards; ~2.2 TB host steady (RFC 0009 §4)", "runs until stopped; Ctrl-C ends behind the turn (run/README.md:70)",
             RESUME_STOP, "HALTED: never remove it or change --log; a person reads the cause (RFC 0016 §6)", "M3", 55, secret_log=True, key="ultra-bf16"),
        Step("r8-verify", "R8", "P2", "verify", False, ("P1:r6-serve",),
             "python3 run/call.py {home} open {url} {token} {weights_commitment} {safeguard} {vk} {text} --vouched {voucher} && python3 run/call.py {home} fetch && python3 check.py {home} {home}/got/clients/{client} --show",
             "light", "PASSED ... with Lean, on >= 30 replies (S1)", RESUME_SAME,
             "VK, commitments and TEXT come from RELEASE.json, never from the provider (RFC 0011 T3). " + FAIL_FALSE, "M3", 55),
        Step("flip-check", "rung 6", "P2", "check", False, ("P2:r8-verify",),
             "python3 tools/pipeline.py flip {proof} {flipped} && python3 check.py {home} {flipped} --show",
             "light", "NO (a flipped byte must be refused)", RESUME_SAME,
             "A yes here is a soundness incident: " + FAIL_FALSE, "M3", 55, notes="Runs on a copy, never on the run folder"),
    ],
    "m5": [
        Step("r3-plan-8k", "R3", "P2", "plan", True, (), "python3 run/kit.py plan {pk8k} --spec {spec8k}",
             "[est] ~8-10 P2-hours for four length keys (RFC 0010 §5)", "exit code 0 and the pins printed", RESUME_SAME, FAIL_LOG, "M5", 61, key="ultra-bf16-8K"),
        Step("r4-keep-8k", "R4", "P2", "lean-keep", True, ("P2:r3-plan-8k",), "python3 run/lean.py keep {pk8k} --own --hiding",
             "[est] four keeps, <= 3 h and <= 200 GiB each (RFC 0011 §2)", "exit code 0 for each length key", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M5", 61, key="ultra-bf16-8K"),
        Step("r4-klr-8k", "R4", "P2", "klr", True, ("P2:r4-keep-8k",), "",
             "[up] 8K hidden length keys' klr 2,422-2,536 s, 67-69 GiB (lean/RUNS.md:102-107)", "exit code 0", RESUME_SAME, FAIL_FALSE + " " + FAIL_LOG, "M5", 61, key="ultra-bf16-8K",
             notes="klr's call for a set: take it from `python3 run/lean.py -h` on the fork"),
        Step("r5-setup-8k", "R5", "P1", "setup", True, ("P2:r4-klr-8k",),
             "python3 run/setup.py {checkpoint} {pk8k} {site8k} --pinned {nemoflash}/configs/ultra-checkpoint.sha256 --log {log_off_machine} --mark {mark}",
             "[est] ~6-7 TB with the 8K set and links (RFC 0009 §5)", "both commitments and the digests VK and TEXT", RESUME_STOP, FAIL_LOG, "M5", 61, secret_log=True, key="ultra-bf16-8K"),
    ],
}


def steps(target: str) -> list[Step]:
    if target not in STEPS:
        raise SystemExit(f"pipeline: no target {target!r}; targets: {', '.join(STEPS)}")
    return STEPS[target]


def ident(s: Step) -> str:
    return f"{s.machine}:{s.name}"


def check_table() -> list[str]:
    """Consistency of the table: unique steps, needs that exist and come earlier, enums the schema knows."""
    schema = json.loads(manifest.SCHEMA.read_text())
    enum = schema["properties"]["step"]["enum"]
    errors = []
    for target, ss in STEPS.items():
        seen: set[str] = set()
        for s in ss:
            if ident(s) in seen:
                errors.append(f"{target}: {ident(s)} twice")
            if s.step not in enum:
                errors.append(f"{target}: {ident(s)} has step {s.step!r}, not in the manifest schema")
            for n in s.needs:
                if n not in seen:
                    errors.append(f"{target}: {ident(s)} needs {n}, which is not an earlier step")
            if s.machine not in ("P1", "P2", "P3"):
                errors.append(f"{target}: {ident(s)} on {s.machine}")
            if not s.command and not s.notes:
                errors.append(f"{target}: {ident(s)} has no command and no note saying why")
            seen.add(ident(s))
    return errors


def words(template: str) -> list[str]:
    return [f for _, f, _, _ in string.Formatter().parse(template) if f]


def render(template: str, site: dict) -> tuple[str, list[str]]:
    """The command with the site's words filled in; missing words stay as <word> and are returned."""
    site = {"nemoflash": str(ROOT), "out": str(OUT), **site}
    missing = [w for w in words(template) if w not in site]
    return template.format(**{w: site.get(w, f"<{w}>") for w in words(template)}), missing


def manifests() -> list[dict]:
    found = []
    for d in (OUT / "runs", ROOT / "runs"):
        for p in sorted(d.glob("**/*.json")) if d.exists() else []:
            try:
                m = json.loads(p.read_text())
            except ValueError:
                continue
            if isinstance(m, dict) and m.get("schema_version") == 1 and "run_id" in m:
                found.append(m)
    return found


def state(s: Step, ms: list[dict]) -> str:
    """The latest manifest of the step decides: done (exit 0), failed, halted, running; else pending."""
    mine = [m for m in ms if m["run_id"].endswith(f"-{s.machine}-{s.name}")]
    if not mine:
        return "pending"
    last = max(mine, key=lambda m: manifest.datetime.fromisoformat(m["started_at"].replace("Z", "+00:00")))
    st = last.get("status")
    if st == "done" and last.get("exit_code") == 0:
        return "done"
    if st in ("running", "resumed"):
        return "running"
    return {"halted": "halted", "abandoned": "abandoned"}.get(st, "failed")


def statuses(target: str, ms: list[dict] | None = None) -> list[tuple[Step, str]]:
    ms = manifests() if ms is None else ms
    done = {ident(s) for s in steps(target) if state(s, ms) == "done"}
    out = []
    for s in steps(target):
        st = state(s, ms)
        if st == "pending":
            st = "ready" if all(n in done for n in s.needs) else "blocked"
        out.append((s, st))
    return out


def cmd_plan(a) -> int:
    site = json.loads(Path(a.site).read_text()) if a.site else {}
    for i, s in enumerate(steps(a.target), 1):
        command, missing = render(s.command, site) if s.command else ("(no exact form upstream; see note)", [])
        print(f"{i:2}. {s.runbook:7} {ident(s):22} {'heavy' if s.heavy else 'light':5} {s.milestone} #{s.issue}")
        print(f"    needs   {', '.join(s.needs) or '-'}")
        print(f"    run     {command}")
        if missing:
            print(f"    fill    {', '.join(missing)}")
        print(f"    budget  {s.budget}")
        print(f"    expect  {s.expect}")
        if s.notes:
            print(f"    note    {s.notes}")
    return 0


def cmd_status(a) -> int:
    for s, st in statuses(a.target):
        print(f"{st:9} {ident(s):22} {s.runbook}")
    return 0


def cmd_next(a) -> int:
    for s, st in statuses(a.target):
        if st == "ready":
            print(ident(s))
            return 0
    print("nothing ready" if any(st != "done" for _, st in statuses(a.target)) else "all done")
    return 0


def find(target: str, name: str) -> Step:
    hits = [s for s in steps(target) if ident(s) == name or (s.name == name and ":" not in name)]
    if len(hits) != 1:
        raise SystemExit(f"pipeline: {name!r} names {len(hits)} steps of {target}; give MACHINE:STEP")
    return hits[0]


def cmd_run(a) -> int:
    s = find(a.target, a.step)
    st = dict((ident(x), y) for x, y in statuses(a.target))[ident(s)]
    if st == "done":
        print(f"pipeline: {ident(s)} is done; a new run is a new step, not a repeat", file=sys.stderr)
        return 1
    if st == "blocked":
        print(f"pipeline: {ident(s)} needs {', '.join(n for n in s.needs if dict((ident(x), y) for x, y in statuses(a.target))[n] != 'done')} first", file=sys.stderr)
        return 1
    if st in ("running", "halted"):
        print(f"pipeline: {ident(s)} is {st}; a person decides what follows (RFC 0016 §5-§6)", file=sys.stderr)
        return 1
    if s.heavy and a.confirm != ident(s):
        print(f"pipeline: {ident(s)} is heavy; it starts only when the task names it: --confirm {ident(s)}", file=sys.stderr)
        return 1
    if not s.command:
        print(f"pipeline: {ident(s)} has no exact command: {s.notes}", file=sys.stderr)
        return 3
    site = json.loads(Path(a.site).read_text()) if a.site else {}
    command, missing = render(s.command, site)
    if missing:
        print(f"pipeline: the site file lacks {', '.join(missing)}", file=sys.stderr)
        return 3
    cwd = Path(a.cwd or ".")
    if not cwd.is_dir() or not os.access(cwd, os.X_OK):
        print(f"pipeline: cannot enter working directory {cwd}", file=sys.stderr)
        return 3
    cwd = cwd.resolve()
    run_id = f"{manifest.datetime.now(manifest.timezone.utc):%Y%m%dT%H%M%SZ}-{s.machine}-{s.name}"
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    begin = ["begin", run_id, "--cwd", str(cwd), "--step", s.step, "--fork-commit", a.fork_commit, "--milestone", s.milestone,
             "--weights", s.weights] + (["--heavy"] if s.heavy else []) + (["--secret-log"] if s.secret_log else []) \
        + (["--key", s.key] if s.key else []) + (["--resumes", a.resumes] if a.resumes else []) + ["--", "sh", "-c", command]
    if rc := manifest.main(begin):
        return rc
    log = OUT / "logs" / f"{run_id}.log"
    with open(log, "x") as f:  # "x": never overwrite a log
        wrapper = ('sh -c "$1"; code=$?; printf "\\nexit code %s\\n" "$code" && '
                   'printf "%s %s\\n" "$2" "$code" > "$3"')
        marker = manifest.path_of(run_id).with_name(".exit").resolve()
        p = subprocess.Popen(["nohup", "sh", "-c", wrapper, "pipeline", command, run_id, marker], stdout=f, stderr=subprocess.STDOUT,
                             cwd=cwd, start_new_session=True)
    w = subprocess.Popen([sys.executable, str(ROOT / "tools" / "manifest.py"), "watch", run_id, "--pid", str(p.pid)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                         env=dict(os.environ, NEMOFLASH_OUT=str(OUT.resolve())))
    print(f"{run_id}: pid {p.pid}, sampler {w.pid}, log {log}")
    print(f"poll: tail -n 2 {log}    end: python3 tools/manifest.py end {run_id}")
    if a.wait:
        wrapper_code = p.wait()
        sampler = w.wait()
        if sampler:
            with manifest.locked():
                manifest.write(manifest.read(run_id) | {"sampling_incomplete": True})
        if wrapper_code:
            print(f"pipeline: {run_id} wrapper exited with {wrapper_code}", file=sys.stderr)
            return wrapper_code
        result = manifest.main(["end", run_id]) or manifest.read(run_id)["exit_code"]
        if sampler and not result:
            print(f"pipeline: sampler exited with {sampler}. Peaks are incomplete. "
                  f"{run_id} is done and dependent steps can proceed.", file=sys.stderr)
        return result or sampler
    return 0


def cmd_runbooks(a) -> int:
    sys.stdout.write(runbooks())
    return 0


def runbooks() -> str:
    out = ["# Runbooks", "",
           "Generated by `python3 tools/pipeline.py runbooks` from the table in `tools/pipeline.py` (RFC 0016 §4); "
           "`tests/test_pipeline.py` fails if this file and the table differ. Commands are upstream's words as the RFCs cite them; "
           "`{word}` is filled from a site file. Budgets are [est] unless tagged [up]. Check the run manifests for actual outcomes.", "",
           "Use one absolute `NEMOFLASH_OUT` directory per machine for all operators and checkouts. "
           "Begin and run the command inside the same allocation.", "",
           "Every step runs under the long-command contract (RFC 0016 §2): `manifest.py begin`, `nohup …` with a log footer and a matching `.exit` file, "
           "`manifest.py watch --pid`, `manifest.py end`. One heavy run per machine. Never delete a run folder, never remove HALTED, "
           "never copy `SITE/private`. Report the call, its exit code and the full last line.", "",
           "Choose any custom log with `begin --log FILE` before the file exists. "
           "For a missing wrapper file, first confirm that the job and its children have stopped. "
           "Then `python3 tools/manifest.py halt ID --confirmed-stopped` records an interruption with unknown cost. "
           "Pass `--no-log` if no log exists. This releases the machine in the tracker only. "
           "The pipeline refuses a halted step even with `--resumes`. Follow RFC 0016 §5–6 for manual recovery. "
           "Change only the timestamp in the ID and keep the exact `-MACHINE-NAME` suffix.", ""]
    for target, ss in STEPS.items():
        out += [f"## Target {target}", "", "| # | Step | Runbook | Machine | Heavy | Needs | Issue |", "|---|---|---|---|---|---|---|"]
        out += [f"| {i} | `{s.name}` | {s.runbook} | {s.machine} | {'yes' if s.heavy else 'no'} | {', '.join(f'`{n}`' for n in s.needs) or '-'} | #{s.issue} |"
                for i, s in enumerate(ss, 1)]
        out.append("")
        for i, s in enumerate(ss, 1):
            out += [f"### {target}.{i} `{ident(s)}` ({s.runbook})", "",
                    f"- **Command:** `{s.command}`" if s.command else "- **Command:** none written: " + s.notes,
                    f"- **Manifest:** step `{s.step}`, milestone {s.milestone}" + (f", key `{s.key}`" if s.key else "") + (", secret log" if s.secret_log else ""),
                    f"- **Budget:** {s.budget}", f"- **Expect:** {s.expect}", f"- **Resume:** {s.resume}", f"- **On failure:** {s.failure}"]
            if s.notes and s.command:
                out.append(f"- **Note:** {s.notes}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def cmd_flip(a) -> int:
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        print(f"pipeline: {dst} exists; flip writes a new file only", file=sys.stderr)
        return 1
    if src.resolve() == dst.resolve() or "private" in dst.parts:
        print("pipeline: flip writes a copy, never into a site or over its source", file=sys.stderr)
        return 1
    data = bytearray(src.read_bytes())
    if not data:
        print(f"pipeline: {src} is empty", file=sys.stderr)
        return 1
    i = a.offset if a.offset is not None else len(data) // 2
    data[i % len(data)] ^= 0x01
    with open(dst, "xb") as f:
        f.write(data)
    print(f"{dst}: {src} with byte {i % len(data)} flipped")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "status", "next"):
        p = sub.add_parser(name)
        p.add_argument("--target", default="m3", choices=list(STEPS))
        if name == "plan":
            p.add_argument("--site", help="a JSON file of the site's words (paths, URL, key names)")
    r = sub.add_parser("run")
    r.add_argument("step", help="MACHINE:NAME, or NAME when unique")
    r.add_argument("--target", default="m3", choices=list(STEPS))
    r.add_argument("--site")
    r.add_argument("--fork-commit", required=True)
    r.add_argument("--confirm", help="the heavy step's MACHINE:NAME, naming it as the task did")
    r.add_argument("--resumes", help="the run ID this run continues, in the same folder")
    r.add_argument("--cwd", help="where the command runs (the fork's tree)")
    r.add_argument("--wait", action="store_true", help="finish the manifest and propagate command or sampler failure")
    sub.add_parser("runbooks")
    f = sub.add_parser("flip")
    f.add_argument("src")
    f.add_argument("dst")
    f.add_argument("--offset", type=int)
    a = ap.parse_args(argv)
    if errors := check_table():
        print("pipeline: the table is inconsistent:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    return {"plan": cmd_plan, "status": cmd_status, "next": cmd_next, "run": cmd_run,
            "runbooks": cmd_runbooks, "flip": cmd_flip}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
