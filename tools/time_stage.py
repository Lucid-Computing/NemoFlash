#!/usr/bin/env python3
"""Time one explicitly supplied command from one_request.py in an active manifest.

Run in the operator's FlashProve checkout, with NEMOFLASH_OUT set as for manifest.py.
Inside the allocation call manifest.py begin with the exact command, step and key per one_request.py.
Pass --log D/STAGE.log to begin, or --log FILE for the private setup and prove logs.
Run this helper in the same allocation in place of that command. It compares
the recorded CPU count and its source and the manifest's allow-listed variables, so
CUDA_VISIBLE_DEVICES and the like are up to you. For control and run it records the SHA-256 of the replies. For example

    python3 /path/to/tools/time_stage.py D control ID -- ./fp run SITE D/asked D/control-replies

Give canonical absolute paths. For setup and prove, supply --private-log FILE
outside D, and begin their manifests with --heavy and --secret-log. For verify, supply --trusted T. The helper adds the input snapshot,
separates verifier stderr, samples resource use, records a monotonic interval,
ends the manifest and copies it into D. It never schedules a job or selects a
command from disk. Use on operator-owned inputs only. No retries.
For RFC 0018, begin every manifest with --weights converted and pass
--rescaled-ultra before -- on every stage. Setup records both pin files.
For standalone setup only, add --ultra-files before -- and also to the
direct python3 run/setup.py command. Give the same option to the report.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import manifest
import one_request as audit
from one_request import require


STEPS = {"setup": "setup", "control": "other", "run": "other", "take": "other", "prove": "prove", "verify": "verify"}


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def measure(command, run_id, log, stderr, stamp=None):
    """Keep preparation, sampler shutdown, checksumming and manifest I/O outside the interval."""
    if stamp:
        log.write((stamp + "\n").encode())
        log.flush()
    before = datetime.now(timezone.utc).isoformat()
    start = time.monotonic_ns()
    try:
        child = subprocess.Popen(command, stdout=log, stderr=stderr)
    except (OSError, ValueError):
        manifest.write(manifest.read(run_id) | {"status": "abandoned", "ended_at": manifest.now()})
        raise
    with child:
        sampler = subprocess.Popen([sys.executable, manifest.__file__, "watch", run_id, "--pid", str(child.pid),
                                    "--every", "2"])
        code = child.wait()
        end = time.monotonic_ns()
        after = datetime.now(timezone.utc).isoformat()
    if log.tell():
        log.seek(-1, os.SEEK_END)
        if log.read(1) != b"\n":
            log.write(b"\n")
    log.write(f"exit code {code}\n".encode())
    log.flush()
    with manifest.path_of(run_id).with_name(".exit").open("x") as marker:
        marker.write(f"{run_id} {code}\n")
    return dict(command=command, run_id=run_id, exit_code=code, started_at=before, ended_at=after,
                start_ns=start, end_ns=end, log_sha256=audit.sha(Path(log.name))), sampler.wait()


def capture(d, stage, run_id, command, private_log=None, trusted=None, *, rescaled=False, ultra_files=False):
    require(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-P[123]-[a-z0-9-]+", run_id), "invalid run ID")
    with manifest.owner(run_id):
        return _capture(d, stage, run_id, command, private_log, trusted, rescaled, ultra_files)


def _capture(d, stage, run_id, command, private_log, trusted, rescaled, ultra_files):
    require(stage == "setup" or not ultra_files and not any(x.partition("=")[0] == "--ultra-files" for x in command),
            "--ultra-files applies to setup capture only")
    m = manifest.read(run_id)
    require(not manifest.validate(m) and m["status"] == "running" and m["run_id"] == run_id
            and m["command"] == command and m["step"] == STEPS[stage] and m["cwd"] == str(Path.cwd())
            and m["key"] == "ultra-bf16" and m["model"] == audit.expected_model(rescaled) and not m["fork_dirty"],
            "expected the active Ultra manifest for this exact command and directory")
    require(stage not in manifest.HEAVY or m["heavy"] and m["secret_log"], f"begin {stage} with --heavy and --secret-log")
    require(m.get("env", {}) == manifest.environment(), "the environment differs from the one at manifest begin")
    if "allocated_cpus" in m["hardware"]:
        require(manifest.cpu_allocation() == (m["hardware"]["allocated_cpus"], m["hardware"]["cpu_count_source"]),
                "the CPU allocation differs from the one at manifest begin")
    require(d.is_dir() and d == d.resolve(), "expected a canonical absolute operator directory")
    timing, record = d / f"{stage}.timing.json", d / f"{stage}.json"
    if stage in ("setup", "prove"):
        require(private_log and private_log.is_absolute() and not private_log.resolve().is_relative_to(d.resolve()),
                "use --private-log outside the evidence directory")
        log = private_log
    else:
        require(not private_log, "unexpected --private-log")
        log = d / f"{stage}.log"
    manifest.log_of(run_id, log)
    marker = manifest.path_of(run_id).with_name(".capture")
    outputs = [timing, record, log, marker, marker.with_name(".exit")]
    if stage == "verify":
        outputs.append(d / "verify.stderr")
    require(not any(os.path.lexists(p) for p in outputs), "stage already recorded")
    if stage == "setup":
        _, pin = audit.pinned_setup(command, command[4], rescaled=rescaled, ultra_files=ultra_files)
        if rescaled or ultra_files:  # setup skips weights a site already has, whichever checkpoint they came from
            site = Path(command[4])
            require(not m.get("resumes") and not os.path.lexists(site) and site.is_absolute() and site == site.resolve(),
                    "expected a fresh site for this setup, by its canonical absolute path")
        pins = audit.setup_inputs(pin, rescaled)
        m["inputs"].extend(pins)
        audit.check_setup_inputs(m["inputs"], pin, rescaled)
    stamp = None
    if stage == "verify":
        require(trusted and trusted == trusted.resolve(), "verify needs a canonical absolute --trusted directory")
        stamp = audit.inventory(d, trusted)[0]
        require(command == audit.verifier_command(d, trusted), "unexpected verifier call")
    with ExitStack() as stack:
        stdout = stack.enter_context(log.open("x+b"))
        stderr = stack.enter_context((d / "verify.stderr").open("xb")) if stamp else subprocess.STDOUT
        # Survives loss of the owner lock if the helper dies before it saves evidence.
        marker.touch(exist_ok=False)
        if stage == "setup":
            manifest.write(m)  # only now: a log that can't be opened leaves the manifest fit for another try
        interval, sampler = measure(command, run_id, stdout, stderr, stamp)
    failed, completed = manifest.finish(argparse.Namespace(run_id=run_id, log=log),
                                        ended=datetime.fromisoformat(interval["ended_at"]))
    require(not failed, "manifest end failed")
    why = None
    if sampler:
        completed["sampling_incomplete"] = True
        why = f"the sampler ended with {sampler}"
    elif interval["log_sha256"] != completed["log_sha256"] or interval["exit_code"] != completed["exit_code"]:
        why = "the log changed after the command ended"
    elif stage == "setup":
        try:
            require(audit.setup_inputs(pin, rescaled) == pins, "setup pin changed")
            audit.check_setup_inputs(completed["inputs"], pin, rescaled)
        except (OSError, ValueError) as error:
            why = str(error)
    elif stage in audit.WRITERS and not interval["exit_code"]:
        output = Path(command[-1])
        if output == d / audit.WRITERS[stage]:
            if output.is_file():
                completed.setdefault("outputs", []).append(dict(name=str(output), kind="other", sha256=audit.sha(output)))
            else:
                why = "the writer left no replies"

    def halt(reason):  # The command's own outcome and times stay on record, but no gate may count the run as done.
        notes = "; ".join(filter(None, [completed.get("notes"), f"incomplete capture: {reason}"]))
        completed.update(status="halted", notes=notes)

    if why:
        halt(why)
    try:
        save(timing, interval)
        save(record, completed)
    except OSError as error:
        halt(f"evidence not saved ({type(error).__name__})")
        manifest.write(completed)
        raise
    manifest.write(completed)  # last, so that a run is never "done" before its evidence is
    manifest.say(completed)
    require(not why, f"incomplete capture: {why}")
    return interval["exit_code"]


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=STEPS)
    parser.add_argument("run_id")
    parser.add_argument("--private-log", type=Path)
    parser.add_argument("--trusted", type=Path)
    parser.add_argument("--rescaled-ultra", action="store_true", help="require the RFC 0018 derived member")
    parser.add_argument("--ultra-files", action="store_true", help="require RFC 0019 setup with --rescaled-ultra")
    if "--" not in argv or argv[-1] == "--":
        if "-h" in argv or "--help" in argv:
            parser.print_help()
            return 0
        parser.error("supply the exact command after --")
    i = argv.index("--")
    try:
        args = audit.parse_modes(parser, argv[:i])
        os.umask(0o077)
        return capture(args.directory, args.stage, args.run_id, argv[i+1:], args.private_log, args.trusted,
                       rescaled=args.rescaled_ultra, ultra_files=args.ultra_files)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print(f"time_stage: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
