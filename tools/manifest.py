#!/usr/bin/env python3
"""Run manifests: RFC 0016 §2, §3 and §8. Dependency-free.

Every long run (convert, plan, keep, commit, serve, prove, verify, tests) gets
out/runs/<run-id>/MANIFEST.json, valid against schemas/manifest.schema.json:

  ID=$(tools/manifest.py id --machine P1 --step commit --target ultra-bf16)
  mkdir -p out/logs out/runs/$ID
  tools/manifest.py begin $ID --step setup --machine P1 --heavy --secret-log --fork-commit <sha> -- <command>
  nohup sh -c '<command>; echo "exit code $?"' > out/logs/$ID.log 2>&1 &
  tools/manifest.py watch $ID --pid $! &          # peak RSS of the tree and peak HBM per card, every 10 s
  tail -n 2 out/logs/$ID.log                      # poll
  tools/manifest.py end $ID                       # exit code, last line, wall time, cost; status done|failed

  tools/manifest.py abandon $ID                   # only if the command never started

  tools/manifest.py validate FILE...              # exit 1 if any is invalid
  tools/manifest.py cost [DIR...]                 # GPU and CPU hours by milestone, machine and step (RFC 0016 §8)

`begin` refuses while another heavy run on this machine is `running` ("two don't fit in
memory", upstream AGENTS.md), refuses a command that names a provider's private folder,
and records the hardware it reads from /proc and nvidia-smi. Hostnames and GPU UUIDs are
kept only as SHA-256 digests. Nothing here reads a log's content but its last lines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "schemas" / "manifest.schema.json"
LIMITS = ROOT / "configs" / "flashprove-limits.json"
PIN = ROOT / "configs" / "ultra-checkpoint.sha256"
OUT = Path(os.environ.get("NEMOFLASH_OUT", "out"))
ENV_ALLOWED = ("PICK", "JOBS", "GB", "GPUS", "PROVE_BESIDE", "KL", "AHEAD", "PLANNERS",
               "NEMOFLASH_CARD_BYTES")
PRIVATE = re.compile(r"(^|[^\w.-])(SITE|sites?)(/[^/\s]+)*/private(?![\w.-])")
EXIT = re.compile(r"^exit code (-?\d+)\s*$")
HEAVY = ("setup", "prove")  # sections 2 and 3: one at a time on a machine, and logs that stay private


# --- validation: the subset of JSON Schema 2020-12 that the manifest schema uses -------------------

def _type_ok(x, t: str) -> bool:
    return {
        "object": isinstance(x, dict),
        "array": isinstance(x, list),
        "string": isinstance(x, str),
        "boolean": isinstance(x, bool),
        "integer": isinstance(x, int) and not isinstance(x, bool),
        "number": isinstance(x, (int, float)) and not isinstance(x, bool),
        "null": x is None,
    }[t]


def _date_time_ok(s: str) -> bool:
    try:
        datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return False
    return "T" in s


def check_schema(x, schema: dict, root: dict, at: str = "$") -> list[str]:
    """Errors of x against schema: type, const, enum, pattern, format date-time, required, properties,
    additionalProperties (false or a schema), items, minItems and local $ref. Other keywords are refused,
    so the schema cannot grow past what this checks unnoticed."""
    known = {"$schema", "$id", "title", "description", "type", "const", "enum", "pattern", "format", "required",
             "properties", "additionalProperties", "items", "minItems", "$ref", "$defs"}
    if odd := set(schema) - known:
        return [f"{at}: the validator does not know {sorted(odd)}"]
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            return [f"{at}: only local $ref is read"]
        return check_schema(x, root["$defs"][ref.split("/")[-1]], root, at)
    errors = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(x, t) for t in types):
            return [f"{at}: expected {' or '.join(types)}, got {type(x).__name__}"]
    if "const" in schema and (x != schema["const"] or type(x) is not type(schema["const"])):
        errors.append(f"{at}: must be {schema['const']!r}")
    if "enum" in schema and x not in schema["enum"]:
        errors.append(f"{at}: {x!r} is not one of {schema['enum']}")
    if isinstance(x, str):
        if "pattern" in schema and not re.search(schema["pattern"], x):
            errors.append(f"{at}: {x!r} does not match {schema['pattern']}")
        if schema.get("format") == "date-time" and not _date_time_ok(x):
            errors.append(f"{at}: {x!r} is not a date-time")
    if isinstance(x, dict):
        for key in schema.get("required", []):
            if key not in x:
                errors.append(f"{at}: missing {key}")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, value in x.items():
            if key in props:
                errors += check_schema(value, props[key], root, f"{at}.{key}")
            elif extra is False:
                errors.append(f"{at}: unknown field {key}")
            elif isinstance(extra, dict):
                errors += check_schema(value, extra, root, f"{at}.{key}")
    if isinstance(x, list):
        if len(x) < schema.get("minItems", 0):
            errors.append(f"{at}: fewer than {schema['minItems']} items")
        if "items" in schema:
            for i, value in enumerate(x):
                errors += check_schema(value, schema["items"], root, f"{at}[{i}]")
    return errors


def secrets(m: dict) -> list[str]:
    """What the schema can't say: no provider's private folder in what a manifest records (RFC 0016 §3)."""
    said = [*m.get("command", []), m.get("cwd", ""), *m.get("env", {}).values(),
            *(a.get("name", "") for a in m.get("inputs", []) + m.get("outputs", []))]
    return [f"names a private folder: {s!r}" for s in said if isinstance(s, str) and PRIVATE.search(s)]


def validate(m, schema: dict | None = None) -> list[str]:
    schema = schema or json.loads(SCHEMA.read_text())
    errors = check_schema(m, schema, schema)
    if isinstance(m, dict):
        errors += secrets(m)
        if isinstance(m.get("env"), dict):
            errors += [f"$.env: {k} is not allow-listed" for k in m["env"] if k not in ENV_ALLOWED]
        if m.get("status") in ("done", "failed") and m.get("exit_code") is None:
            errors.append("$: a finished run has an exit code")
    return errors


# --- reading the machine -----------------------------------------------------------------------------

def _digest(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _meminfo(key: str) -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return 0


def _gpu_rows(query: str) -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60)
    # Slurm can install nvidia-smi on a host but expose no devices to a CPU job.
    if out.returncode == 6 and (out.stdout + out.stderr).strip() == "No devices were found":
        return []
    out.check_returncode()
    return out.stdout.strip().splitlines()


def gpus() -> list[dict]:
    cards = []
    for line in _gpu_rows("name,memory.total,ecc.mode.current,driver_version,uuid"):
        name, mib, ecc, driver, uuid = (x.strip() for x in line.split(","))
        cards.append({"name": name, "memory_bytes": int(float(mib)) * 2**20, "ecc": ecc.lower() == "enabled",
                      "driver": driver, "uuid_hash": _digest(uuid)})
    return cards


def hardware(machine: str) -> dict:
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    hw = {"machine": machine, "hostname_hash": _digest(socket.gethostname()), "gpus": gpus(), "cpu": cpu,
          "cores": os.cpu_count() or 0, "host_ram_bytes": _meminfo("MemTotal"), "swap_bytes": _meminfo("SwapTotal")}
    if shutil.which("nvcc"):
        v = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
        if m := re.search(r"release ([\d.]+)", v):
            hw["cuda"] = m.group(1)
    return hw


def pinned_model() -> dict:
    head = PIN.read_text().splitlines()[0]
    m = re.match(r"# (\S+) at revision ([0-9a-f]{40})", head)
    return {"repo": m.group(1), "revision": m.group(2), "weights": "released"}


def environment() -> dict:
    return {k: os.environ[k] for k in ENV_ALLOWED if k in os.environ}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the manifest's life -----------------------------------------------------------------------------

def path_of(run_id: str) -> Path:
    return OUT / "runs" / run_id / "MANIFEST.json"


def write(m: dict) -> None:
    p = path_of(m["run_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2) + "\n")
    tmp.replace(p)  # atomic: watch and end never see half a file


def read(run_id: str) -> dict:
    return json.loads(path_of(run_id).read_text())


def running_heavy(machine: str) -> list[str]:
    out = []
    for p in sorted((OUT / "runs").glob("*/MANIFEST.json")):
        try:
            m = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if m.get("status") in ("running", "resumed") and m.get("heavy") and m.get("hardware", {}).get("machine") == machine:
            out.append(m["run_id"])
    return out


def begin(a) -> int:
    if path_of(a.run_id).exists():
        print(f"manifest: {path_of(a.run_id)} exists; a resumed run takes a new id and --resumes", file=sys.stderr)
        return 1
    machine = a.run_id.split("-")[1] if a.run_id.count("-") else ""
    if a.machine and a.machine != machine:
        print(f"manifest: --machine {a.machine} disagrees with the run ID's {machine!r}", file=sys.stderr)
        return 1
    if a.step in HEAVY and not (a.heavy and a.secret_log):
        print(f"manifest: a {a.step} run needs --heavy and --secret-log", file=sys.stderr)
        return 1
    if a.heavy and (busy := running_heavy(machine)):
        print(f"manifest: {machine} already runs {busy[0]}; one heavy run at a time", file=sys.stderr)
        return 1
    model = pinned_model()
    if a.model:
        repo, _, rev = a.model.partition("@")
        model = {"repo": repo, "revision": rev or "none", "weights": a.weights}
    elif a.weights != "released":
        model["weights"] = a.weights
    m = {
        "schema_version": 1, "run_id": a.run_id, "step": a.step, "status": "resumed" if a.resumes else "running",
        "heavy": a.heavy, "resumes": a.resumes, "fork_commit": a.fork_commit, "fork_dirty": a.fork_dirty,
        "upstream_pin": json.loads(LIMITS.read_text())["upstream_commit"], "model": model, "key": a.key,
        **({"milestone": a.milestone} if a.milestone else {}),
        "hardware": hardware(machine), "command": a.command, "cwd": str(Path.cwd()),
        "env": environment(),
        "started_at": now(), "ended_at": None, "wall_seconds": None, "exit_code": None, "last_line": None,
        "peak_rss_bytes": None, "peak_hbm_bytes": None, "secret_log": a.secret_log, "log_sha256": None,
        "inputs": [], "outputs": [],
    }
    if a.notes:
        m["notes"] = a.notes
    if errors := validate(m):
        print("manifest: refused:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    write(m)
    print(path_of(a.run_id))
    return 0


def tree_rss(pid: int) -> int:
    """Resident bytes of a process and all its descendants, from /proc."""
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(d.name))
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        todo += children.get(p, [])
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
        except OSError:
            pass
    return total


def hbm_used() -> list[int] | None:
    rows = _gpu_rows("memory.used")
    return [int(float(x)) * 2**20 for x in rows] or None


def alive(pid: int) -> bool:
    """A process that has ended but not been reaped (a zombie) still has /proc/PID: it counts as ended."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False


def watch(a) -> int:
    while alive(a.pid):
        rss, hbm = tree_rss(a.pid), hbm_used()
        m = read(a.run_id)  # after the slow part, so that a run ended meanwhile isn't written back as running
        m["peak_rss_bytes"] = max(m["peak_rss_bytes"] or 0, rss)
        if hbm is not None:
            old = m["peak_hbm_bytes"] or [0] * len(hbm)
            m["peak_hbm_bytes"] = [max(x, y) for x, y in zip(old, hbm)] if len(old) == len(hbm) else hbm
        if m["status"] in ("running", "resumed"):
            write(m)
        time.sleep(a.every)
    return 0


def tail(log: Path) -> tuple[int | None, str | None]:
    """The code of an `exit code N` line that ends the log, and the last non-empty line before it, whole."""
    lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
    if lines and (m := EXIT.match(lines[-1])):
        return int(m.group(1)), lines[-2] if lines[1:] else None
    return None, lines[-1] if lines else None


def finish(a) -> tuple[int, dict | None]:
    """The finished record of a run, checked but not written, so that a caller can check more first."""
    m = read(a.run_id)
    if m["status"] not in ("running", "resumed"):
        print(f"manifest: {a.run_id} already ended as {m['status']}", file=sys.stderr)
        return 1, None
    log = Path(a.log) if a.log else OUT / "logs" / f"{a.run_id}.log"
    code, last = tail(log)
    if code is None:
        print(f"manifest: {log} has no 'exit code' line yet; the run may still go on", file=sys.stderr)
        return 3, None
    if last and PRIVATE.search(last):
        last = "withheld: the last line names a private folder"
    start = datetime.fromisoformat(m["started_at"].replace("Z", "+00:00"))
    wall = (datetime.now(timezone.utc) - start).total_seconds()
    hours = wall / 3600
    cores = int(m.get("env", {}).get("JOBS") or m["hardware"].get("cores") or 0)
    m |= {"ended_at": now(), "wall_seconds": round(wall, 1), "exit_code": code, "last_line": last,
          "status": "done" if code == 0 else "failed", "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
          "gpu_hours": round(hours * len(m["hardware"]["gpus"]), 3), "cpu_core_hours": round(hours * cores, 3)}
    if errors := validate(m):
        print("manifest: invalid:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1, None
    return 0, m


def say(m) -> None:
    """After the record is written: a closed pipe must not cost it."""
    print(f"{m['run_id']}: exit code {m['exit_code']}")
    print(m["last_line"] or "")


def end(a) -> int:
    code, m = finish(a)
    if m:
        write(m)
        say(m)
    return code


def abandon(a) -> int:
    """Close a manifest whose command never started, so that it doesn't hold the machine."""
    m = read(a.run_id)
    if m["status"] not in ("running", "resumed") or m["peak_rss_bytes"] is not None:
        print(f"manifest: {a.run_id} started or has ended; use end", file=sys.stderr)
        return 1
    write(m | {"status": "abandoned", "ended_at": now()})
    return 0


def cost(a) -> int:
    rows: dict[tuple[str, str], list[float]] = {}
    files = [p for d in a.dirs for p in sorted(Path(d).glob("**/*.json"))]
    for p in files:
        m = json.loads(p.read_text())
        if m.get("schema_version") != 1:
            continue
        r = rows.setdefault((m.get("milestone", "-"), m["hardware"]["machine"], m["step"]), [0, 0.0, 0.0])
        r[0] += 1
        r[1] += m.get("gpu_hours") or 0
        r[2] += m.get("cpu_core_hours") or 0
    lines = ["| Milestone | Machine | Step | Runs | GPU-hours | CPU core-hours |", "|---|---|---|---|---|---|"]
    lines += [f"| {k[0]} | {k[1]} | {k[2]} | {r[0]} | {r[1]:.1f} | {r[2]:.1f} |" for k, r in sorted(rows.items())]
    for ms in sorted({k[0] for k in rows}):
        sub = [r for k, r in rows.items() if k[0] == ms]
        lines.append(f"| {ms} | all | all | {sum(r[0] for r in sub)} | {sum(r[1] for r in sub):.1f} | {sum(r[2] for r in sub):.1f} |")
    total = [sum(r[i] for r in rows.values()) for i in range(3)]
    lines.append(f"| all | all | all | {total[0]} | {total[1]:.1f} | {total[2]:.1f} |")
    print("\n".join(lines))
    return 0


def _label(s: str) -> str:
    if not re.fullmatch(r"[a-z0-9-]+", s):
        raise argparse.ArgumentTypeError(f"{s!r}: lower-case letters, digits and - only (the run ID's pattern)")
    return s


def new_id(a) -> int:
    print(f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{a.machine}-{a.step}" + (f"-{a.target}" if a.target else ""))
    return 0


def check_files(a) -> int:
    schema, bad = json.loads(SCHEMA.read_text()), 0
    for f in a.files:
        try:
            errors = validate(json.loads(Path(f).read_text()), schema)
        except ValueError as e:
            errors = [f"not JSON: {e}"]
        bad += bool(errors)
        print(f"{f}: " + ("valid" if not errors else "INVALID\n  " + "\n  ".join(errors)))
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    steps = json.loads(SCHEMA.read_text())["properties"]["step"]["enum"]

    i = sub.add_parser("id", help="a new run ID")
    i.add_argument("--machine", required=True, choices=["P1", "P2", "P3"])
    i.add_argument("--step", required=True, type=_label, help="a label, e.g. commit; the manifest's step field is apart")
    i.add_argument("--target", type=_label, help="key or target, lower case, e.g. ultra-bf16")

    b = sub.add_parser("begin", help="write the manifest of a run about to start")
    b.add_argument("run_id")
    b.add_argument("--step", required=True, choices=steps)
    b.add_argument("--machine", choices=["P1", "P2", "P3"], help="optional; must be the run ID's")
    b.add_argument("--heavy", action="store_true", help="a run that takes the machine (one at a time)")
    b.add_argument("--fork-commit", required=True, help="the fork's commit (40 hex digits)")
    b.add_argument("--fork-dirty", action="store_true")
    b.add_argument("--model", help="REPO@REVISION; default the pinned Ultra checkpoint")
    b.add_argument("--weights", default="released", choices=["released", "drawn", "toy", "converted"])
    b.add_argument("--key")
    b.add_argument("--milestone", choices=[f"M{i}" for i in range(7)], help="SPEC §9; cost sums by it")
    b.add_argument("--resumes", help="the run ID this run continues in the same folder")
    b.add_argument("--secret-log", action="store_true", help="the log may hold secret-weight or SITE/private data")
    b.add_argument("--notes")
    b.add_argument("command", nargs="+")

    w = sub.add_parser("watch", help="record peak RSS and HBM while a process lives")
    w.add_argument("run_id")
    w.add_argument("--pid", type=int, required=True)
    w.add_argument("--every", type=float, default=10.0)

    e = sub.add_parser("end", help="finish a manifest from its log's last lines")
    e.add_argument("run_id")
    e.add_argument("--log")

    n = sub.add_parser("abandon", help="close the manifest of a command that never started")
    n.add_argument("run_id")

    v = sub.add_parser("validate")
    v.add_argument("files", nargs="+")

    c = sub.add_parser("cost")
    c.add_argument("dirs", nargs="*", default=[str(OUT / "runs"), str(ROOT / "runs")])

    a = ap.parse_args(argv)
    return {"id": new_id, "begin": begin, "watch": watch, "end": end, "abandon": abandon,
            "validate": check_files, "cost": cost}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
