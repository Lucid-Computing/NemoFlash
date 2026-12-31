#!/usr/bin/env python3
"""Run manifests: RFC 0016 §2, §3 and §8. Dependency-free.

Every long run (convert, plan, keep, commit, serve, prove, verify, tests) gets
out/runs/<run-id>/MANIFEST.json, valid against schemas/manifest.schema.json:

  export NEMOFLASH_OUT=/absolute/path/to/out    # use one tracker for all runs on a machine
  ID=$(python3 tools/manifest.py id --machine P1 --step commit --target ultra-bf16)
  mkdir -p "$NEMOFLASH_OUT/logs"
  LOG="$NEMOFLASH_OUT/logs/$ID.log"
  CMD='<command>'
  python3 tools/manifest.py begin "$ID" --step setup --machine P1 --heavy --secret-log --fork-commit <sha> -- sh -c "$CMD" || exit 1
  nohup sh -c 'sh -c "$1"; code=$?
    printf "\\nexit code %s\\n" "$code" && printf "%s %s\\n" "$2" "$code" > "$3"
  ' run "$CMD" "$ID" "$NEMOFLASH_OUT/runs/$ID/.exit" > "$LOG" 2>&1 &
  python3 tools/manifest.py watch "$ID" --pid $! &
  echo "started $ID"

For a custom log, choose a fresh LOG and pass --log "$LOG" to begin before --.
Only after it has said "started":

  tail -n 2 "$LOG"
  python3 tools/manifest.py end "$ID"                # after the wrapper writes .exit

  python3 tools/manifest.py abandon $ID                   # only if the command never started
  python3 tools/manifest.py halt $ID --confirmed-stopped  # operator verified the job stopped without an exit marker

  python3 tools/manifest.py validate FILE...              # exit 1 if any is invalid
  python3 tools/manifest.py cost [DIR...]                 # GPU and CPU hours by milestone, machine and step (RFC 0016 §8)

`begin` refuses while another heavy run on this machine is `running` ("two don't fit in
memory", upstream AGENTS.md), refuses a command that names a provider's private folder,
and records the hardware it reads from /proc and nvidia-smi. Hostnames and GPU UUIDs are
kept only as SHA-256 digests. Logs are hashed in place. Only the final status
and last non-empty output line of a finished command go in the manifest.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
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
ACTIVE = ("running", "resumed")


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
        for field in ("wall_seconds", "gpu_hours", "cpu_core_hours"):
            if isinstance(m.get(field), (int, float)) and m[field] < 0:
                errors.append(f"$.{field}: cannot be negative")
        hw = m.get("hardware")
        if isinstance(hw, dict):
            if ("allocated_cpus" in hw) != ("cpu_count_source" in hw):
                errors.append("$.hardware: record the CPU count and its source together")
            count, host = hw.get("allocated_cpus"), hw.get("cores")
            if type(count) is int and (count <= 0 or type(host) is int and count > host):
                errors.append("$.hardware.allocated_cpus: expected a positive count within the host size")
            if count is None and isinstance(m.get("env"), dict) and "JOBS" in m["env"]:
                if not re.fullmatch(r"[1-9][0-9]*", str(m["env"]["JOBS"])):
                    errors.append("$.env.JOBS: expected a positive CPU count")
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


def cpu_allocation() -> tuple[int, str]:
    """Cores held on this node. JOBS is a build setting and may be unrelated."""
    for key in ("SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE", "SLURM_CPUS_PER_TASK"):
        if key in os.environ:
            raw = os.environ[key]
            if not re.fullmatch(r"[1-9][0-9]*", raw):
                raise ValueError(f"{key} must give a positive CPU count for one node")
            if key == "SLURM_CPUS_PER_TASK" and os.environ.get("SLURM_NTASKS", "1") != "1":
                raise ValueError("multiple tasks need a node CPU allocation")
            return int(raw), key
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)), "affinity"
    if count := os.cpu_count():
        return count, "host"
    raise ValueError("cannot determine CPU count")


def hardware(machine: str) -> dict:
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    count, source = cpu_allocation()
    hw = {"machine": machine, "hostname_hash": _digest(socket.gethostname()), "gpus": gpus(), "cpu": cpu,
          "allocated_cpus": count, "cpu_count_source": source,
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


def stamp(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def now() -> str:
    return stamp(datetime.now(timezone.utc))


# --- the manifest's life -----------------------------------------------------------------------------

def path_of(run_id: str) -> Path:
    return OUT / "runs" / run_id / "MANIFEST.json"


def log_of(run_id: str, supplied=None, *, for_halt=False) -> Path:
    """Keep custom paths local to the tracker, out of the published manifest."""
    bound = path_of(run_id).with_name(".log-path")
    log = Path(bound.read_text()) if bound.exists() else OUT / "logs" / f"{run_id}.log"
    if for_halt and supplied and not any(os.path.lexists(p) for p in (bound, log, bound.with_name(".exit"))):
        log = Path(supplied)  # older recorders left no binding for a custom log
    if log.is_symlink() or supplied and Path(supplied).resolve() != log.resolve():
        raise ValueError("use the log chosen at begin")
    return log


@contextmanager
def locked():
    """Serialize admission and short read/modify/write operations, including sampler updates."""
    directory = OUT / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def owner(run_id: str):
    """An active timing capture owns finalization, even before its first sample."""
    with path_of(run_id).with_name(".owner").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{run_id} has an active capture or another finalizer") from None
        yield


def sampling(run_id: str) -> bool:
    """Is a sampler still at work? It may have a gap to report after the process has ended."""
    marker = path_of(run_id).with_name(".sampler")
    if not marker.exists():
        return False
    with marker.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def settled(run_id: str) -> None:
    """Give the sampler of an ended process time for its last sample. finish() and halt() refuse a live one."""
    deadline = time.monotonic() + PATIENCE
    while sampling(run_id) and not watching(run_id) and time.monotonic() < deadline:
        time.sleep(0.1)


def write(m: dict) -> None:
    p = path_of(m["run_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2) + "\n")
    tmp.replace(p)  # atomic: watch and end never see half a file


def read(run_id: str) -> dict:
    return json.loads(path_of(run_id).read_text())


def running_heavy(machine: str, *, log: Path | None = None) -> list[str]:
    """Check log reservations under the same lock as machine reservations."""
    out = []
    for p in sorted((OUT / "runs").glob("*/MANIFEST.json")):
        try:
            m = json.loads(p.read_text())
        except ValueError as exc:
            raise ValueError(f"cannot check active runs, invalid manifest {p}") from exc
        if m.get("status") not in ACTIVE:
            continue
        if log is not None and log_of(m["run_id"]).resolve() == log:
            raise ValueError(f"{m['run_id']} already reserved that log")
        if m.get("heavy") and m.get("hardware", {}).get("machine") == machine:
            out.append(m["run_id"])
    return out


def begin(a) -> int:
    directory = path_of(a.run_id).parent
    if directory.exists():
        print(f"manifest: {directory} exists; a resumed run takes a new id and --resumes", file=sys.stderr)
        return 1
    default = OUT / "logs" / f"{a.run_id}.log"
    for path in {default, a.log or default}:
        if os.path.lexists(path):
            print(f"manifest: {path} exists; a run takes a new id and a new log", file=sys.stderr)
            return 1
    log = (a.log or default).resolve()
    machine = a.run_id.split("-")[1] if a.run_id.count("-") else ""
    if a.machine and a.machine != machine:
        print(f"manifest: --machine {a.machine} disagrees with the run ID's {machine!r}", file=sys.stderr)
        return 1
    if a.step in HEAVY and not (a.heavy and a.secret_log):
        print(f"manifest: a {a.step} run needs --heavy and --secret-log", file=sys.stderr)
        return 1
    if a.heavy and not OUT.is_absolute():
        print("manifest: set NEMOFLASH_OUT to the machine's shared absolute tracker path", file=sys.stderr)
        return 1
    busy = running_heavy(machine, log=log)
    if a.heavy and busy:
        print(f"manifest: {machine} already runs {busy[0]}; one heavy run at a time", file=sys.stderr)
        return 1
    cwd = a.cwd.resolve(strict=True)
    if not cwd.is_dir() or not os.access(cwd, os.X_OK):
        raise ValueError(f"cannot enter working directory {cwd}")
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
        "hardware": hardware(machine), "command": a.command, "cwd": str(cwd),
        "env": environment(),
        "started_at": now(), "ended_at": None, "wall_seconds": None, "exit_code": None, "last_line": None,
        "peak_rss_bytes": None, "peak_hbm_bytes": None, "secret_log": a.secret_log, "log_sha256": None,
        "inputs": [], "outputs": [],
    }
    if a.notes:
        m["notes"] = a.notes
    cards = os.environ.get("SLURM_GPUS_ON_NODE")
    ids = os.environ.get("SLURM_STEP_GPUS", os.environ.get("SLURM_JOB_GPUS"))
    if cards is None and ids is not None:
        cards = len(ids.split(",")) if ids else 0
    if cards is not None and int(cards) != len(m["hardware"]["gpus"]):
        raise ValueError(f"Slurm allocated {cards} GPUs, inventory found {len(m['hardware']['gpus'])}")
    if errors := validate(m):
        print("manifest: refused:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    directory.mkdir()
    (directory / ".log-path").write_text(str(log))
    write(m)
    print(path_of(a.run_id))
    return 0


def tree_rss(pid: int) -> int | None:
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
                    break
            else:
                raise ValueError("missing VmRSS")
        except (OSError, ValueError, IndexError):
            if process(p) is not None:
                return None
    return total


def hbm_used() -> list[int] | None:
    rows = _gpu_rows("memory.used")
    return [int(float(x)) * 2**20 for x in rows] or None


def process(pid: int) -> dict | None:
    """Tie a local PID to this boot and its start time. A zombie has already exited."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in (b"Z", b"X"):
        return None
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return {"pid": pid, "boot": _digest(boot), "start": int(fields[19])}  # stat field 22


def watching(run_id: str) -> bool:
    marker = path_of(run_id).with_name(".process")
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    return saved == process(saved["pid"])


HBM_GAP = "HBM sampling incomplete"
PATIENCE = 75  # seconds: a query may take 60, and the sampler sleeps 10 between two
LAG = 0.02  # seconds: a file's time is taken from the kernel's last tick, so it may lie before the clock's


def uptime() -> float:
    return float(Path("/proc/uptime").read_text().split()[0])


def watch(a) -> int:
    with path_of(a.run_id).with_name(".sampler").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # only one sampler can certify the peaks
        return _watch(a)


def _watch(a) -> int:
    with locked():
        m = read(a.run_id)
        if m["status"] not in ACTIVE:
            return 0
        expected = len(m["hardware"]["gpus"])
        target = process(a.pid)
        if target is None:
            return 0
        marker = path_of(a.run_id).with_name(".process")
        if marker.exists() and json.loads(marker.read_text()) != target:
            print("manifest: this run already tracked a different process", file=sys.stderr)
            return 1
        tmp = marker.with_name(".process.tmp")
        tmp.write_text(json.dumps(target))
        tmp.replace(marker)
        incomplete = m.get("sampling_incomplete", False)
        m["sampling_incomplete"] = True  # a killed sampler cannot report its own gap
        write(m)
    age = uptime() - target["start"] / os.sysconf("SC_CLK_TCK")
    incomplete = incomplete or age > max(a.every, 10)
    while process(a.pid) == target:
        rss = tree_rss(a.pid)
        try:
            hbm = hbm_used() if expected else None
        except (OSError, ValueError, subprocess.SubprocessError):
            hbm = None
            incomplete = True
        if len(hbm or []) != expected:
            hbm = None
            incomplete = True
        with locked():
            m = read(a.run_id)
            if m["status"] not in ACTIVE:
                return int(incomplete)
            if rss is None:
                incomplete = True
            else:
                m["peak_rss_bytes"] = max(m["peak_rss_bytes"] or 0, rss)
            if expected and hbm is None and HBM_GAP not in m.get("notes", ""):
                m["notes"] = "; ".join(filter(None, [m.get("notes"), HBM_GAP]))
            if hbm is not None:
                old = m["peak_hbm_bytes"] or [0] * len(hbm)
                m["peak_hbm_bytes"] = [max(x, y) for x, y in zip(old, hbm)] if len(old) == len(hbm) else hbm
            write(m)
        time.sleep(a.every)
    if not incomplete:
        with locked():
            m = read(a.run_id)
            del m["sampling_incomplete"]
            write(m)
    return int(incomplete)


def tail(log: Path) -> tuple[int | None, str | None]:
    """The code of an `exit code N` line that ends the log, and the last non-empty line before it, whole."""
    text = log.read_text(errors="replace")
    lines = [x for x in text.splitlines() if x.strip()]
    if text.endswith("\n") and lines and (m := EXIT.match(lines[-1])):
        return int(m.group(1)), lines[-2] if lines[1:] else None
    return None, lines[-1] if lines else None


def completion(m: dict, log: Path) -> tuple[int | None, str | None, str | None]:
    """Only the wrapper writes .exit. Nested commands may print the same log footer."""
    run_id = m["run_id"]
    marker = path_of(run_id).with_name(".exit")
    if log.is_file():
        written = log.stat().st_mtime
        if written + LAG < datetime.fromisoformat(m["started_at"].replace("Z", "+00:00")).timestamp():
            return None, None, "log predates run"
        if written > datetime.now(timezone.utc).timestamp() + LAG:
            return None, None, "log time is in the future"
        if marker.is_file() and not marker.is_symlink():
            code, last = tail(log)
            if code is not None and marker.read_bytes() == f"{run_id} {code}\n".encode():
                return code, last, None
    return None, None, "no complete exit marker"


def finish(a, *, ended: datetime | None = None) -> tuple[int, dict | None]:
    """The finished record of a run, checked but not written, so that a caller can check more first."""
    m = read(a.run_id)
    if m["status"] not in ACTIVE:
        print(f"manifest: {a.run_id} already ended as {m['status']}", file=sys.stderr)
        return 1, None
    log = log_of(a.run_id, a.log)
    if watching(a.run_id) or sampling(a.run_id):
        print(f"manifest: {a.run_id} still has a live process or sampler", file=sys.stderr)
        return 3, None
    code, last, problem = completion(m, log)
    if problem:
        print(f"manifest: {problem} for {a.run_id}", file=sys.stderr)
        return (3 if problem == "no complete exit marker" else 1), None
    if last and PRIVATE.search(last):
        last = "withheld: the last line names a private folder"
    start = datetime.fromisoformat(m["started_at"].replace("Z", "+00:00"))
    # A detached run may sit for hours before an operator invokes end.
    # For manual runs the wrapper's last write is the exit marker.
    ended = ended or datetime.fromtimestamp(log.stat().st_mtime, timezone.utc)
    wall = (ended - start).total_seconds()
    if wall < -LAG:
        print("manifest: log predates the run", file=sys.stderr)
        return 1, None
    wall = max(wall, 0)
    hours = wall / 3600
    # Earlier manifests recorded only host size and the optional JOBS override.
    cores = m["hardware"].get("allocated_cpus")
    if cores is None:
        cores = int(m.get("env", {}).get("JOBS", m["hardware"].get("cores", 0)))
    m |= {"ended_at": stamp(max(ended, start)), "wall_seconds": round(wall, 1),
          "exit_code": code, "last_line": last,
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
        # A dead time_stage can leave a complete log but no evidence sidecar.
        # Preserve its command's exit code without satisfying a completion gate.
        if path_of(a.run_id).with_name(".capture").exists():
            m["status"] = "halted"
            m["notes"] = "; ".join(filter(None, [m.get("notes"), "incomplete capture: timing helper stopped"]))
            print("manifest: incomplete timing capture, recorded as halted", file=sys.stderr)
            code = 1
        write(m)
        say(m)
    return code


def abandon(a) -> int:
    """Close a manifest whose command never started, so that it doesn't hold the machine."""
    m = read(a.run_id)
    if (m["status"] not in ACTIVE or m["peak_rss_bytes"] is not None
            or any(path_of(a.run_id).with_name(name).exists() for name in (".process", ".capture", ".exit"))
            or log_of(a.run_id).exists()):
        print(f"manifest: {a.run_id} started or has ended; use end", file=sys.stderr)
        return 1
    write(m | {"status": "abandoned", "ended_at": now()})
    return 0


def halt(a) -> int:
    """Record an interrupted run. Never infer that a job stopped from a missing PID or log."""
    m = read(a.run_id)
    if not a.confirmed_stopped:
        print("manifest: confirm the job and its children stopped before using --confirmed-stopped", file=sys.stderr)
        return 1
    if m["status"] not in ACTIVE or watching(a.run_id) or sampling(a.run_id):
        print(f"manifest: {a.run_id} has already ended or its process or sampler is still alive", file=sys.stderr)
        return 1
    log = log_of(a.run_id, a.log, for_halt=True)
    if a.no_log and log.exists():
        print("manifest: the run has a log", file=sys.stderr)
        return 1
    if not log.is_file() and not a.no_log:
        print("manifest: missing log, explicitly confirm --no-log", file=sys.stderr)
        return 1
    _, _, reason = completion(m, log)
    if not reason:
        print("manifest: the wrapper finished, use end", file=sys.stderr)
        return 1
    # A partial line can contain private material. Preserve the log in place.
    m.update(status="halted", ended_at=now(), exit_code=None, last_line=None, wall_seconds=None,
             cpu_core_hours=None, gpu_hours=None,
             log_sha256=hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else None)
    m["notes"] = "; ".join(filter(None, [m.get("notes"), f"operator confirmed interruption ({reason})"]))
    if errors := validate(m):
        print("manifest: " + ", ".join(errors), file=sys.stderr)
        return 1
    write(m)
    print(f"{a.run_id}: halted without an exit code, duration and cost unknown")
    return 0


def cost(a) -> int:
    rows: dict[tuple[str, str, str], list[float]] = {}
    seen = {}
    files = [p for d in a.dirs for p in sorted(Path(d).glob("**/*.json"))]
    for p in files:
        m = json.loads(p.read_text())
        if not isinstance(m, dict) or m.get("schema_version") != 1 or "run_id" not in m:
            continue
        if errors := validate(m):
            print(f"manifest: {m['run_id']}: " + ", ".join(errors), file=sys.stderr)
            return 1
        # A redacted archive can overlap the live tracker. Compare the fields
        # that affect the totals and refuse contradictory copies of a run.
        key = (m.get("milestone", "-"), m["hardware"]["machine"], m["step"])
        source = m["hardware"].get("cpu_count_source")
        entry = (key, m["status"], m.get("gpu_hours"), m.get("cpu_core_hours"), source,
                 m["hardware"].get("allocated_cpus"), m.get("wall_seconds"))
        if m["run_id"] in seen:
            if seen[m["run_id"]] != entry:
                print(f"manifest: conflicting cost records for {m['run_id']}", file=sys.stderr)
                return 1
            continue
        seen[m["run_id"]] = entry
        unknown = m["status"] != "abandoned" and (m.get("gpu_hours") is None or m.get("cpu_core_hours") is None)
        if unknown:
            print(f"manifest: totals exclude unknown cost of {m['status']} run {m['run_id']}", file=sys.stderr)
        r = rows.setdefault(key, [0, 0.0, 0.0, 0, 0])
        r[0] += 1
        r[1] += m.get("gpu_hours") or 0
        r[2] += m.get("cpu_core_hours") or 0
        r[3] += unknown
        if m.get("cpu_core_hours") is not None:
            r[4] += source not in ("SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE")

    def line(key, records):
        runs, gpu, cpu, missing, estimates = (sum(r[i] for r in records) for i in range(5))
        return f"| {' | '.join(key)} | {runs} | {gpu:.1f} | {cpu:.1f} | {missing} | {estimates} |"

    lines = ["| Milestone | Machine | Step | Runs | GPU-hours | CPU core-hours | Unknown costs | Estimated CPU counts |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [line(k, [r]) for k, r in sorted(rows.items())]
    for ms in sorted({k[0] for k in rows}):
        lines.append(line((ms, "all", "all"), [r for k, r in rows.items() if k[0] == ms]))
    lines.append(line(("all", "all", "all"), rows.values()))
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
    b.add_argument("--cwd", type=Path, default=Path.cwd(), help="working directory of the recorded command")
    b.add_argument("--log", type=Path, help="reserve this new log instead of the default")
    b.add_argument("--secret-log", action="store_true", help="the log may hold secret-weight or SITE/private data")
    b.add_argument("--notes")
    b.add_argument("command", nargs="+")

    w = sub.add_parser("watch", help="record peak RSS and HBM while a process lives")
    w.add_argument("run_id")
    w.add_argument("--pid", type=int, required=True)
    w.add_argument("--every", type=float, default=10.0)

    e = sub.add_parser("end", help="finish a manifest from the wrapper's .exit and log")
    e.add_argument("run_id")
    e.add_argument("--log", help="must match the log chosen at begin")

    n = sub.add_parser("abandon", help="close the manifest of a command that never started")
    n.add_argument("run_id")

    h = sub.add_parser("halt", help="record an interruption after independently confirming the entire job stopped")
    h.add_argument("run_id")
    location = h.add_mutually_exclusive_group()
    location.add_argument("--log", help="the log chosen at begin, or an older run's unbound custom log")
    location.add_argument("--no-log", action="store_true", help="confirmed that no log exists")
    h.add_argument("--confirmed-stopped", action="store_true", help="the job and every child have stopped")

    v = sub.add_parser("validate")
    v.add_argument("files", nargs="+")

    c = sub.add_parser("cost")
    c.add_argument("dirs", nargs="*", default=[str(OUT / "runs"), str(ROOT / "runs")])

    a = ap.parse_args(argv)
    if a.cmd in ("begin", "watch", "end", "abandon", "halt"):
        try:
            if a.cmd == "watch":
                return watch(a)
            if a.cmd in ("end", "halt"):
                settled(a.run_id)
            with locked():
                if a.cmd == "begin":
                    return begin(a)
                with owner(a.run_id):
                    return {"end": end, "abandon": abandon, "halt": halt}[a.cmd](a)
        except (ValueError, OSError) as exc:
            if isinstance(exc, BrokenPipeError):
                raise
            print(f"manifest: {exc}", file=sys.stderr)
            return 1
    return {"id": new_id, "validate": check_files, "cost": cost}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
