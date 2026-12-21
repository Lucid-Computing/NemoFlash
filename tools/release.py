#!/usr/bin/env python3
"""Releases: RELEASE.json, the fork's list lines, and signing (RFC 0011 §3-§5). Dependency-free.

  tools/release.py build INPUT.json [--runs out/runs] [--upstream UPDIR] [-o RELEASE.json]
  tools/release.py lines RELEASE.json [KEY ...] [--file PATH] [--no-marker] [--upstream UPDIR]
  tools/release.py lines RELEASE.json --file client/kits.txt >> FORK/client/kits.txt
  tools/release.py check-lists FORKDIR RELEASE.json [--upstream UPDIR]
  tools/release.py validate RELEASE.json
  tools/release.py sign RELEASE.json --key PRIVATE_KEY_FILE          # writes RELEASE.json.sig
  tools/release.py verify RELEASE.json --signers ALLOWED_SIGNERS --identity WHO [--sig FILE]

`build` takes a small input (the fields of RELEASE.json but the gate's records and the
upstream lists' prefixes) and the run manifests (RFC 0016) named by each key's gate. It
refuses a key whose keep, klq, keep-with-records or make manifest is missing, invalid, not
`done`, not exit 0, of another key, pin or model (threat T1). It copies each gate run's last
line verbatim into the release.

`lines` prints, for each list file a client or `run/` reads, the lines our fork appends
(RFC 0011 §3), in upstream's format at the pin (see FILES; each format cites the file's own
header or its reader). The block opens with `# NemoFlash keys` in every file whose readers
skip such a line. Two files take no comment line: upstream's own tests read every row after
the first of plan/written.txt and client/src/road/labelled.txt as data (tests/labels.py:9-10,
16; tests/published.py:24-26). There our lines follow upstream's with no marker, and the
upstream prefix (its byte count and sha256 at the pin, kept in RELEASE.json) marks the border.

`check-lists` is RFC 0011 M6's CI check: every list file in FORKDIR is upstream's bytes at the
pin, untouched, followed by exactly the lines RELEASE.json implies. It also checks what
upstream's tests/published.py:22-23 asks of a plans.sums line: its kit is listed in
client/kits.txt and its pins in plan/pinned.py.

`sign` and `verify` wrap `ssh-keygen -Y sign -n nemoflash-release` and `-Y verify`. Nothing
here reads or prints a private key; `sign` passes its path to ssh-keygen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import manifest  # noqa: E402  (the house schema validator and manifest checks)

SCHEMA = ROOT / "schemas" / "release.schema.json"
NAMESPACE = "nemoflash-release"
MARKER = "# NemoFlash keys"
HEX64 = r"[0-9a-f]{64}"
LABEL = r"(?:[0-9a-fF]{64}){1,2}"  # a label fills one or two whole digests (tests/labels.py:16)
GATE = {  # RFC 0011 §2's gate: steps 2, 3, 5 and 6; the manifest step each must carry
    "keep": ("lean-keep",),
    "klq": ("klq", "klr"),
    "keep_records": ("lean-keep",),
    "make": ("make",),
}


@dataclass(frozen=True)
class ListFile:
    path: str
    field: str        # the key's field in RELEASE.json that holds its lines
    line: str         # the full-match regex of one of our lines
    form: str         # upstream's format, in its own words
    cite: str         # where the format is written, at the pin
    reader: str       # who reads it, at the pin
    marker: bool      # whether a `# NemoFlash keys` line is safe in it
    rfc0011: bool = True


FILES = (
    ListFile("client/kits.txt", "kits", rf"{HEX64} \S.*",
             "the VK's digest, a space, a description", "upstream:client/kits.txt:1-51",
             "upstream:client/src/road/main.rs:357 (prefix, then a space); run/kit.py:181; run/lean.py:401", True),
    ListFile("plan/pinned.py", "pins", r".*",
             'PINS[name] = (pin, ...): "the pin of each batch program, once klv keep has passed it, by the name '
             'of the parameters in examples/"; APART["name twin"] = pin for twins', "upstream:plan/pinned.py:5-6,142-143",
             "upstream:run/lean.py:73; kit.py:191; run/published.py:170", True),
    ListFile("run/plans.sums", "plans_sums",
             rf"plan {HEX64} {HEX64} {HEX64} [\w-]+ {HEX64} (?:\d+(?:,\d+)*|-)(?: {HEX64})+",
             "plan: sums of programs and of schedules, kit, name, sum of the code that audited them, its bits "
             "without work, pins", "upstream:run/plans.sums:1; written by run/published.py:146,171",
             "upstream:run/published.py:93-100; kit.py:210,685", True),
    ListFile("run/lean.sums", "lean_sums",
             rf"{HEX64} (?:kept|own|seal|small|twin|twin\.small|base|roster) [\w-]+(?: \S+(?: {HEX64})?)?",
             "digest, file, plan, room, and for own, seal and small the program's digest, for twin.small the twin's",
             "upstream:run/lean.sums:1", "upstream:run/lean.py:122,283,642,772 (772 skips # lines); check.py:69-70", True),
    ListFile("plan/compiled.txt", "compiled", rf"{HEX64} [\w-]+ [\w-]+ (?:batch|once|gonce)",
             "the digest of a listed schedule's head, and the set, key and role whose circuit emit compiles",
             "upstream:plan/compiled.txt:1", "upstream:plan/taped.py:61-65", True),
    ListFile("plan/written.txt", "written", rf"{HEX64} {LABEL} (?:{LABEL}|-) [\w-]+ [\w-]+",
             "the verifier program's digest without labels, what emit labels prints for it and for its index, "
             "the set and the key (an index label may be -)", "upstream:plan/written.txt:1",
             "upstream:plan/thin.py:593; tests/labels.py:9-10 (reads x[4] of every row: no comment line)", False),
    ListFile("client/src/road/labelled.txt", "labelled", rf"{HEX64} (?:program|link|index) {LABEL}",
             "digest, kind and label, as python3 -m plan.written PK prints them", "upstream:client/src/road/labelled.txt:1",
             "upstream:plan/thin.py:594; plan/written.py:22-28; tests/labels.py:16 and tests/published.py:24-26 "
             "(every row is data: no comment line)", False),
    ListFile("client/src/road/edges.txt", "edges",
             rf"\d+ score \d+(?:\+\d+)* (?:null|\d+) {HEX64}(?: {HEX64})? # [\w-]+",
             "EDGE score SCORES START MODEL-TEXT [PROVE-TEXT] # NAME: bars up to EDGE tokens for that text",
             "upstream:client/src/road/edges.txt:7-14", "upstream:client/src/road/main.rs:414-417; tests/pinned.py:16; "
             "tests/keys.py:56", True),
    ListFile("proved/programs.sums", "programs_sums", rf"{HEX64} plan [\w-]+ \S+ {HEX64}(?:\.{HEX64})?",
             'the digest of the lowered plan, "plan", plan, room, and the digest of the batch program, for a twin '
             "with its own behind a dot", "upstream:proved/programs.sums:1",
             "upstream:check.py:73-74 (taken programs rest on it: spec/LIMITS.md:108)", True, rfc0011=False),
)
BY_PATH = {f.path: f for f in FILES}


# --- small helpers -------------------------------------------------------------------------------

def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_schema() -> dict:
    return json.loads(SCHEMA.read_text())


def schema_errors(release) -> list[str]:
    schema = load_schema()
    return manifest.check_schema(release, schema, schema)


def pins_text(key: dict) -> list[str]:
    """plan/pinned.py's lines for a key, in its own layout (upstream:plan/pinned.py:5-9, 142-144)."""
    out = [f'PINS["{key["name"]}"] = (', *(f'    "{p}",' for p in key["pins"]), ")"]
    if key.get("twin_pin"):
        out.append(f'APART["{key["name"]} twin"] = "{key["twin_pin"]}"')
    return out


def key_lines(key: dict, f: ListFile) -> list[str]:
    if f.field == "kits":
        return [f'{k["vk_digest"]} {k["label"]}' for k in key["kits"]]
    if f.field == "pins":
        return pins_text(key)
    return list(key.get(f.field, []))


def expected_block(release: dict, f: ListFile, keys: list[str] | None = None, marker: bool = True,
                   upstream: str = "") -> list[str]:
    """The lines our fork appends to f: the marker where safe, then each key's lines in release order,
    leaving out a line upstream already has (its lists hold each row once: tests/labels.py:17)."""
    have = set(upstream.splitlines())
    body = [x for k in release["keys"] if keys is None or k["name"] in keys
            for x in key_lines(k, f) if f.field == "pins" or x not in have]
    if not body:
        return []
    return ([MARKER] if marker and f.marker else []) + body


# --- consistency of a release --------------------------------------------------------------------

def check_release(r: dict) -> list[str]:
    """Errors of a release beyond its schema: line formats, and the ties between its parts."""
    errors = schema_errors(r)
    if errors:
        return errors
    names = [k["name"] for k in r["keys"]]
    if len(set(names)) != len(names):
        errors.append("$.keys: a key is named twice")
    for k in r["keys"]:
        at = f"key {k['name']}"
        malformed = [f"{at}: {f.path}: {x!r} is not of upstream's form ({f.cite}: {f.form})"
                     for f in FILES if f.field != "pins" for x in key_lines(k, f) if not re.fullmatch(f.line, x)]
        if malformed:  # the ties below read words by place: only of well-formed lines
            errors += malformed
            continue
        kits, pins = {x["vk_digest"] for x in k["kits"]}, {*k["pins"], *([k["twin_pin"]] if k.get("twin_pin") else [])}
        for x in k["plans_sums"]:
            w = x.split()
            if w[3] not in kits:
                errors.append(f"{at}: run/plans.sums names kit {w[3]}, which the key's kits.txt lines lack")
            if w[4] not in (k["name"], k["name"] + "-linked"):
                errors.append(f"{at}: run/plans.sums names {w[4]!r}, not the key (run/published.py:170-171)")
            if not set(w[7:]) <= pins:
                errors.append(f"{at}: run/plans.sums lists a pin that plan/pinned.py does not (tests/published.py:23)")
        for x in k["lean_sums"]:
            if x.split()[2] != k["name"]:
                errors.append(f"{at}: run/lean.sums line names plan {x.split()[2]!r}")
        for path, xs, i in (("plan/compiled.txt", k["compiled"], 1), ("plan/written.txt", k["written"], 3)):
            for x in xs:  # the set: compiled.txt's second word, written.txt's fourth (their line 1)
                if x.split()[i] != k["name"]:
                    errors.append(f"{at}: {path} line names set {x.split()[i]!r}")
        due = {f"{kind} {y}" for w in map(str.split, k["written"])  # tests/published.py:25-26 at the pin
               for kind, y in (("program", w[1]), ("index", w[2]), ("link", w[1]))[: 2 + (len(w[1]) > 64)]} - {"index -"}
        if (have := {x.split(" ", 1)[1] for x in k["labelled"]}) != due:
            errors.append(f"{at}: client/src/road/labelled.txt lines are not those plan/written.txt's lines imply "
                          f"({len(have - due)} extra, {len(due - have)} missing; tests/published.py:25-26)")
        for x in k["edges"]:
            if x.rsplit(" # ", 1)[1] != k["name"]:
                errors.append(f"{at}: client/src/road/edges.txt line names {x.rsplit(' # ', 1)[1]!r}")
        for x in k.get("programs_sums", []):
            if x.split()[2] != k["name"]:
                errors.append(f"{at}: proved/programs.sums line names plan {x.split()[2]!r}")
        roles = {g["role"] for g in k["gate"]}
        if missing := sorted(set(GATE) - roles):
            errors.append(f"{at}: the gate lacks {missing} (RFC 0011 §2)")
        for g in k["gate"]:
            if g["status"] != "done" or g["exit_code"] != 0:
                errors.append(f"{at}: gate run {g['run_id']} ({g['role']}) is {g['status']}, exit {g['exit_code']}")
    keys = set(names)
    for s in r["sites"]:
        if s["key"] not in keys:
            errors.append(f"site {s['name']}: key {s['key']} is not in the release")
    said = r["voucher"]["statement"]
    revision = r["model"].split("@")[1]
    for s in r["sites"]:
        for what in ("weights_commitment", "text_digest"):
            if s[what] not in said:
                errors.append(f"voucher: the statement does not name site {s['name']}'s {what} (RFC 0011 §4)")
    if revision not in said:
        errors.append("voucher: the statement does not name the model revision (RFC 0011 §4)")
    rc = r["readable_check"]
    if rc["outcome"] in ("passed", "failed") and not rc.get("run_id"):
        errors.append("readable_check: a run's outcome names its run_id")
    for path in r.get("upstream_lists", {}):
        if path not in BY_PATH:
            errors.append(f"upstream_lists: {path} is not a list file")
    return errors


# --- build ---------------------------------------------------------------------------------------

def gate_record(role: str, run_id: str, runs: Path, key: str, r: dict) -> tuple[dict | None, list[str]]:
    p = runs / run_id / "MANIFEST.json"
    if not p.is_file():
        return None, [f"key {key}: {role}: no manifest {p}"]
    raw = p.read_bytes()
    try:
        m = json.loads(raw)
    except ValueError as e:
        return None, [f"key {key}: {role}: {p} is not JSON: {e}"]
    errors = [f"key {key}: {role}: {p}: {e}" for e in manifest.validate(m)]
    if errors:
        return None, errors
    want = f"{m['model']['repo']}@{m['model']['revision']}"
    checks = [
        (m["run_id"] == run_id, f"names run {m['run_id']}"),
        (m["step"] in GATE[role], f"is step {m['step']}, not {' or '.join(GATE[role])}"),
        (m["status"] == "done", f"is {m['status']}, not done"),
        (m["exit_code"] == 0, f"ended with exit code {m['exit_code']}"),
        (m.get("key") == key, f"is of key {m.get('key')!r}"),
        (m["upstream_pin"] == r["upstream_pin"], f"is on upstream {m['upstream_pin']}"),
        (want == r["model"], f"is of model {want}"),
        (bool(m.get("last_line")), "has no last line"),
    ]
    errors = [f"key {key}: {role}: run {run_id} {why} (T1: RFC 0011 §2's gate)" for ok, why in checks if not ok]
    rec = {"role": role, "run_id": run_id, "step": m["step"], "status": m["status"], "exit_code": m["exit_code"],
           "last_line": m["last_line"], "fork_commit": m["fork_commit"], "manifest_sha256": sha256(raw)}
    return rec, errors


def upstream_prefixes(updir: Path) -> dict:
    out = {}
    for f in FILES:
        p = updir / f.path
        if p.is_file():
            b = p.read_bytes()
            out[f.path] = {"bytes": len(b), "sha256": sha256(b)}
    return out


def build(a) -> int:
    r = json.loads(Path(a.input).read_text())
    runs, errors = Path(a.runs), []
    for k in r.get("keys", []):
        gate, k["gate"] = k.pop("gate_runs", {}), []
        if not isinstance(gate, dict):
            errors.append(f"key {k.get('name')}: gate_runs is a map of role to run ID")
            continue
        for role in GATE:
            ids = gate.get(role) or []
            ids = [ids] if isinstance(ids, str) else ids
            if not ids:
                errors.append(f"key {k.get('name')}: {role}: no run named (T1: RFC 0011 §2's gate)")
            for run_id in ids:
                rec, errs = gate_record(role, run_id, runs, k.get("name"), r)
                errors += errs
                if rec:
                    k["gate"].append(rec)
        if odd := sorted(set(gate) - set(GATE)):
            errors.append(f"key {k.get('name')}: unknown gate roles {odd}")
    rc = r.get("readable_check", {})
    if rc.get("run_id"):
        p = runs / rc["run_id"] / "MANIFEST.json"
        if not p.is_file():
            errors.append(f"readable_check: no manifest {p}")
        else:
            m = json.loads(p.read_text())
            if rc.get("outcome") == "passed" and (m.get("status") != "done" or m.get("exit_code") != 0):
                errors.append(f"readable_check: run {rc['run_id']} is {m.get('status')}, exit {m.get('exit_code')}; "
                              "it did not pass")
            rc["last_line"] = m.get("last_line")
    if a.upstream:
        r["upstream_lists"] = upstream_prefixes(Path(a.upstream))
    if not errors:
        errors = check_release(r)
    if errors:
        print("release: refused:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    text = json.dumps(r, indent=2) + "\n"
    if a.output == "-":
        sys.stdout.write(text)
    else:
        Path(a.output).write_text(text)
        print(a.output)
    return 0


# --- lines and check-lists -----------------------------------------------------------------------

def read_release(path: str) -> dict:
    r = json.loads(Path(path).read_text())
    if errors := check_release(r):
        raise SystemExit("release: invalid:\n  " + "\n  ".join(errors))
    return r


def lines(a) -> int:
    r = read_release(a.release)
    names = [k["name"] for k in r["keys"]]
    if odd := [x for x in a.keys if x not in names]:
        print(f"release: no key {odd[0]} in {a.release} (it has {', '.join(names)})", file=sys.stderr)
        return 1
    files = [BY_PATH[a.file]] if a.file else FILES
    for f in files:
        upstream = (Path(a.upstream) / f.path).read_text() if a.upstream and (Path(a.upstream) / f.path).is_file() else ""
        block = expected_block(r, f, a.keys or None, not a.no_marker, upstream)
        if a.file:  # one file: the block alone, to append as it is
            print("\n".join(block)) if block else None
            continue
        if not block:
            continue
        print(f"== {f.path}  (append; format: {f.cite}: {f.form}; read by {f.reader})")
        if not f.marker:
            print(f"== no '{MARKER}' line in this file: upstream's tests read every row as data")
        if not f.rfc0011:
            print("== not among RFC 0011 §3's eight files: see the RFC's open questions")
        print("\n".join(block))
    return 0


def check_lists_errors(fork: Path, r: dict, updir: Path | None = None) -> list[str]:
    errors = []
    prefixes = upstream_prefixes(updir) if updir else r.get("upstream_lists", {})
    for f in FILES:
        p = fork / f.path
        block = expected_block(r, f)
        if f.path not in prefixes:
            if block:
                errors.append(f"{f.path}: RELEASE.json has no upstream prefix for it; build with --upstream")
            continue
        if not p.is_file():
            errors.append(f"{f.path}: missing in {fork}")
            continue
        b, pre = p.read_bytes(), prefixes[f.path]
        head, tail = b[:pre["bytes"]], b[pre["bytes"]:]
        if sha256(head) != pre["sha256"]:
            errors.append(f"{f.path}: upstream's lines are not byte-identical to the pin's")
            continue
        upstream = head.decode()
        block = expected_block(r, f, upstream=upstream)
        want = "".join(x + "\n" for x in block)
        if upstream and not upstream.endswith("\n") and want:
            want = "\n" + want
        if tail.decode(errors="replace") != want:
            got = tail.decode(errors="replace").splitlines()
            extra = [x for x in got if x not in block]
            lost = [x for x in block if x not in got]
            why = (f"{len(extra)} line(s) RELEASE.json does not list, e.g. {extra[0][:90]!r}" if extra else
                   f"{len(lost)} line(s) of RELEASE.json missing, e.g. {lost[0][:90]!r}" if lost else "another order")
            errors.append(f"{f.path}: our lines differ from RELEASE.json: {why}")
    kits = (fork / "client/kits.txt").read_text() if (fork / "client/kits.txt").is_file() else ""
    pinned = (fork / "plan/pinned.py").read_text() if (fork / "plan/pinned.py").is_file() else ""
    for k in r["keys"]:
        for x in k["plans_sums"]:
            w = x.split()
            if w[3] not in kits:
                errors.append(f"run/plans.sums: kit {w[3]} of {w[4]} is not in client/kits.txt (tests/published.py:23)")
            if any(p not in pinned for p in w[7:]):
                errors.append(f"run/plans.sums: a pin of {w[4]} is not in plan/pinned.py (tests/published.py:23)")
    return errors


def check_lists(a) -> int:
    r = read_release(a.release)
    errors = check_lists_errors(Path(a.fork), r, Path(a.upstream) if a.upstream else None)
    for f in FILES:
        bad = [e for e in errors if e.startswith(f.path + ":")]
        print(f"{'FAIL' if bad else 'ok  '} {f.path}" + "".join(f"\n       {e}" for e in bad))
    other = [e for e in errors if not any(e.startswith(f.path + ":") for f in FILES)]
    for e in other:
        print(f"FAIL {e}")
    print(f"check-lists: {'FAILED' if errors else 'PASSED'}: {len(errors)} error(s), {len(r['keys'])} key(s)")
    return 1 if errors else 0


def validate(a) -> int:
    errors = check_release(json.loads(Path(a.release).read_text()))
    print(f"{a.release}: " + ("valid" if not errors else "INVALID\n  " + "\n  ".join(errors)))
    return 1 if errors else 0


# --- signing -------------------------------------------------------------------------------------

def ssh_keygen() -> str:
    exe = shutil.which("ssh-keygen")
    if not exe:
        raise SystemExit("release: ssh-keygen is not installed (OpenSSH >= 8.1 signs with -Y)")
    return exe


def sign(a) -> int:
    read_release(a.release)  # never sign an invalid release
    sig = Path(a.release + ".sig")
    if sig.exists():
        print(f"release: {sig} exists; a release is signed once", file=sys.stderr)
        return 1
    p = subprocess.run([ssh_keygen(), "-Y", "sign", "-f", a.key, "-n", NAMESPACE, a.release],
                       capture_output=True, text=True)
    if p.returncode:
        print(f"release: ssh-keygen -Y sign: exit code {p.returncode}\n{p.stderr.strip()}", file=sys.stderr)
        return 1
    print(sig)
    return 0


def verify(a) -> int:
    sig = a.sig or a.release + ".sig"
    with open(a.release, "rb") as data:
        p = subprocess.run([ssh_keygen(), "-Y", "verify", "-f", a.signers, "-I", a.identity, "-n", NAMESPACE,
                            "-s", sig], stdin=data, capture_output=True, text=True)
    last = (p.stdout.strip() or p.stderr.strip()).splitlines()
    print(last[-1] if last else f"ssh-keygen exit code {p.returncode}")
    return 0 if p.returncode == 0 else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="RELEASE.json from an input and the gate's manifests")
    b.add_argument("input")
    b.add_argument("--runs", default=str(manifest.OUT / "runs"), help="folder of run folders (default out/runs)")
    b.add_argument("--upstream", help="an upstream checkout at the pin: records each list file's prefix")
    b.add_argument("-o", "--output", default="RELEASE.json")
    li = sub.add_parser("lines", help="the lines to append to each list file")
    li.add_argument("release")
    li.add_argument("keys", nargs="*")
    li.add_argument("--file", choices=[f.path for f in FILES], help="one file's block alone, without headings")
    li.add_argument("--no-marker", action="store_true", help=f"leave out '{MARKER}' (a later key's patch)")
    li.add_argument("--upstream", help="an upstream checkout: leave out lines it already has")
    c = sub.add_parser("check-lists", help="the fork's list files against RELEASE.json (RFC 0011 M6)")
    c.add_argument("fork")
    c.add_argument("release")
    c.add_argument("--upstream", help="an upstream checkout at the pin, in place of RELEASE.json's prefixes")
    v = sub.add_parser("validate")
    v.add_argument("release")
    s = sub.add_parser("sign")
    s.add_argument("release")
    s.add_argument("--key", required=True, help="path of the release's private key (held offline)")
    y = sub.add_parser("verify")
    y.add_argument("release")
    y.add_argument("--signers", required=True, help="an ssh allowed_signers file with the published key")
    y.add_argument("--identity", required=True)
    y.add_argument("--sig")
    a = ap.parse_args(argv)
    return {"build": build, "lines": lines, "check-lists": check_lists, "validate": validate,
            "sign": sign, "verify": verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
