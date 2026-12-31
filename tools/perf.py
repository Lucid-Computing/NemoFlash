#!/usr/bin/env python3
"""Prover-alone performance: RFC 0015 §1 metrics P1, P2, P5 and P6, §3's starts and §7's records. Dependency-free.

  tools/perf.py parse LOG                                    # the prover's batch lines, as JSON
  tools/perf.py record LOG --manifest M --key K --key-pin PIN --requests R --tokens-per-request T \\
        [--room-for-vllm] [--length-key] [--gpus 8] [--check-s S] [--first-check-s S] [--fetched-once B] \\
        [--baseline-a TOK_S_GPU] [--baseline-b TOK_S_GPU] [--proof-files F...] [--out perf/results.jsonl]
  tools/perf.py table [perf/results.jsonl]                   # perf/RESULTS.md's tables, on stdout
  tools/perf.py check-targets [perf/results.jsonl] [--rate-key ultra-bf16]
  tools/perf.py validate [perf/results.jsonl]

The log line. The prover prints one line a batch (upstream:prover/main.cpp:624-625, at the pin):

  SAY("batch %d: %.3f ms, %zu bytes (%.1f ms after the last line; the cards' threads lost their CPUs for %.1f ms)\\n", ...)

SAY prints whether or not --verbose is given (upstream:prover/care.h:15-16), and serve.py passes the
prover's lines through unchanged (upstream:serve.py:84-85). BATCH below is the only regex this tool
reads a log with. The printed time is in milliseconds, of that batch (from its start to its end on
card 0); the bytes are the proof's (proofSoFar().size()). Batches count from 0 (main.cpp:739,747).
Two lines of one batch number in a log are refused: one log is one start.

P1, as upstream defines it: "the tokens of batches 1 to 9 (of longer keys 13) over their printed
seconds" (upstream:RESULTS.md:19), "divided by eight" (upstream:guide/performance.md:16). A run is
15 batches (guide/performance.md:24; RFC 0015 §3). Tokens of a batch are requests x tokens per
request: full batches of requests of full length are the protocol's load, which the log does not show.
P2 is the timed batches' seconds; P5 the requests in a proof; P6 the bytes of each batch's proof, from
the log, or from the batch files with --proof-files (RFC 0015 §3.6 counts the files).

Three starts of one key and configuration make one result: median and range (RFC 0015 §3.4).
--check-targets applies RFC 0015 §2's floors (S3: P1 >= 80 tok/s per GPU at 1K, median of 3 starts;
S4: every proof <= 64 MiB, check <= 10 s on one core) to the exact values: nothing is rounded before
it is compared. Exit 0 if all pass, 1 if one fails, 3 if a metric lacks its runs.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import manifest  # noqa: E402  (the house schema validator)

SCHEMA = ROOT / "schemas" / "perf.schema.json"
RESULTS = ROOT / "perf" / "results.jsonl"
BATCH = re.compile(
    r"^batch (?P<batch>\d+): (?P<ms>\d+\.\d{3}) ms, (?P<bytes>\d+) bytes "
    r"\((?P<after_ms>\d+\.\d) ms after the last line; the cards' threads lost their CPUs for (?P<stolen_ms>-?\d+\.\d) ms\)$")
RUN_BATCHES = 15
TIMED = {False: range(1, 10), True: range(1, 14)}  # batches 1-9; of length keys 1-13
FLOOR = {"S3_rate_1k": 80.0, "S4_proof_bytes": 64 * 2**20, "S4_check_s": 10.0}
STARTS = 3
FIELDS = ("run_id", "manifest", "fork_commit", "upstream_pin", "key", "key_pin", "machine", "room_for_vllm",
          "batches_timed", "seconds_per_batch", "tokens_per_batch", "rate_tok_s_gpu", "requests_per_proof",
          "proof_bytes", "fetched_once_bytes", "check_s_one_core", "first_check_s_8_cores",
          "baseline_A_tok_s_gpu", "baseline_B_tok_s_gpu", "overhead_A", "overhead_B", "peak_hbm_gb", "peak_rss_gb")


# --- the log -------------------------------------------------------------------------------------

def parse(text: str) -> list[dict]:
    """The batch lines of one start, in order. Refuses a batch number printed twice."""
    batches, seen = [], set()
    for line in text.splitlines():
        if m := BATCH.match(line.rstrip("\r")):
            b = {"batch": int(m["batch"]), "ms": float(m["ms"]), "bytes": int(m["bytes"]),
                 "after_ms": float(m["after_ms"]), "stolen_ms": float(m["stolen_ms"])}
            if b["batch"] in seen:
                raise ValueError(f"batch {b['batch']} is printed twice: one log is one start")
            seen.add(b["batch"])
            batches.append(b)
    return batches


def rate(batches: list[dict], tokens_per_batch: int, length_key: bool = False, gpus: int = 8) -> dict:
    """P1 and P2 of one start (RESULTS.md:19; guide/performance.md:16)."""
    by = {b["batch"]: b for b in batches}
    timed = list(TIMED[length_key])
    if missing := [n for n in timed if n not in by]:
        raise ValueError(f"batches {missing} are not in the log; a timed start runs {RUN_BATCHES}")
    seconds = [by[n]["ms"] / 1e3 for n in timed]
    return {"batches_timed": timed, "seconds_per_batch": seconds,
            "rate_tok_s_gpu": tokens_per_batch * len(timed) / sum(seconds) / gpus}


# --- records -------------------------------------------------------------------------------------

def schema() -> dict:
    return json.loads(SCHEMA.read_text())


def errors_of(rec) -> list[str]:
    s = schema()
    errors = manifest.check_schema(rec, s, s)
    if not errors and list(rec) != list(FIELDS):
        errors.append("$: fields are not in RFC 0015 §7's order")
    return errors


def make_record(a) -> dict:
    m = json.loads(Path(a.manifest).read_text())
    if errs := manifest.validate(m):
        raise SystemExit("perf: the manifest is invalid:\n  " + "\n  ".join(errs))
    if m["status"] != "done" or m["exit_code"] != 0:
        raise SystemExit(f"perf: run {m['run_id']} is {m['status']}, exit {m['exit_code']}: not a result")
    if m.get("key") not in (None, a.key):
        raise SystemExit(f"perf: run {m['run_id']} is of key {m['key']}, not {a.key}")
    cards = len(m["hardware"].get("gpus") or [])
    if cards and cards != a.gpus:
        raise SystemExit(f"perf: the manifest records {cards} GPUs, not --gpus {a.gpus}")
    batches = parse(Path(a.log).read_text(errors="replace"))
    tokens = a.requests * a.tokens_per_request
    p = rate(batches, tokens, a.length_key, a.gpus)
    proof = [Path(f).stat().st_size for f in a.proof_files] if a.proof_files else [b["bytes"] for b in batches]
    over = lambda base: None if base is None else base / p["rate_tok_s_gpu"]  # prover time / prefill time
    rss = None if m.get("sampling_incomplete") else m.get("peak_rss_bytes")
    hbm = None if m.get("sampling_incomplete") or manifest.HBM_GAP in m.get("notes", "") else m.get("peak_hbm_bytes")
    rec = {
        "run_id": m["run_id"], "manifest": str(a.manifest), "fork_commit": m["fork_commit"],
        "upstream_pin": m["upstream_pin"], "key": a.key, "key_pin": a.key_pin, "machine": m["hardware"]["machine"],
        "room_for_vllm": a.room_for_vllm, "batches_timed": p["batches_timed"],
        "seconds_per_batch": p["seconds_per_batch"], "tokens_per_batch": tokens,
        "rate_tok_s_gpu": p["rate_tok_s_gpu"], "requests_per_proof": a.requests, "proof_bytes": proof,
        "fetched_once_bytes": a.fetched_once, "check_s_one_core": a.check_s, "first_check_s_8_cores": a.first_check_s,
        "baseline_A_tok_s_gpu": a.baseline_a, "baseline_B_tok_s_gpu": a.baseline_b,
        "overhead_A": over(a.baseline_a), "overhead_B": over(a.baseline_b),
        "peak_hbm_gb": [x / 1e9 for x in hbm] if hbm else [],
        "peak_rss_gb": None if rss is None else rss / 1e9,
    }
    return rec


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            rec = json.loads(line)
            if errs := errors_of(rec):
                raise SystemExit(f"perf: {path}:{i}: " + "; ".join(errs))
            out.append(rec)
    return out


def record(a) -> int:
    rec = make_record(a)
    if errs := errors_of(rec):
        print("perf: refused:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1
    out = Path(a.out)
    if any(r["run_id"] == rec["run_id"] for r in read_records(out)):
        print(f"perf: {out} has run {rec['run_id']} already", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{rec['run_id']}: {rec['rate_tok_s_gpu']:.1f} tok/s per GPU over batches "
          f"{rec['batches_timed'][0]}-{rec['batches_timed'][-1]} (one start; [measured] by its manifest)")
    return 0


# --- aggregation, table, targets -----------------------------------------------------------------

def config(r: dict) -> str:
    return "room for a sleeping vLLM" if r["room_for_vllm"] else "no room for vLLM"


def groups(records: list[dict]) -> dict[tuple, list[dict]]:
    g: dict[tuple, list[dict]] = {}
    for r in records:
        g.setdefault((r["key"], r["key_pin"], r["machine"], r["room_for_vllm"]), []).append(r)
    return g


def summary(rs: list[dict]) -> dict:
    rates = [r["rate_tok_s_gpu"] for r in rs]
    return {"starts": len(rs), "median": statistics.median(rates), "low": min(rates), "high": max(rates),
            "run_ids": [r["run_id"] for r in rs]}


def mb(b: float) -> str:
    return f"{b / 1e6:.1f}"


def table_text(records: list[dict]) -> str:
    out = ["# Performance results (RFC 0015 §7)", "",
           "Generated by `tools/perf.py table` from `perf/results.jsonl`; do not edit by hand. "
           "Every figure is [measured] by the manifest its run ID names. 1 MB is 10^6 bytes.", "",
           "## Starts", "",
           "| Key | Configuration | Run ID | Batches | s a batch (median) | Rate, tok/s per GPU | Requests | "
           "Largest proof, MB | Check, s (1 core) | Overhead A | Overhead B |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        dash = lambda x, f="{:.2f}": "-" if x is None else f.format(x)
        out.append(f"| {r['key']} | {config(r)} | {r['run_id']} | {r['batches_timed'][0]}-{r['batches_timed'][-1]} | "
                   f"{statistics.median(r['seconds_per_batch']):.1f} | {r['rate_tok_s_gpu']:.1f} | "
                   f"{r['requests_per_proof']} | {mb(max(r['proof_bytes']))} | {dash(r['check_s_one_core'])} | "
                   f"{dash(r['overhead_A'], '{:.1f}')} | {dash(r['overhead_B'], '{:.1f}')} |")
    out += ["", "## Results", "",
            "| Key | Configuration | Machine | Starts | Rate, median | Rate, range | Runs |", "|---|---|---|---|---|---|---|"]
    for (key, _, machine, _), rs in groups(records).items():
        s = summary(rs)
        note = " (one run)" if s["starts"] == 1 else "" if s["starts"] >= STARTS else f" (of {STARTS})"
        out.append(f"| {key} | {config(rs[0])} | {machine} | {s['starts']}{note} | {s['median']:.1f} | "
                   f"{s['low']:.1f}-{s['high']:.1f} | {', '.join(s['run_ids'])} |")
    return "\n".join(out) + "\n"


def targets(records: list[dict], rate_key: str = "ultra-bf16") -> list[tuple[str, str, str]]:
    """(verdict, metric, detail) for RFC 0015 §2's floors. Verdicts: PASS, FAIL, MISSING. Exact values."""
    out = []
    rated = {k: rs for k, rs in groups(records).items() if k[0] == rate_key}
    if not rated:
        out.append(("MISSING", f"S3 P1 rate at 1K ({rate_key})", "no starts recorded"))
    for (key, _, machine, room), rs in rated.items():
        s, label = summary(rs), f"S3 P1 rate at 1K ({key}, {config(rs[0])}, {machine})"
        if s["starts"] < STARTS:
            out.append(("MISSING", label, f"{s['starts']} of {STARTS} starts; median so far {s['median']!r}"))
            continue
        ok = s["median"] >= FLOOR["S3_rate_1k"]
        out.append(("PASS" if ok else "FAIL", label, f"median {s['median']!r} tok/s per GPU against >= 80; "
                    f"range {s['low']!r}-{s['high']!r}; runs {', '.join(s['run_ids'])}"))
    if records:
        big = max(records, key=lambda r: max(r["proof_bytes"]))
        top = max(big["proof_bytes"])
        out.append(("PASS" if top <= FLOOR["S4_proof_bytes"] else "FAIL", "S4 P6 proof size",
                    f"largest {top} bytes against <= {FLOOR['S4_proof_bytes']} (64 MiB); run {big['run_id']}"))
    else:
        out.append(("MISSING", "S4 P6 proof size", "no starts recorded"))
    checked = [r for r in records if r["check_s_one_core"] is not None]
    if checked:
        worst = max(checked, key=lambda r: r["check_s_one_core"])
        v = worst["check_s_one_core"]
        out.append(("PASS" if v <= FLOOR["S4_check_s"] else "FAIL", "S4 P8 check on one core",
                    f"slowest {v!r} s against <= 10 s; run {worst['run_id']}"))
    else:
        out.append(("MISSING", "S4 P8 check on one core", "no check time recorded"))
    return out


def check_targets(a) -> int:
    verdicts = targets(read_records(Path(a.results)), a.rate_key)
    for v, metric, detail in verdicts:
        print(f"{v:<7} {metric}: {detail}")
    kinds = {v for v, _, _ in verdicts}
    code = 1 if "FAIL" in kinds else 3 if "MISSING" in kinds else 0
    print(f"targets: {'FAILED' if code == 1 else 'INCOMPLETE' if code == 3 else 'PASSED'}: "
          + ", ".join(f"{sum(v == k for v, _, _ in verdicts)} {k.lower()}" for k in ("PASS", "FAIL", "MISSING")))
    return code


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("log")
    r = sub.add_parser("record", help="one start's record, appended to perf/results.jsonl")
    r.add_argument("log")
    r.add_argument("--manifest", required=True, help="the run's MANIFEST.json (RFC 0016)")
    r.add_argument("--key", required=True)
    r.add_argument("--key-pin", required=True, help="the pin of the key's batch program")
    r.add_argument("--requests", type=int, required=True, help="requests in a proof (P5)")
    r.add_argument("--tokens-per-request", type=int, required=True, help="prompt and reply tokens of each request")
    r.add_argument("--room-for-vllm", action="store_true", help="the fit leaves room for a sleeping vLLM")
    r.add_argument("--length-key", action="store_true", help="time batches 1-13, as upstream does for longer keys")
    r.add_argument("--gpus", type=int, default=8)
    r.add_argument("--check-s", type=float, help="check of one greedy reply on one core, seconds (P8)")
    r.add_argument("--first-check-s", type=float, help="client's first check with Lean on 8 cores, seconds")
    r.add_argument("--fetched-once", type=int, help="bytes fetched at open (P7)")
    r.add_argument("--baseline-a", type=float, help="vLLM prefill, layout A, tok/s per GPU (P3)")
    r.add_argument("--baseline-b", type=float, help="vLLM prefill, layout B, tok/s per GPU (P4)")
    r.add_argument("--proof-files", nargs="+", help="the batch files, to count P6 from them")
    r.add_argument("--out", default=str(RESULTS))
    t = sub.add_parser("table")
    t.add_argument("results", nargs="?", default=str(RESULTS))
    c = sub.add_parser("check-targets")
    c.add_argument("results", nargs="?", default=str(RESULTS))
    c.add_argument("--rate-key", default="ultra-bf16", help="the 1K key S3 is judged on")
    v = sub.add_parser("validate")
    v.add_argument("results", nargs="?", default=str(RESULTS))
    a = ap.parse_args(argv)
    if a.cmd == "parse":
        print(json.dumps(parse(Path(a.log).read_text(errors="replace")), indent=1))
        return 0
    if a.cmd == "table":
        sys.stdout.write(table_text(read_records(Path(a.results))))
        return 0
    if a.cmd == "validate":
        n = len(read_records(Path(a.results)))
        print(f"{a.results}: {n} valid record(s)")
        return 0
    return {"record": record, "check-targets": check_targets}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
