#!/usr/bin/env python3
"""Check an Ultra public arithmetic kit and optionally grade its fresh first tokens.

The launcher uses only the standard library. The separate Linux verifier builds
a CPU reader and needs the full checkpoint. See eval/PUBLIC_REPLAY.md. This
does not measure FlashProve scores or run the RFC 0013 client.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import NamedTuple


PIN = Path(__file__).resolve().parents[1] / "configs/ultra-checkpoint.sha256"
PIN_SHA = "ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8"
REVISION = "77df655d5e9f8362164ed14dd8b48f8bce657498"
PROFILE = "Ultra public CPU exact linear RN32 ordered MPFR step-min v3"
PUBLIC = {"flashprove": False, "flashprove_score": None, "flashprove_client_verdict": None}


class Suite(NamedTuple):
    first: int
    program: str
    archive: str
    reader: str
    roster: str
    answers: str


# These are operator inputs. Never learn them from the package or from a saved verdict.
SUITES = {
    "original": Suite(
        1,
        "af5e347c6307b2d1b3c19c7906ed94ebe81abb64b0a219fc4b38b6488dbf4760",
        "d9983d4f4328b340d8997a6d2232d0b69c99757afcd1d4f7ce65a33f63e4b5e9",
        "f82d675635ff7c8586b640519949af2d8fc81736d314f9a18ef937ab22dd39cc",
        "cba6396248fe5459813b003809c2211acd32373f19fa581831c77bf249882366",
        "8a7bef225a3bd3ce6f7a4f3bc1ab19cbc8d3d2b27276f55d630d0b82a98bb967",
    ),
    "holdout": Suite(
        513,
        "07b84c4bc0429978761902a9885f647dee88fa05ee1fd496be7cd93043b699e6",
        "b9dd8e86c5c0447423bcbf8a6cc93f6f60bcf7daa70ebbdac12604989dcf954d",
        "ed93da87763da5e980d5aad64a4ff6dd0f18d70271144f8cc468d848b4789efd",
        "b316385f1580c6d4f37668cba7a1bd0eaed858fa0fdda2c80ac09b30ff35b4f9",
        "ab54153064a31d468bd7f125531bf11aedfde5297c584770b4a817c204baca75",
    ),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, limit, expected=None):
    require(path.is_file() and not path.is_symlink(), f"expected a regular file at {path}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    require(0 < len(data) <= limit, f"invalid length at {path}")
    if expected is not None:
        require(sha(data) == expected, f"SHA-256 mismatch at {path}")
    return data


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def match(obj, **fields):
    # JSON booleans must not stand in for integer counts.
    for field, value in fields.items():
        require(field in obj and wire(obj[field]) == wire(value), f"unexpected {field}")


def ids(suite, one):
    start = SUITES[suite].first
    names = [f"q{i:04d}" for i in range(start, start + 512)]
    if one is None:
        return names
    require(one in names, f"expected an ID from {names[0]} through {names[-1]}")
    return [one]


def answer_key(suite, path):
    raw = read(path, 2 << 20, SUITES[suite].answers)
    rows = json.loads(raw) if suite == "original" else [json.loads(r) for r in raw.splitlines()]
    require([r["id"] for r in rows] == ids(suite, None), "answer key order")
    return {r["id"]: r for r in rows}


def check_scope(suite, one, result, inspect):
    spec = SUITES[suite]
    count = len(ids(suite, one))
    match(result, archive_sha256=spec.archive, reader_sha256=spec.reader, roster_sha256=spec.roster,
          pilot=False, **PUBLIC)
    if suite == "original":
        match(result, operator_pin_sha256=PIN_SHA, one=one, archive_records=512, task_answers_evaluated=False,
              proof_verdict=None if inspect else True)
        if inspect:
            match(result, frames_inspected=512, selected_cases=count)
        else:
            match(result, verified_cases=count)
    else:
        match(result, pin_sha256=PIN_SHA, kit_sha256=spec.program, selection=one or "all", records=count,
              whole_set_verified=not inspect and one is None, full_proof_verdict=None if inspect else True)
    if inspect:
        match(result, weights_read=False)
    else:
        match(result, generated_tokens=count)


def check_row(row, name, roster):
    match(row, id=name, accepted=True, pilot=False, generated_tokens=1, layers_checked=108,
          cases_sha256=roster, **PUBLIC)
    request = row["request"]
    match(request, pin_sha256=PIN_SHA, revision=REVISION, profile=PROFILE, batch=1, padding_positions=0,
          max_new_tokens=1, layers=108, temperature=0, auxiliary_mtp=False, enable_thinking=False)
    m = len(request["tokens"])
    match(row, request_sha256=sha(wire(request)), mamba_steps=12288 * m, picks=1056 * m,
          exact_sums=11249664 * m + 131072, products=53905195008 * m + (1 << 30))
    require([(r["begin"], r["end"]) for r in row["segments"]] == [(0, 36), (36, 72), (72, 108)],
            "incomplete replay spans")
    regen = row["independent_regeneration"]
    require(isinstance(regen, dict) and set(regen) == {"wall_s", "cpu_s"}
            and all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in regen.values())
            and re.fullmatch("[0-9a-f]{64}", row["independent_sums_sha256"]), "missing classifier regeneration")
    require(re.fullmatch("[0-9a-f]{64}", row["proof_sha256"]) and type(row["proof_bytes"]) is int
            and row["proof_bytes"] > 0, "missing proof")
    reply, score = row["reply"], row["score"]
    token = reply["token"]
    require(type(token) is int and 0 <= token < 131072 and isinstance(reply["text"], str), "invalid reply")
    match(score, token=token)
    require(len(score["top5"]) == 5 and wire(score["top5"][0]) == wire(token)
            and type(score["probability"]) in (int, float) and 0 < score["probability"] <= 1, "invalid winner")
    for field in ("verification_s", "verification_cpu_s"):
        t = row[field]
        require(type(t) in (float, int) and math.isfinite(t) and t > 0, f"invalid {field}")


def summarize(suite, one, receipt, summary, rows, key=None):
    """Report only after the selected reader has completed in this invocation."""
    names = ids(suite, one)
    n = len(names)
    check_scope(suite, one, receipt, False)
    roster = receipt["selected_sha256"] if suite == "original" else SUITES[suite].roster
    match(summary, accepted=True, pilot=False, n=n, distinct_proofs=n, independent_heads=n,
          generated_tokens=n, cases_sha256=roster, **PUBLIC)
    match(summary["release"], files=232, bytes=1121078233729, pin=PIN_SHA)
    if suite == "original":
        match(receipt, live_control_count=0, proof_bytes=summary["proof_bytes"])
        rejected = summary["controls"]["rejected"]
        require(type(rejected) in (dict, list) and len(rejected) == 8, "missing component checks")
    else:
        match(summary, selection=one, full_proof_verdict=True, live_rejections=0, revision=REVISION,
              profile=PROFILE, pin_sha256=PIN_SHA)
    require(len(rows) == n and len({r["proof_sha256"] for r in rows}) == n, "missing or repeated proof")
    inputs = []
    for name, row in zip(names, rows):
        check_row(row, name, roster)
        req = row["request"]
        inputs.append({"id": name, "prompt": req["prompt"], "tokens": req["tokens"]})
        match(row, checked_input_sha256=sha(wire(inputs[-1])))
        if suite == "original":
            require(len(req["tokens"]) == 30, "unexpected input length")
            if one:
                match(receipt, verified_claim=row["reply"], prompt=req["prompt"])
        else:
            require(26 <= len(req["tokens"]) <= 34, "unexpected holdout input length")
            match(req, case_id=name, transfer_roster_sha256=roster)
    if suite != "original":
        claims = [dict(id=row["id"], proof_sha256=row["proof_sha256"], prompt=q["prompt"],
                       positions=len(q["tokens"]), issued_text=row["reply"]["text"], token=row["reply"]["token"])
                  for row, q in zip(rows, inputs)]
        match(receipt, verified=claims, controls_rejected=8 * len({c["positions"] for c in claims}))
    encoded = b"".join(wire(r) + b"\n" for r in inputs)
    if suite == "original" or one is None:
        require(sha(encoded) == roster, "checked roster does not match the selected inputs")
    if one is None:
        require(roster == SUITES[suite].roster, "wrong complete roster")
    for name, t in ("load_s", summary["release"]["load_s"]), ("wrapper_wall_s", receipt["wrapper_wall_s"]):
        require(type(t) in (float, int) and math.isfinite(t) and t > 0, f"invalid {name}")
    size = sum(r["proof_bytes"] for r in rows)
    match(summary, proof_bytes=size)
    report = dict(suite=suite, selection=one or "all", public_replay_verified=True,
                  archive_sha256=receipt["archive_sha256"], verified_tokens=n, proof_bytes=size,
                  verification_s=math.fsum(r["verification_s"] for r in rows),
                  verification_cpu_s=math.fsum(r["verification_cpu_s"] for r in rows),
                  release_check_and_load_s=summary["release"]["load_s"],
                  wrapper_wall_s=receipt["wrapper_wall_s"], task_grade=None, **PUBLIC)
    if one:
        report.update(prompt=inputs[0]["prompt"], reply=rows[0]["reply"],
                      model_probability=rows[0]["score"]["probability"])
    if key is not None:
        report["task_grade"] = grade(suite, rows, key)
    return report


def grade(suite, rows, key):
    literal = canonical = allowed = 0
    for row in rows:
        gold = key[row["id"]]
        match(gold, id=row["id"], prompt=row["request"]["prompt"], tokens=row["request"]["tokens"])
        answer = row["reply"]
        literal += answer["text"] == gold["answer"]
        canonical += answer["token"] == gold["answer_token"]
        if suite == "original":
            allowed += answer["text"] == gold["answer"] or answer["text"].strip() in gold["alternatives"]
    return dict(questions=len(rows), exact_text=literal, exact_token=canonical,
                exact_or_alternative=allowed if suite == "original" else None, key_sha256=SUITES[suite].answers)


def run(args):
    require(__debug__ and sys.flags.isolated and os.geteuid() != 0, "use python3 -I as a regular user")
    spec = SUITES[args.suite]
    pin = read(PIN, 1 << 20, PIN_SHA)
    program = read(args.verifier, 1 << 18, spec.program)
    require(sys.version_info >= (3, 11), "the external kits require Python 3.11 or newer")
    archive = args.archive.absolute()
    require(archive.is_file() and not archive.is_symlink(), "expected a regular archive")
    if not args.inspect:
        require(sys.platform == "linux", "the full reader requires Linux")
        require(not os.path.lexists(args.out), "choose a fresh output directory")
    # Fail on a wrong key before a long replay. The child never receives it.
    key = answer_key(args.suite, args.answers) if args.answers else None
    # Execute a private copy of the exact reviewed bytes. Both readers hash the
    # entire archive as they read it, before building or invoking numerical code.
    temp = Path(tempfile.gettempdir()).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="ultra-reader-", dir=temp) as work:
        script = Path(work) / "check.py"
        script.write_bytes(program)
        manifest = Path(work) / "pin"
        manifest.write_bytes(pin)
        cmd = [sys.executable, "-I", "-B", str(script), "--pin", str(manifest),
               "--archive", str(archive), "--sha256", spec.archive]
        if args.one:
            cmd += ["--one", args.one]
        elif args.suite != "original":
            cmd += ["--all"]
        if args.inspect:
            cmd += ["--inspect"]
        else:
            if args.suite == "original":
                cmd += ["--verify"]
            cmd += ["--checkpoint", str(args.checkpoint.absolute()), "--out", str(args.out.absolute()),
                    "--workers", str(args.workers)]
        raw = subprocess.check_output(cmd)
    receipt = json.loads(raw)
    if args.inspect:
        check_scope(args.suite, args.one, receipt, True)
        return dict(suite=args.suite, selection=args.one or "all", public_replay_verified=None,
                    archive_sha256=spec.archive, archive_records=512, selected_questions=len(ids(args.suite, args.one)),
                    weights_read=False, task_grade=None, **PUBLIC)
    summary, rows = read_checked(args.suite, args.out, receipt)
    return summarize(args.suite, args.one, receipt, summary, rows, key)


def read_checked(suite, out, receipt):
    """Follow the verifier's digests down to the actual question rows."""
    require(wire(receipt) == wire(json.loads(read(out / "receipt.json", 2 << 20))), "receipt differs from stdout")
    digest = receipt["summary_sha256" if suite == "original" else "reader_summary_sha256"]
    folder = out / "check"
    summary = json.loads(read(folder / "summary.json", 2 << 20, digest))
    table = read(folder / "results.jsonl", 32 << 20, summary["results_sha256"])
    return summary, [json.loads(line) for line in table.splitlines()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--verifier", required=True, type=Path)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--one", metavar="ID")
    selection.add_argument("--all", action="store_true")
    p.add_argument("--inspect", action="store_true", help="check package framing without evaluating Ultra")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, help="threads per segment, default 16")
    p.add_argument("--answers", type=Path, help="optional frozen answer key, used after replay")
    a = p.parse_args(argv)
    if a.inspect:
        if any(x is not None for x in (a.checkpoint, a.out, a.workers, a.answers)):
            p.error("inspection takes no checkpoint, output, worker count or answer key")
    elif not a.checkpoint or not a.out:
        p.error("verification needs --checkpoint and --out")
    elif a.workers is None:
        a.workers = 16
    elif not 1 <= a.workers <= 32:
        p.error("workers per segment must be in 1..32")
    try:
        ids(a.suite, a.one)
        print(json.dumps(run(a), sort_keys=True, allow_nan=False, indent=2))
    except (OSError, KeyError, TypeError, IndexError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Refused. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
