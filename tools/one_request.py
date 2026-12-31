#!/usr/bin/env python3
r"""Audit one local Ultra BF16 exact-writer run. Never launches FlashProve.

Use an operator-owned directory D and an independent client directory T.
T holds commitments.json (model, safeguards, vk, text, optional vouched),
the unpacked verifier/ key and text/. Never use pins from the proof sender.
Use canonical absolute paths and the same client's state for ask, take and check. Use
the first check of this fresh ask. Commit checks can still be cached.

After setup, keep one nonblank UTF-8 prompt line in a fresh D/prompt.
Use one greedy ask and two fresh writer outputs in this order. Stop on
any mismatch. Do not retry or select between replies. From the fork run

  ./fp request ask T/text T/commitments.json D/prompt D/asked --limit 1
  ./fp run SITE D/asked D/control-replies
  ./fp run SITE D/asked D/replies
  cmp D/control-replies D/replies
  ./fp request take T/text T/commitments.json D/asked D/replies D/requests
  ./fp prove SITE D/replies D/proved
  python3 tools/one_request.py inputs D --trusted T > D/verify.log   # from NemoFlash
  python3 check.py T/verifier T/commitments.json D/proved/verifier --requests D/requests \
      --text T/text --exact --show --kept --lean needed >> D/verify.log
  python3 tools/one_request.py report D --trusted T                 # from NemoFlash

Select a positive short limit before asking. A stop alone can pass but leaves no visible
reply. Add --show-text to report only for local display of prompt and reply.
Keep the original files locally. Capture writer stdout AND stderr in
D/control.log and D/run.log respectively. Choose each fresh log with
manifest.py begin ID --log FILE. For a manual run append the RFC wrapper's
"exit code N" footer, then write the wrapper's .exit file
as in RFC 0016 §2 before manifest.py end ID. Keep verifier stderr separate.
Save copies of RFC 0016 manifests in D/{setup,control,run,take,prove,verify}.json (use
step other for control, run and take, otherwise the name, key ultra-bf16).
Use the pinned setup from ops/RUNBOOKS.md or the pinned ./fp commit.
The standard timing audit accepts --pinned, --log, --mark and --safeguards (alias --guard).
Record the absolute pin path, kind "other" and its SHA-256 in the setup
manifest's inputs. The capture helper time_stage.py does this automatically.
Begin setup and prove with --heavy and --secret-log. If preflight refuses a
capture, correct the inputs or use manifest.py abandon. If the command cannot
launch, time_stage.py abandons the run. Use a fresh ID and log for another try.
time_stage.py also records each writer output's SHA-256. The report compares it and says in
writer_outputs_bound whether both captures had one.
For RFC 0018 use --weights converted at manifest begin and --rescaled-ultra
on all six time_stage.py calls and the report. Give setup the absolute
CHECKPOINT_DIR/checkpoint and --pinned CHECKPOINT_DIR/derived.sha256
from the same derive run. Keep both the source and derived pin records.
Start with a fresh site: setup keeps weights that a site already has.
For RFC 0019 add --ultra-files to the direct python3 run/setup.py command,
the setup capture before -- and the report. Use --pinned, --mark and --log
with separate absolute path arguments. Start with a fresh site and new
manifest. The report records the requested layout. The operator checks
actual mounts and bytes separately.
The verifier still needs independent commitments for the derived member.
End each manifest promptly. Keep setup and prover logs private and outside D.
Start the verify manifest before inputs writes the first line of D/verify.log.
That line binds the local snapshot to the check log.

Use time_stage.py to capture a stage after manifest begin. It also handles
the inputs stamp, sampler and manifest end. For manual timing, bracket the command
with these samples, after staging and before waiting for the sampler.

  started_at = datetime.now(timezone.utc).isoformat()
  start_ns = time.monotonic_ns()
  result = subprocess.run(argv, ...)
  end_ns = time.monotonic_ns()
  ended_at = datetime.now(timezone.utc).isoformat()

Save those four timestamps in D/STAGE.timing.json with run_id, command
(result.args), exit_code (result.returncode) and log_sha256 of the final
log including the exit line. Save before inputs except for verify. Only
control, run and prove together give a process comparison. Without these
files the manifest still gives the operation wall. Operation walls in new
records leave out the sampler's shutdown. Older records can include it.
Never substitute it for the subprocess interval.

These are operator records. An offline reader cannot authenticate a
fabricated capture. Only check.py verifies. Report exits 0 for a recorded
qualified exact pass, 2 for a recorded yes that did not pass, 3 otherwise.
This is separate from the 30-reply milestone.
"""
import argparse
import base64
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import manifest
from nemotron_source import layer_list

MODEL = manifest.ROOT / "texts/ultra-bf16/ultra-bf16.model"
WRITERS = {"control": "control-replies", "run": "replies"}
# RFC 0018 and run/ultra_ingest.py. These identify two different file lists.
SOURCE_SHA256 = "ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8"
DERIVED_SHA256 = "d3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847"


class Invalid(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Invalid(why)


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def read(path, *, line=False):
    require(not path.is_symlink() and path.is_file(), "expected plain input file")
    raw = path.read_bytes()
    require(not line or len(raw.splitlines()) == 1, "expected exactly one JSON line")
    value = json.loads(raw, object_pairs_hook=unique)
    require(type(value) is dict, "expected a JSON object")
    return value


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(d, trusted):
    """SHA-256 is only for local file identity, never a FlashProve identifier."""
    folder = d / "proved/verifier"
    keep = folder / "keep"
    require(not trusted.is_relative_to(d) and not d.is_relative_to(trusted), "keep trusted inputs separate")
    require(not any(p.is_symlink() for p in (folder.parent, folder, keep, trusted / "verifier", trusted / "text")),
            "expected plain directories")
    names = {p.name for p in folder.iterdir()}
    require(names - {"total"} == {"keep", "proof", "receipts"}, "expected one whole-slot verifier folder")
    require({"weights.proof", "weights.names", "safeguard.proof", "safeguard.names"} <= {p.name for p in keep.iterdir()},
            "missing commit proof or names")
    paths = [d / name for name in ("prompt", "asked", "requests", *WRITERS.values(),
                                  "setup.json", "control.json", "run.json", "take.json", "prove.json")]
    paths += [p for p in d.glob("*.timing.json") if p.name != "verify.timing.json"]
    paths += [folder / name for name in names - {"keep"}] + list(keep.iterdir())
    paths += [trusted / name for name in ("commitments.json", "text/bytes", "text/chat.json", "text/tokenizer.json")]
    key = list((trusted / "verifier").iterdir())
    require({"facts", "model", "constraints", "par", "spec", "proof.thin"} <= {x.name for x in key},
            "expected an unpacked verifier key")
    paths += key
    files = {}
    for path in paths:
        require(not path.is_symlink() and path.is_file(), "expected plain evidence files")
        name = str(path.relative_to(d) if path.is_relative_to(d) else "trusted/" + str(path.relative_to(trusted)))
        size = path.stat().st_size
        if path.parent != trusted / "verifier":
            require(size == 0 if path == folder / "total" else size > 0, "unexpected empty file or nonempty total")
        files[name] = (size, sha(path))
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    sizes = {k.removeprefix("proved/verifier/"): v[0] for k, v in files.items() if k.startswith("proved/verifier/")}
    once = sum(v for k, v in sizes.items() if k.startswith("keep/"))
    commits = sum(sizes[f"keep/{s}.proof"] for s in ("weights", "safeguard"))
    return f"one-request inputs sha256 {digest}", {
        "batch_proof": sizes["proof"], "receipts_file": sizes["receipts"], "commit_proofs": commits,
        "other_keep_files": once - commits, "verifier_folder_total": sum(sizes.values()),
    }


def number(x, low, high):
    return type(x) is int and low <= x <= high


def hex64(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def request(d, trusted, *, ultra_files=False):
    # Upstream run/request.py:52-76, run/prove.py:43-50,80 and spec/ENDS.md §1.
    facts = read(trusted / "verifier/facts")
    model, layers = layer_list((trusted / "verifier/model").read_text())
    expected, blocks = layer_list(MODEL.read_text())
    slots, rows, extra = (facts[k] for k in ("slots", "rows", "extra"))
    # docs/SPEC.md §6.2 selects the single 1K key. Slot and question counts can change.
    fixed = dict(cards=8, spans=1, rows=1024, ahead=0, judge=0, vocabulary=131072, start=10)
    require(layers == blocks and model.keys() <= expected.keys() and all(model[k] == expected[k] for k in ("numerics", "vocab", "d_model", "context", "softmax", "norm"))
            and all(number(facts[k], n, n) for k, n in fixed.items()) and not facts.get("rooms") and not facts.get("far")
            and number(slots, 8, 512) and slots % 8 == 0 and number(extra, 1, 1000)
            and number(facts["most"], rows - extra, rows - extra)
            and type(facts["spec"]) is list and len(facts["spec"]) == 2 and all(map(hex64, facts["spec"])),
            "unexpected trusted 1K hybrid key")
    require(not ultra_files or slots == 8, "RFC 0019 is bound to the eight-slot program")
    ask, control, replies, own, receipt = (read(d / f, line=True) for f in
                                          ("asked", *WRITERS.values(), "requests", "proved/verifier/receipts"))
    require(ask.keys() == {"prompt", "seed", "temperature", "limit", "stops"}
            and hex64(ask["seed"]) and ask["seed"] != "f" * 64 and number(ask["temperature"], 0, 0),
            "expected one greedy ask")
    p, r = ask["prompt"], own["reply"]
    require(all(type(xs) is list and xs and all(number(x, 0, facts["vocabulary"] - 1) for x in xs)
                for xs in (p, r, ask["stops"])) and p[0] == facts["start"]
            and number(ask["limit"], len(r), facts["most"] - len(p)), "invalid tokens or limit")
    # Comparing canonical JSON also distinguishes false from 0 and 1.0 from 1.
    same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    require(not (d / "control-replies").samefile(d / "replies")
            and same(ask | {"reply": r}, own) and same(control, own) and same(replies, own),
            "ask, control, reply and client request must match with separate writer outputs")
    sent = {k: v for k, v in own.items() if k != "limit"}
    bits = facts["bits"]
    require(receipt.keys() == sent.keys() | {"number", "score", "bits", "opening", "receipt"}
            and same(sent, {k: receipt[k] for k in sent}) and number(receipt["number"], 0, slots - 1)
            and type(bits) is list and 1 < len(bits) <= 10 and not facts.get("policy") and not facts.get("judges")
            and number(receipt["bits"], 0, 2**len(bits) - 1)
            and all(isinstance(receipt[k], str) and re.fullmatch("[0-9a-f]+", receipt[k])
                    for k in ("opening", "receipt")), "receipt does not match the client request")
    # client/src/road/proofs.rs:659-663. Leave path validation to the verifier.
    extra_hex = len(receipt["receipt"]) - 370
    require(0 <= extra_hex < 4096 - 370 and extra_hex % 64 == 0 and len(receipt["opening"]) == 232 + extra_hex,
            "unexpected receipt or opening length")
    score = receipt["score"]
    require(type(score) is list and len(score) == 3 and number(score[0], 0, 2816 * len(r))
            and number(score[1], 0, len(r)) and number(score[2], 0, 1), "invalid receipt score")
    chat = read(trusted / "text/chat.json")
    require(chat["start"] == p[0] and same(chat["stops"], ask["stops"]) and not set(chat["masked"]).intersection(p)
            and chat["most"] == facts["most"] and chat["rows"] == facts["vocabulary"], "chat form disagrees with ask or key")
    # text/bytes is base64 followed by the token number. Controls have no bytes.
    # Compare spelled runs across token boundaries, preserving control numbers.
    words = {int(i): base64.b64decode(b, validate=True)
             for b, i in (line.split() for line in (trusted / "text/bytes").read_bytes().splitlines())}

    def spell(items):
        return [v for x in items for v in (x.encode() if isinstance(x, str) else words.get(x, [-1 - x]))]

    prompt = (d / "prompt").read_text(encoding="utf-8").removesuffix("\n")
    require("\n" not in prompt and prompt.strip(), "expected one nonempty prompt line")
    text = prompt if chat["blanks"] else prompt.strip()
    require(spell(p[1:]) == spell([*chat["first"], text, *chat["reply"]]), "prompt text disagrees with ask")
    # run/text.py:162-171 and client/src/road/client.rs:114-144. A first
    # closed token stays in the reply and still counts as a cut at limit 1.
    closed, stops = set(chat["closed"]), set(ask["stops"])
    require(not closed & stops and not (closed | stops).intersection(r[:-1])
            and (len(r) == 1 or r[-1] not in closed), "invalid control token in reply")
    if r[-1] in closed:
        ending = "closed"
    elif r[-1] in stops:
        ending = "finished"
    else:
        ending = "limit" if len(r) == ask["limit"] else "cut"
    body = r[:-1] if ending == "finished" else r
    require(all(x in words or x in closed or x in chat["shown"] for x in body), "reply token without text")
    decoded = b"".join(words.get(x, f"\ufffd{x}\ufffd".encode()) for x in body).decode("utf-8", errors="replace")
    padding = {"slots": slots, "filler_slots": slots - 1, "rows_per_slot": rows,
               "question_rows": extra, "unused_request_rows": facts["most"] - len(p) - len(r)}
    hits = ", ".join(x for i, x in enumerate(bits) if receipt["bits"] >> i & 1) or "none set"
    return own, receipt, prompt, decoded, ending, padding, facts, hits


def expected_model(rescaled):
    if rescaled:
        require(sha(manifest.PIN) == SOURCE_SHA256, "wrong RFC 0018 source manifest")
        return manifest.pinned_model() | {"weights": "converted"}
    return manifest.pinned_model()


def parse_modes(parser, argv):
    # Keep existing argument handling for legacy commands. No abbreviated options in the new mode.
    parser.allow_abbrev = not any(arg.startswith("--u") for arg in argv)
    args = parser.parse_args(argv)
    if args.ultra_files:
        require(argv.count("--ultra-files") == argv.count("--rescaled-ultra") == 1,
                "supply --ultra-files and --rescaled-ultra exactly once")
    return args


def pinned_setup(command, site, *, rescaled=False, ultra_files=False):
    # fp:199-203 rejects assignment syntax. run/setup.py:1285-1297 accepts
    # it, including for options that reuse another site's weights.
    direct = command[:2] == ["python3", "run/setup.py"]
    require(len(command) >= 5 and (direct or command[:2] == ["./fp", "commit"])
            and command[4] == site and Path(site).is_absolute()
            and all(x and not x.startswith("-") for x in command[2:4]), "expected setup of the same site")
    args, options = iter(command[5:]), {}
    for arg in args:
        flag, joined, value = arg.partition("=")
        if arg == "--ultra-files":
            require(ultra_files and rescaled and direct and flag not in options,
                    "unexpected or repeated --ultra-files")
            options[flag] = True
            continue
        if flag == "--safeguards":
            flag = "--guard"
        require(flag in {"--pinned", "--guard", "--log", "--mark"} and flag not in options
                and (not joined or direct and not ultra_files), "unsupported setup option")
        value = value if joined else next(args, "")
        require(value and not value.startswith("-"), "expected setup option value")
        options[flag] = value
    require(ultra_files == ("--ultra-files" in options), "setup lacks --ultra-files")
    if ultra_files:
        require(set(options) == {"--ultra-files", "--pinned", "--log", "--mark"}
                and all(Path(options[key]).is_absolute() for key in ("--log", "--mark")),
                "expected RFC 0019 setup with absolute mark and release log paths")
    pin = Path(options.get("--pinned", ""))
    name = "derived.sha256" if rescaled else manifest.PIN.name
    require(pin.is_absolute() and pin.name == name, "expected an absolute checkpoint pin")
    if rescaled:
        checkpoint = Path(command[2 if direct else 3])
        require(checkpoint == pin.parent / "checkpoint", "expected the checkpoint from the same derive directory")
    return "--guard" in options, pin


def setup_inputs(pin, rescaled):
    """Compare local lists before and after setup. Native --pinned checks the files themselves."""
    if not rescaled:
        require(pin.read_bytes() == manifest.PIN.read_bytes(), "setup pin differs from the project")
        return [dict(name=str(pin), kind="other", sha256=sha(manifest.PIN))]
    require(sha(pin) == DERIVED_SHA256, "wrong RFC 0018 derived manifest")
    require(sha(manifest.PIN) == SOURCE_SHA256, "wrong RFC 0018 source manifest")
    return [dict(name=str(pin), kind="other", sha256=DERIVED_SHA256),
            dict(name=str(manifest.PIN), kind="other", sha256=SOURCE_SHA256)]


def check_setup_inputs(inputs, pin, rescaled):
    """The client can audit the setup manifest on a different host without provider files."""
    pins = [x for x in inputs if x["name"] == str(pin)]
    expected = DERIVED_SHA256 if rescaled else sha(manifest.PIN)
    require(len(pins) == 1 and pins[0]["kind"] == "other" and pins[0].get("sha256") == expected,
            "setup pin digest mismatch")
    if rescaled:
        sources = [x for x in inputs if Path(x["name"]).name == manifest.PIN.name]
        require(len(sources) == 1 and Path(sources[0]["name"]).is_absolute() and sources[0]["kind"] == "other"
                and sources[0].get("sha256") == SOURCE_SHA256, "source pin digest mismatch")


def timestamp(m, field):
    value = datetime.fromisoformat(m[field].replace("Z", "+00:00"))
    require(value.tzinfo is not None, "expected timestamp with time zone")
    return value


def process_interval(path, m, started, ended):
    t = read(path)
    identity = {"run_id", "command", "log_sha256", "exit_code"}
    require(t.keys() == identity | {"started_at", "ended_at", "start_ns", "end_ns"}
            and type(t["exit_code"]) is int and all(t[k] == m[k] for k in identity),
            "process timing disagrees with manifest")
    before, after = timestamp(t, "started_at"), timestamp(t, "ended_at")
    start, end = t["start_ns"], t["end_ns"]
    # manifest.now truncates to milliseconds, and to seconds in older records.
    # end() measures from that truncated start and rounds the wall to 0.1 s. Allow 10 ms between clock samples, and
    # 500 ppm for a wall clock that the host slews during hours of setup.
    require(type(start) is int and type(end) is int and 0 <= start < end
            and started <= before < after < ended + timedelta(seconds=1)
            and (after - started).total_seconds() <= m["wall_seconds"] + 0.05
            and abs((after - before).total_seconds() - (end - start) / 1e9) <= 0.01 + 5e-4 * (end - start) / 1e9,
            "invalid process interval")
    return start, end


def verifier_command(d, trusted):
    return ["python3", "check.py", str(trusted / "verifier"), str(trusted / "commitments.json"),
            str(d / "proved/verifier"), "--requests", str(d / "requests"), "--text", str(trusted / "text"),
            "--exact", "--show", "--kept", "--lean", "needed"]


def runs(d, trusted, *, rescaled=False, ultra_files=False):
    stages = {"setup": "setup", "control": "other", "run": "other", "take": "other", "prove": "prove", "verify": "verify"}
    records = {k: read(d / f"{k}.json") for k in stages}
    pin = read(manifest.LIMITS)["upstream_commit"]
    model = expected_model(rescaled)
    previous, process = None, {}
    last_gpu_end = 0
    for k, m in records.items():
        require(not manifest.validate(m) and m["step"] == stages[k] and m["key"] == "ultra-bf16"
                and m["upstream_pin"] == pin and m["model"] == model
                and m["fork_dirty"] is False and m["fork_commit"] == records["run"]["fork_commit"]
                and hex64(m["hardware"]["hostname_hash"]),
                f"wrong {k} manifest, key, fork or model")
        require(k not in manifest.HEAVY or m["heavy"] and m["secret_log"], f"{k} was not begun with --heavy and --secret-log")
        code, wall = m["exit_code"], m["wall_seconds"]
        started, ended = timestamp(m, "started_at"), timestamp(m, "ended_at")
        span = (ended - started).total_seconds()
        require(code in ((0, 2) if k == "verify" else (0,)) and m["status"] == ("failed" if code else "done")
                and hex64(m["log_sha256"]) and (wall > 0 or k == "take" and wall == 0) and math.isfinite(wall)
                and 0 <= span <= wall + 0.05 and wall <= span + 1, f"invalid {k} outcome or wall time")
        require(previous is None or previous <= started, f"overlapping or out-of-order {k} capture")
        require((k == "setup" and not rescaled and not ultra_files) or not m.get("resumes"), "expected fresh command captures")
        path = d / f"{k}.timing.json"
        if path.exists() or path.is_symlink():
            start, end = process_interval(path, m, started, ended)
            if k in ("control", "run", "prove"):
                require(start >= last_gpu_end, "overlapping or unordered GPU process clocks")
                last_gpu_end = end
            process[k] = end - start
        previous = ended
    require(len({m["run_id"] for m in records.values()}) == len(records), "repeated run ID")
    run, take, prove, verify = (records[k] for k in ("run", "take", "prove", "verify"))
    site = run["command"][2]
    bound = []
    supplied, pin_path = pinned_setup(records["setup"]["command"], site, rescaled=rescaled, ultra_files=ultra_files)
    check_setup_inputs(records["setup"]["inputs"], pin_path, rescaled)
    for stage, output in WRITERS.items():
        m = records[stage]
        require(m["command"] == ["./fp", "run", site, str(d / "asked"), str(d / output)]
                and m["cwd"] == prove["cwd"] and m["hardware"] == prove["hardware"]
                and m.get("env") == run.get("env") and len(m["hardware"]["gpus"]) >= 8,
                f"unexpected {stage} command, site, environment or hardware")
        kept = [a.get("sha256") for a in m.get("outputs", []) if Path(a["name"]).resolve() == d / output]
        require(not kept or kept == [sha(d / output)], f"{output} is not what the {stage} capture wrote")
        bound.append(bool(kept))
    require(take["command"] == ["./fp", "request", "take", str(trusted / "text"), str(trusted / "commitments.json"),
                                str(d / "asked"), str(d / "replies"), str(d / "requests")]
            and take["hardware"]["hostname_hash"] == verify["hardware"]["hostname_hash"]
            and prove["command"] == ["./fp", "prove", site, str(d / "replies"), str(d / "proved")],
            "expected the same client and only the second output for take and prove")
    require(verify["command"] == verifier_command(d, trusted), "unexpected verifier call")
    require(prove["last_line"] == f"proved: {d / 'proved'}", "missing proof release")
    return records, process, supplied, all(bound)


def log(d, name, m):
    path = d / f"{name}.log"
    require(not path.is_symlink() and path.is_file(), "expected plain log file")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == m["log_sha256"], f"{name} log digest mismatch")
    footer = f"\nexit code {m['exit_code']}\n".encode()
    lines = raw.removesuffix(footer).decode().splitlines()
    require(raw.endswith(footer) and lines and lines[-1] == m["last_line"], f"{name} log and manifest disagree")
    return lines


def verdict(lines, code, pins, facts, receipt, decoded, ending, hits):
    # client/src/road/main.rs:382-392,459-468,540-551 and client.rs:637-644.
    require(set(pins) - {"vouched"} == {"model", "safeguards", "vk", "text"}
            and all(hex64(pins[k]) for k in ("model", "safeguards", "vk", "text")), "invalid independent commitments")
    # This fork has no listing for Ultra. The key must be locally made and kept.
    require(lines[1:3] == [f"verifier key {pins['vk']}; its spec says what is proved (fp spec)",
                           f"spec {facts['spec'][0]}"], "verifier key or spec mismatch")
    for name in ("model", "safeguards", "text"):
        require([s for s in lines if s.startswith(name + " ")] == [f"{name} {pins[name]}"],
                f"verifier {name} mismatch")
    require([s for s in lines if s.startswith("vouched for by ")] ==
            ([f"vouched for by {pins['vouched']}, as you say"] if "vouched" in pins else []), "voucher mismatch")
    positions = [i for i, line in enumerate(lines) if line.startswith("line ")]
    require(len(positions) == 1, "expected one verifier reading")
    i = positions[0]
    word = "exact" if code == 0 else "not passed: you asked for an exact reply"
    group = [s for s in lines if s.startswith("the group: ")]
    tally = "; ".join("1 " + x for x in hits.split(", "))
    require([s for s in lines if s.startswith("revealed bits: ")] == ["revealed bits: " + ", ".join(facts["bits"])]
            and lines[i - 1].startswith("revealed bits: ")
            and lines[i] == f"line 1: yes, {word}; bits: {hits}"
            and re.fullmatch(rf"  batch [0-9a-f]{{64}}, request {receipt['number']}", lines[i + 1])
            and lines[i + 2].startswith('  "') and json.loads(lines[i + 2]) == decoded
            and group == [f"the group: read one by one (1 {word})"] and group[0] in lines[i + 3:-2]
            and lines[-2] == f"0 replies lack bits that are due. Set bits, which bar no pass: {tally}",
            "incomplete or inconsistent verifier yes")
    ends = ending in ("finished", "limit")
    require((code == 0) == (receipt["score"][0] == 0 and ends), "score or ending contradicts reading")
    last = lines[-1]
    decision = "PASSED" if code == 0 else "NOT PASSED"
    require(last.startswith(decision + " (") and last.endswith(")")
            and not any(s.startswith(("PASSED", "NOT PASSED", "NO", "PENDING", "ALARM", "CONSISTENT")) for s in lines[:-1]),
            "missing or conflicting client decision")
    # main.rs:405 emits this pair of clauses as one hybrid mark.
    marks = re.split(r", (?!and floors and clamps go untold)", last[len(decision) + 2:-1])
    proved = "with the proved verifier on " + ("all proofs" if code == 0 else "each yes")
    needed = {"an unlisted verifier key", "with Lean", proved, "one by one",
              "its secret parts on trust" if facts.get("token_bytes") else "the safeguard on trust",
              "state space drops old tokens, and floors and clamps go untold"}
    allowed = needed | {"with the total program", "its fast build in part unproved"}
    if code == 2:
        allowed.update({"padding by Rust alone", "by bars that weren't read on this class",
                        "greedy replies rest on the weights' scale", f"greedy replies rest on the word of {pins.get('vouched')}"})
    require(len(set(marks)) == len(marks) and needed <= set(marks) <= allowed, "unqualified verification")
    safe = ["greedy replies rely on a named voucher" if x.startswith("greedy replies rest on the word") else x for x in marks]
    return {"source": "operator-captured check.py stdout", "verified_by_analyzer": False,
            "line_state": "yes", "reading": word, "decision": decision, "exit_code": code, "marks": safe}


def writer(d, stage, m, tokens, hits, wall):
    # writer/main.cu:182-206 prints cumulative time after loading, rounded to 0.1 s.
    lines = log(d, stage, m)
    events = [s for s in lines if s.startswith(("up after ", "step ", "Replies in ", "bits of request ", "vLLM wrote"))]
    require(len(events) >= 5, f"incomplete {stage} writer output")
    up = re.fullmatch(r"up after ([0-9]+\.[0-9]) s more", events[0])
    start = re.fullmatch(r"step 0: [0-9]+\.[0-9] s, 0 tokens, 1 texts left", events[1])
    end = re.fullmatch(r"step ([1-9][0-9]*): ([0-9]+\.[0-9]) s, ([0-9]+) tokens, 0 texts left", events[-3])
    require(up and start and end and int(end[1]) >= int(end[3]) == tokens
            and float(up[1]) + float(end[2]) <= wall + 0.1
            and all(re.fullmatch(r"step [1-9][0-9]*00: [0-9]+\.[0-9] s, [0-9]+ tokens, 1 texts left", s)
                    for s in events[2:-3])
            and events[-2:] == [f"Replies in {d / WRITERS[stage]}: 1", f"bits of request 1: {hits}"],
            f"missing or mismatched {stage} exact-writer output")
    return {"up_seconds_rounded": float(up[1]), "loop_seconds_rounded": float(end[2]), "tokens": int(end[3])}


def report(d, trusted, show_text=False, *, rescaled=False, ultra_files=False):
    stamp, sizes = inventory(d, trusted)
    records, process, supplied, bound = runs(d, trusted, rescaled=rescaled, ultra_files=ultra_files)
    operation = {k: m["wall_seconds"] for k, m in records.items()}
    seconds = {k: ns / 1e9 for k, ns in process.items()}
    own, receipt, prompt, decoded, ending, padding, facts, hits = request(d, trusted, ultra_files=ultra_files)
    # Only a closed control after earlier text was dropped by chat.cut.
    generated = len(own["reply"]) + (ending == "cut")
    writers = {k: writer(d, k, records[k], generated, hits, seconds.get(k, operation[k])) for k in WRITERS}
    lines = log(d, "verify", records["verify"])
    require(lines[0] == stamp, "check log does not match the input snapshot")
    code = records["verify"]["exit_code"]
    client = verdict(lines, code, read(trusted / "commitments.json"), facts, receipt, decoded, ending, hits)
    comparison = None
    if {"control", "run", "prove"} <= process.keys():
        baseline, total = process["control"], process["run"] + process["prove"]
        added = total - baseline
        comparison = {"run_plus_prove_seconds": total / 1e9, "run_plus_prove_over_control": total / baseline,
                      "added_seconds": added / 1e9, "added_fraction": added / baseline}
    return {
        "scope": "one greedy request, operator capture only, no independent verification by this analyzer",
        "fork_commit": records["run"]["fork_commit"], "upstream_pin": records["run"]["upstream_pin"],
        "model": records["run"]["model"], "key": records["run"]["key"],
        **({"rescaled_ultra": {"derivation": "RFC 0018", "source_manifest_sha256": SOURCE_SHA256,
                               "derived_manifest_sha256": DERIVED_SHA256}} if rescaled else {}),
        **({"ultra_files": True} if ultra_files else {}),
        "inputs_sha256": stamp.split()[-1], "verify_log_sha256": records["verify"]["log_sha256"],
        "run_ids": {k: m["run_id"] for k, m in records.items()},
        "files": ["prompt", "asked", *WRITERS.values(), "requests", "proved/verifier", "control.log", "run.log", "verify.log"],
        **({"prompt": prompt, "reply": decoded} if show_text else {}),
        "prompt_tokens": len(own["prompt"]), "reply_tokens": len(own["reply"]), "limit": own["limit"],
        "ending": ending, "visible_reply": ending != "closed" and bool(decoded.strip()),
        "slot": receipt["number"], "padding": padding,
        "receipt_score": dict(zip("GKE", receipt["score"])), "client": client, "bytes": sizes,
        "writers": writers, "writer_outputs_bound": bound, "operation_wall_seconds": operation, "process_wall_seconds": seconds,
        "process_comparison": comparison,
        "timing_scope": ("Operation walls in new records leave out the sampler's shutdown. Older records can include it. "
                         "New records cover begin through the wrapper's last log write or child exit with time_stage.py. "
                         "Monotonic process walls include load "
                         "and safeguard bits for both writers, trials and release for prove, client and Lean for CPU "
                         "verify. Only the writer loop isolates generation. Control runs first. Cache and order "
                         "effects can bias this one pair."),
        "safeguards": "operator directory, contents unverified" if supplied else "stand-in",
        "inner_prover_seconds": None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("inputs", "report"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trusted", type=Path, required=True)
    parser.add_argument("--show-text", action="store_true", help="include the prompt and decoded reply in the local report")
    parser.add_argument("--rescaled-ultra", action="store_true", help="require the RFC 0018 derived member in the report")
    parser.add_argument("--ultra-files", action="store_true", help="require RFC 0019 setup with --rescaled-ultra")
    try:
        args = parse_modes(parser, sys.argv[1:] if argv is None else argv)
        d, trusted = args.directory.resolve(), args.trusted.resolve()
        if args.action == "inputs":
            require(not args.rescaled_ultra, "--rescaled-ultra applies to report only")
            print(inventory(d, trusted)[0])
            return 0
        result = report(d, trusted, args.show_text, rescaled=args.rescaled_ultra, ultra_files=args.ultra_files)
        print(json.dumps(result, indent=2, allow_nan=False))
        return result["client"]["exit_code"]
    except Invalid as error:
        print(f"one_request: {error}", file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError):
        print("one_request: missing or malformed evidence", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
