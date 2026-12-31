"""Reproduce the 27 December Ultra timings from perf/overhead, or supply other logs.

    python3 tools/overhead/report.py
    python3 tools/overhead/report.py PREFILL.jsonl[,MORE.jsonl] [TRAFFIC.json] SLOTS=TIMING.log ...

PREFILL alone may contain the first pass or both concatenated in order.
With two files, the first must contain the five original settings and the
second all six --more settings. Neither pass can be empty or all failures.
Without arguments the five stored files must have the digests in STORED.
"""
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import perf
from overhead.prefill import LENGTH, PROMPTS, reading
from overhead.traffic import KNOWN

DATA = TOOLS.parent / "perf/overhead"
STORED = {
    "prefill-2-1227T0124.jsonl": "b375960217cb22fee45dfe9f921520b292a27ae686d0c16cc883854ab805d80b",
    "prefill-1227T1615.jsonl": "4f98d67c7e021e10f989f54518b4acade64cceaae5f9bb73f9ff57b34d2a9cde",
    "traffic-1227T0352.json": "85e95a20f18ab71f94d612bdc47899622910c029e9e4eda3affdfa026000cfce",
    "m8-1227T1508.log": "55772600de6d8ff8197eae8141f9398524e933ff70073b22aad223b5053bc546",
    "m112-1227T1517.log": "fdc3426ac7b5faf1ae75deb9469d69d908b5ab52e84229dd210c6d66141eac43",
}
TOKENS = 1001
PROGRAMS = {
    8: "1da90436224d9f660c17bcbbb1d3fde2d95e4fddbcf0c339c0a8374947b72393",
    112: "c92bb6f1bbf10835c32b98ac13f8309cfc10da472f5b9a92a02bb912db319754",
}


def proving(text, slots):
    """Check a full start, including the untimed batches and closing trial."""
    def need(ok, why):
        if not ok:
            raise SystemExit(f"NO RESULT for {slots} requests: {why}")

    def one(prefix):
        matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        need(len(matches) == 1, f"expected one '{prefix}' line")
        return matches[0]

    lines = text.splitlines()
    count = perf.RUN_BATCHES
    tokens = slots * TOKENS
    need(slots in PROGRAMS and lines[one("PROGRAM ")] == f"PROGRAM {PROGRAMS[slots]}", "wrong batch program")
    load = f"REQUESTS {count * slots} in {count} batches of {slots}, {count * tokens} tokens"
    need(lines[one("REQUESTS ")] == load, "wrong load")
    said = re.sub(r"^.*/(?=\d+ is )", "", text, flags=re.M)  # without the paths, which may hold any word
    said = re.sub(r"\S*/\S*", "", said)
    if bad := re.search(r"ANOTHER proof|WITHHELD|HELD BACK|REFUSED|FAULT|HALTED|pinning crawls", said):
        need(False, bad[0])

    one("The clients' verifier ISN'T ASKED here, only the unproved tool.")

    batch = [i for i, line in enumerate(lines) if line.startswith("batch ")]
    full = [f"batch {i}: {slots} requests, {tokens} tokens in {slots * 1024} positions" for i in range(count)]
    need([lines[i] for i in batch[:count]] == full, "expected full batches in order")
    try:
        times = perf.parse(text)
    except ValueError as e:
        raise SystemExit(f"NO RESULT for {slots} requests: {e}") from e
    need(len(batch) == 2 * count + 1 and [b["batch"] for b in times] == list(range(count + 1))
         and all(0 < b["ms"] < math.inf and b["bytes"] > 0 for b in times), "missing or invalid batch or trial")
    need(times[count]["bytes"] == times[count - 1]["bytes"], "the closing trial didn't repeat the last proof")
    begin, load, end, whole = map(one, ("began ", "loaded in ", "ended ", "whole command "))
    need(begin < load < batch[count] < batch[-1] < end < whole == len(lines) - 1
         and re.fullmatch(r"ended \S+ 0", lines[end]) and re.fullmatch(r"whole command \d+ s", lines[whole]),
         "expected one completed start with exit code 0")
    # Batches finish one after another, so loading and all of them fit between the two clock readings.
    clock = float(lines[end].split()[1]) - float(lines[begin].split()[1])
    loaded = float(lines[load].split()[2])
    pin = one("all is pinned after ")
    pinned = float(lines[pin].split()[4])
    seconds = [b["ms"] / 1000 for b in times]
    # The prover waits for the pinning after batch 0. Logged times are rounded to 0.1 s.
    need(batch[count] < pin < batch[count + 1] and 0 < loaded and loaded + seconds[0] <= pinned + 0.2,
         "weights were not pinned between batches 0 and 1")
    need(pinned + sum(seconds[1:]) <= clock + 1 and clock <= int(lines[whole].split()[2]) + 1,
         "the times don't fit into the run")

    last = re.findall(r"^batch \d+: \S+ ms, .*\(([\d.]+) ms after the last line", text, re.M)
    need(len(last) == len(times) and all(float(x) <= b["ms"] for x, b in zip(last, times)),
         "a batch is shorter than its own last part")

    releases = re.findall(r"^(.+)/(\d+) is released: YES: (\d+) bytes, 4 checks, (\d+) requests, [\d.]+ s$", text, re.M)
    need(text.count("is released") == len(releases) == count and len({path for path, *_ in releases}) == 1,
         "expected one release per proof from one run")
    expected = {(str(i), str(times[i]["bytes"]), str(slots)) for i in range(count)}
    need({(i, size, n) for _, i, size, n in releases} == expected, "wrong or repeated proof")
    trial = [i for i, line in enumerate(lines) if line.endswith(": a trial gave the expected proof")]
    need(len(trial) == 1 and lines[trial[0]].endswith(f"/start0/{count}: a trial gave the expected proof")
         and batch[-1] < trial[0] < end, "expected one closing trial")
    # Each check starts after its batch, so it has to come later in the log and fit into what is left of the run.
    for i, line in enumerate(lines):
        if m := re.search(r"/(\d+) is released: YES: .* ([\d.]+) s$", line):
            n = int(m[1])
            need(batch[count + n] < i < end and pinned + sum(seconds[1:n + 1]) + float(m[2]) <= clock + 1,
                 "a proof was released outside the run")

    result = perf.rate(times, tokens)
    seconds = result["seconds_per_batch"]
    longer = perf.rate(times, tokens, length_key=True)["seconds_per_batch"]
    return dict(slots=slots, seconds=statistics.mean(seconds), least=min(seconds), most=max(seconds),
                longer=statistics.mean(longer), rate=8 * result["rate_tok_s_gpu"],
                largest=max(b["bytes"] for b in times[:count]))


def without(base, traffic):
    """Estimate plain prefill speed if all the traced communication took zero time."""
    calls = traffic["calls"]
    # traffic.py reads three rounds and writes both totals.
    if not calls or traffic["tokens"] != 3 * PROMPTS * LENGTH or type(traffic["steps"]) is not int:
        raise SystemExit("NO ESTIMATE: invalid or incomplete traffic trace")
    seen = set()
    for k, s, n, t in calls:
        if (k not in KNOWN or type(s) is not int or s <= 0 or type(n) is not int or n <= 0
                or type(t) not in (int, float) or not 0 < t < math.inf or (k, s) in seen):
            raise SystemExit("NO ESTIMATE: invalid or repeated traffic measurement")
        seen.add((k, s))
    seconds = sum(n * t for _, _, n, t in calls)
    each = seconds / traffic["tokens"]
    if not math.isclose(traffic["seconds"], seconds) or not math.isclose(traffic["each"], each):
        raise SystemExit("NO ESTIMATE: traffic totals disagree with the calls")
    left = 1 / base["plain"] - each if base["plain"] else 0
    if traffic["steps"] != base["steps"] or not 0 < left < math.inf:
        raise SystemExit("NO ESTIMATE: wrong step size or no time left for prefill")
    return base["plain"], 1 / left


def table(base, rows):
    yield (f"vLLM read {base['rate']:,.0f} tokens a second. "
           f"{base['memory']} of {base['attempts']} attempts ran out of memory. "
           f"The best setting used steps of {base['steps']:,} tokens and {base['how']} communication.")
    for r in rows:
        yield (f"{r['slots']} requests per proof took {r['seconds']:.1f} s ({r['least']:.1f} to {r['most']:.1f}), "
               f"{r['rate']:,.0f} tokens a second, {r['rate'] / 8:,.0f} per card. "
               f"A token costs {base['rate'] / r['rate']:.1f} times what vLLM's reading costs. "
               f"Batches 1 to 13 averaged {r['longer']:.1f} s. Largest proof {r['largest'] / 1e6:.1f} MB.")


NOTES = """Run notes for 27 December 2026
Each key had one start on eight H200s. The mean covers batches 1 to 9 of 15. Work overlaps across batches.
Setup, loading, writing replies and client checks took place outside the timings.
Each request had 501 prompt tokens and 500 given reply tokens. The stand-in safeguard used 23 more positions.
Counting all 1,024 positions would lower the factor by 2.2%.
The prover used rescaled weights. vLLM 0.35.0 used NVIDIA's BF16 weights on prompts of 1,024 tokens from the same sample texts.
It ran in eager mode, without torch.compile and CUDA graphs, with one layout across the cards. We timed no other.
Only the weight commitment used the published PRF key. It leaves the weights visible.
The safeguard, copies and batches still use secret keys. FlashProve has no hiding theorem for this combination.
Each successful attempt had one warm-up and three timed rounds.
Anthropic's comparison used FP8 experts on H100s with a different model.
Only the prover's own unproved tool checked the timed proofs. No client verifier checked a proof of 112.
In a separate proof the full client check with Lean passed for eight real next tokens of cut-off text.
The verifier key was unlisted. We built the proved verifier (fv, without fast/) and Lean's programs ourselves.
Neither build was on FlashProve's lists. The client returned this verdict.
PASSED (an unlisted verifier key, the safeguard on trust, state space drops old tokens, and floors and clamps go untold, with Lean, with the proved verifier on all proofs, one by one)
NVLS was disabled after runs with it failed. With it vLLM may read faster, raising the factor at the same proving speed."""


def kept(name):
    """The stored file, read once, so that the numbers come from the bytes that were checked."""
    data = (DATA / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != STORED[name]:
        raise SystemExit(f"NO RESULT: {name} isn't the stored file")
    return data.decode()


def main(args):
    stored = not args
    if stored:
        first, more, traffic, m8, m112 = map(kept, STORED)
        passes, logs = [first, more], [("8", m8), ("112", m112)]
    else:
        files, *logs = args
        traffic = Path(logs.pop(0)).read_text() if logs and "=" not in logs[0] else None
        if not logs:
            raise SystemExit(__doc__)
        names = files.split(",")
        if len(names) not in (1, 2) or not all(names):
            raise SystemExit("NO RESULT: name a first pass and optionally one --more pass")
        passes = [Path(name).read_text() for name in names]
        logs = [(n, Path(path).read_text()) for n, path in (item.split("=", 1) for item in logs)]
    base = reading(*(text.splitlines() for text in passes))
    rows = [proving(text, int(n)) for n, text in logs]
    if len({r["slots"] for r in rows}) != len(rows):
        raise SystemExit("NO RESULT: repeated prover batch size")
    notes = NOTES if stored else "The run notes apply only to the stored runs of 27 December 2026."
    if traffic is not None:
        plain, free = without(base, json.loads(traffic))
        notes += (f"\nRemoving all estimated traffic time would take plain prefill from {plain:,.0f} to "
                  f"{free:,.0f} tokens a second ({free / plain:.2f} times). This rough estimate gives no bound.")
    print(*table(base, rows), "", notes, sep="\n")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as e:
        raise SystemExit(f"NO RESULT: {e}") from e
