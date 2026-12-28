"""Rebuild the plan locally, replay all 40 frames, compute one master and check all four Rust verdicts."""
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from split import bind, forty
from split.one_head import public_head, public_id
from split.one_resources import GB, available, room
from split.one_values import receipt


def check(work):
    base = Path(os.environ["CHECK_WORK"])
    proofs, trust = (Path(os.environ[k]) for k in ("BACK", "CHECKER"))
    value = receipt(trust)
    if "ONE_RECEIPT" in os.environ and value != os.environ["ONE_RECEIPT"]:
        raise ValueError("different trusted checker receipt")
    print("checker receipt", value, flush=True)
    pin = (trust / "pin.txt").read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}", pin) or (trust/"request").read_bytes() != (proofs/"request").read_bytes():
        raise ValueError("invalid trusted release pin or different requests")
    code = forty.digest(Path("../one-code.sha256"))
    plan, rows = base / ("plan-" + code), work / "rows"
    rows.mkdir()
    t = monotonic()
    room("local audit", work, 1, 4)
    if not plan.exists():
        tmp = work / "plan"
        sp.run([sys.executable, "-m", "split.one_cases", "plan", "full", tmp], check=True)
        forty.write(tmp / "local.json", json.dumps(forty.describe(tmp, forty.PLAN)))
        tmp.rename(plan)
    identity = forty.describe(plan, forty.PLAN)
    if (json.loads((plan / "local.json").read_text()) != identity or
            json.loads((trust / "plan.json").read_text()) != identity):
        raise ValueError("different program or setup from the checker")
    print("local plan and audit", round(monotonic()-t, 2), "s")
    t = monotonic()
    room("public replay", work, 6, 6)
    sp.run([sys.executable, "-m", "split.one_values", "replay"], check=True,
           env=os.environ | dict(ROWS=str(rows), TMPDIR=str(work)))
    print("checked all six walk digests per layer and regenerated nine public files each", round(monotonic()-t, 2), "s")
    # Cache only in a local private CHECK_WORK. Recheck all program and row hashes before reuse.
    cache = base / "one-head.json"
    key = [code, identity, forty.digest(trust/"checked.json")]
    prior = json.loads(cache.read_text()) if cache.exists() else {}
    if prior.get("key") == key:
        head = bytes.fromhex(prior["head"])
        print("reused local public master")
    else:
        threads = int(os.environ.get("THREADS", 18))
        if available() < 33*GB:
            threads = min(threads, 8)
        room("public master", work, .1, 24 if threads <= 8 else 32)
        t = monotonic()
        binary = work / "head"
        sp.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-march=native", "-pthread",
                "split/one_head.cpp", "-o", binary], check=True)
        head = public_head(plan, rows, binary, threads)
        forty.write(cache, json.dumps(dict(key=key, head=head.hex())))
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
        print("streamed public master", round(monotonic()-t, 2), "s, largest child", round(peak/1e9, 3), "GB")
    t = monotonic()
    room("Rust", work, .1, 4)
    wanted = dict(weights=pin, safeguard=public_id(plan, head))
    opts = SimpleNamespace(verifier=os.environ["VERIFIER"], plan=plan, proofs=proofs, toy=True)
    bind.verify(opts, wanted)
    print("YES TOY (test keys) one batch for 40 layers, index and both ties", round(monotonic()-t, 2), "s", wanted)


if __name__ == "__main__":
    with (Path(os.environ["CHECK_WORK"]) / ".lock").open("a") as lock, TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(Path(temp))
