"""Check two prover plans before reusing a site's commitments.

Run python3 path/to/same.py PLAN8 PLAN112 from the FlashProve root.
The planner compares each stack separately (upstream:plan/common.py:149-158).
"""
import json
import sys
from pathlib import Path


def frames(plan):
    with (plan / "proof.jsonl").open() as f:
        header = json.loads(next(f))
    return header["model"], header["safeguard"]


def setup(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    # Only the slot count may differ in the two commitment programs.
    rows[0]["config"]["slots"] = 0
    return rows


def check(a, b, part):
    for stack in ("weights", "safeguard"):
        (x, rows), (y, other) = (part(p / "setup.jsonl", stack) for p in (a, b))
        if (x | {"config": 0}) != (y | {"config": 0}) or rows != other:
            raise SystemExit(f"{stack} commitment rows or frames differ")
    if frames(a) != frames(b):
        raise SystemExit("batch program frames differ")
    for name in ("setup.jsonl", "guard.setup.jsonl"):
        if setup(a / "0" / name) != setup(b / "0" / name):
            raise SystemExit(f"commitment programs differ in {name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.path.insert(0, str(Path.cwd()))
    from plan.common import part
    check(Path(sys.argv[1]), Path(sys.argv[2]), part)
    print("Both plans commit the same rows under the same frames.")
