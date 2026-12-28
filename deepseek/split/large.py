"""python3 -m split.large OUT [setting=value ...]: plans the function at DeepSeek-V4.1-Flash's sizes. Nothing is proved."""
import sys, time
from pathlib import Path
from functions.exact import rules
rules.EXPERTS = 512  # its own limit of 256 is that of a Lean statement
from split.rules import Split, settings
REAL = {"cards": 8, "slots": 1, "positions": 256, "layers": 40, "width": 5120, "heads": 4, "sources": 2, "neurons": 2304,
        "experts": 384, "ends": None, "everywhere": True, "hashed": "y"}
if __name__ == "__main__":
    c, start, out = REAL | settings(sys.argv), time.time(), Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    F = rules.planner(c, "25MB", Split).run(); F.finish(out / "program", setup=out / "setup")
    print(c); print(F.report()); print(f"planned in {time.time() - start:.0f} s, {c['cards'] * c['slots'] * c['positions']} uses of an expert a layer")
