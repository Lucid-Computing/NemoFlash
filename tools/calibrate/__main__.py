"""CLI for RFC 0008's calibration tooling.

  python3 -m tools.calibrate plan CONFIG [--tokens N] [--ranks 8] [--json]
  python3 -m tools.calibrate ranges [--json]
  python3 -m tools.calibrate merge OUT IN...
  python3 -m tools.calibrate decide STATS [--control SUPER_STATS] --out DIR [--eval F] [--control-eval F]
  python3 -m tools.calibrate run CONFIG --checkpoint DIR --corpus FILE --upstream DIR --out STATS
                                    [--rank R --world W --device cuda:0] [--dry]
  python3 -m tools.calibrate parity --upstream DIR [--seed 0] [--lengths 21,40] [--floor] [--tol 1e-4]

Run from the repository root (`tools` is then a namespace package), or as
`python3 tools/calibrate/__main__.py ...` from anywhere: the file puts tools/ on sys.path and
imports the package as `calibrate`. `run` needs torch and safetensors (P1/P3); `parity` needs torch,
transformers and safetensors (the writer venv, on CPU); the rest is stdlib.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a file: import the package by path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import calibrate as _pkg  # noqa: E402
    from calibrate import decide as D, forward as FW, parity as PA, ranges as R, stats as S  # noqa: E402
else:
    from . import decide as D, forward as FW, parity as PA, ranges as R, stats as S


def _plan(a) -> int:
    cfg = json.loads(Path(a.config).read_text())
    p = FW.plan(cfg, tokens=a.tokens, ranks=a.ranks, max_len=a.max_len, card_gb=a.card_gb)
    print(json.dumps(p, indent=1) if a.json else FW.format_plan(p))
    return 0


def _ranges(a) -> int:
    rows = R.table()
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    for r in rows:
        ends = []
        for side in ("low", "high"):
            e = r[side]
            if e:
                pow2 = "" if e["log2"] is None else " (2^%g)" % e["log2"]
                ends.append(f"{side}={e['value']:g}{pow2}")
        ends = " ".join(ends)
        print(f"{r['id']:3s} {r['level']:11s} {r['quantity']}: {ends or '-'}")
        print(f"    {'; '.join(r['citations'])}")
    return 0


def _merge(a) -> int:
    total = S.merge_files(a.out, a.inputs)
    print(f"merged {len(a.inputs)} file(s): {len(total.acc)} accumulators, ranks {total.meta.get('ranks', [])} -> {a.out}")
    return 0


def _decide(a) -> int:
    stats = S.Stats.load(a.stats)
    control = S.Stats.load(a.control) if a.control else None
    ev = json.loads(Path(a.eval).read_text()) if a.eval else None
    cev = json.loads(Path(a.control_eval).read_text()) if a.control_eval else None
    result = D.decide(stats, control, ev, cev)
    D.write_outputs(result, stats, a.out, control, ev)
    for rid, row in result["rows"].items():
        print(f"{rid:4s} {row['outcome']}")
    print(f"wrote {a.out}/verdict.md, summary.json, gain_bits_by_layer.json, histograms.json, manifest.json"
          f"{'; re-measure required' if result['requires_remeasure'] else ''}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tools.calibrate", description="RFC 0008 calibration tooling")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="the dry plan: blocks, hooks, memory estimate (no torch)")
    p.add_argument("config")
    p.add_argument("--tokens", type=float, default=4.5e6)
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--card-gb", type=float, default=141.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_plan)

    p = sub.add_parser("ranges", help="RFC 0008 §1's inventory with citations")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_ranges)

    p = sub.add_parser("merge", help="merge ranks' statistics files exactly")
    p.add_argument("out")
    p.add_argument("inputs", nargs="+")
    p.set_defaults(fn=_merge)

    p = sub.add_parser("decide", help="§6's rules and §7's files")
    p.add_argument("stats")
    p.add_argument("--control", help="Super's statistics, the bar")
    p.add_argument("--eval", help="§5's eval-sample.json for this model ({'median_kl': ...})")
    p.add_argument("--control-eval", help="the same for Super")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=_decide)

    p = sub.add_parser("parity", help="test plan 1 on CPU: forward.py against transformers' NemotronH, tiny and random")
    p.add_argument("--upstream", required=True, help="upstream FlashProve at the pin (spec/semantics/bf16_mixed.json)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lengths", default="21,40", help="token counts of the texts, comma-separated")
    p.add_argument("--floor", action="store_true", help="leave transformers' 0.001 step floor on")
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--keep", help="write the toy checkpoint here (default: a temporary folder)")
    p.add_argument("--json", help="also write the report as JSON here")
    p.set_defaults(fn=PA.main)

    p = sub.add_parser("run", help="the float32 forward (torch; written, not run)")
    p.add_argument("config")
    p.add_argument("--checkpoint")
    p.add_argument("--corpus")
    p.add_argument("--upstream", help="the FlashProve checkout at the pin, for the score table")
    p.add_argument("--out")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--hf-revision", default="unknown")
    p.add_argument("--fork-commit", default="unknown")
    p.add_argument("--nemoflash-commit", default="unknown")
    p.add_argument("--hardware-record", default="unknown")
    p.add_argument("--logits-for", help="a file of text ids whose final logits §5 needs")
    p.add_argument("--logits-out", default="out/calibration-logits.pt")
    p.add_argument("--tokens", type=float, default=4.5e6, help="for --dry")
    p.add_argument("--dry", action="store_true", help="print the plan and stop (no torch)")
    p.set_defaults(fn=FW.run)

    a = ap.parse_args(argv)
    if a.cmd == "run" and not a.dry:
        missing = [k for k in ("checkpoint", "corpus", "upstream", "out") if getattr(a, k) is None]
        if missing:
            ap.error("run needs " + ", ".join("--" + k for k in missing) + " (or --dry)")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
