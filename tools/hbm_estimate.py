#!/usr/bin/env python3
"""Per-card HBM estimate for FlashProve's bf16 hybrid shape, and slots per card.

The arithmetic is copied from upstream FlashProve (Apache-2.0), at the commit
pinned in configs/flashprove-limits.json:
  functions/exact/takes.py  need()     (lines 56-68)
  functions/hybrid/takes.py need()     (lines 20-24)
  spec/TAKEN.md:50                     (the same formula in prose)
Upstream calls these "fits to loads": estimates fitted to measured loads at
sizes up to the hidden-bf16 class bounds. Applied to Ultra they are an
EXTRAPOLATION outside the fitted range. Label every number taken from here
"estimated (hbm_estimate.py)" in documents.

The "room" of a card is upstream's ROOM = 88e9 bytes for an 80 GB H100
(functions/exact/takes.py:20). For other cards we scale it by HBM capacity
(an assumption, stated in RFC 0009): room = 88e9 * HBM_GB / 80.

Usage:
  python3 tools/hbm_estimate.py configs/nemotron-3-ultra.json [--hbm 80 141 192]
  python3 tools/hbm_estimate.py --class-bounds      # upstream hidden-bf16 class: reproduces 13/6/2/1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemotron_params import sizes  # noqa: E402

HEAD = 128
ROOM_H100 = 88e9
LENGTHS = (1024, 2048, 4096, 8192)

# Upstream's hidden-bf16 class bounds (functions/hybrid/rules.py:23-38, examples/hidden-bf16.model).
CLASS_BOUNDS = dict(width=5120, heads=48, sources=8, neurons=8192, experts=128, lines=262144, alone=[16384, 0],
                    pool=512, chosen=22, latent=1024, picked=2688, shared=5376, scan_heads=128, groups=8)


def frame_from_config(cfg: dict) -> dict:
    """The shape a public NemotronH text would get: its own sizes, no gated MLP or one-expert MoE."""
    s = sizes(cfg)
    return dict(width=s["d_model"], heads=s["attn_heads"], sources=s["kv_heads"], neurons=s["expert_hidden"],
                experts=0, lines=s["vocab"], alone=[0], pool=s["experts"], chosen=s["top_k"], latent=s["latent"],
                picked=s["expert_hidden"], shared=s["shared_hidden"], scan_heads=s["mamba_heads"],
                groups=s["mamba_groups"])


def _exact_need(c: dict, slots: int, n: int, mixers=(), others=()) -> float:
    rows, d, lines, q, k = slots * n, c["width"], c["lines"], HEAD * c["heads"], HEAD * c["sources"]
    late = n > 7 * 1024
    scores = rows * (n + 32) // 2 * c["heads"] * (25.5 if late else 30.5)
    halves = [(92 * rows * (x or 2 * c["neurons"]), 3 * c["width"] * (x or c["neurons"] * (1 + c["experts"] // 8)))
              for x in c["alone"]]

    def most(blocks):
        return max(x for x, _ in blocks), max(w for _, w in blocks)

    (first, w), (second, more) = most([(rows * (100 * q + 91 * k) + scores, 2 * d * (q + k)), *mixers]), \
        most([*halves, *others])
    at_once = max((7 << 28) // lines // n, 1)
    own = slots + at_once // 4
    turn = min(slots, -(-own // -(-own // at_once))) * n
    a = 7.7e9 + rows * (108_000 + 101 * d) + first + second + (2.25 if late else 4.2) * (w + more) + 1.7 * lines * d
    b = 28.8e9 + rows * (14 * d + 93 * q + 83 * k) + second / 16 + (2.5 if late else 0.2) * (w + more) \
        + lines * (14.8 * turn + 1.7 * rows + 2.6 * d)
    return max(a, b)


def need(c: dict, slots: int, n: int) -> float:
    """Bytes on one card for `slots` slots per card of `n` positions (functions/hybrid/takes.py:20-24)."""
    rows, d = slots * n, c["width"]
    pool, chosen, latent, picked, shared, heads, groups = (
        c[key] for key in ("pool", "chosen", "latent", "picked", "shared", "scan_heads", "groups"))
    scan = (rows * (14_400 * heads + 12_000 * groups), d * (192 * heads + 256 * groups))
    experts = rows * ((25 + 21 * (chosen == 32)) * chosen * picked + 83 * shared + 100 * (latent + pool))
    return 3.5e9 + _exact_need(c, slots, n, [scan], [(experts, 2 * d * (latent + shared) + pool // 4 * latent * picked)])


def most_slots(c: dict, n: int, room: float) -> int:
    best = 0
    for slots in range(1, 2**16 // n + 1):
        if need(c, slots, n) <= room:
            best = slots
        else:
            break
    return best


def table(c: dict, hbm_gbs: list[float]) -> list[dict]:
    rows = []
    for gb in hbm_gbs:
        room = ROOM_H100 * gb / 80
        per_card = {n: most_slots(c, n, room) for n in LENGTHS}
        rows.append({"hbm_gb": gb, "room_bytes": room,
                     "slots_per_card": per_card,
                     "requests_per_batch": {n: 8 * s for n, s in per_card.items()},
                     "need_at_one_slot_gb": {n: round(need(c, 1, n) / 1e9, 1) for n in LENGTHS}})
    return rows


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", nargs="?", type=Path)
    ap.add_argument("--class-bounds", action="store_true", help="use upstream's hidden-bf16 class bounds")
    ap.add_argument("--hbm", type=float, nargs="+", default=[80, 141, 192], help="HBM per card, GB")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.class_bounds:
        c, name = CLASS_BOUNDS, "upstream hidden-bf16 class bounds"
    elif args.config:
        c, name = frame_from_config(json.loads(args.config.read_text())), str(args.config)
    else:
        ap.error("give a config or --class-bounds")
    rows = table(c, args.hbm)
    if args.json:
        print(json.dumps({"frame": c, "rows": rows}, indent=2))
        return 0
    print(f"{name}  (ESTIMATE: upstream's fitted formula; outside its fitted range for models wider than the class)")
    print(f"{'HBM GB':>7} {'room GB':>8}  " + "  ".join(f"{n:>5}" for n in LENGTHS) + "   slots per card (x8 = requests per batch)")
    for r in rows:
        print(f"{r['hbm_gb']:>7.0f} {r['room_bytes'] / 1e9:>8.1f}  "
              + "  ".join(f"{r['slots_per_card'][n]:>5}" for n in LENGTHS))
    print("bytes at one slot per card (GB): " + ", ".join(f"{n}: {v}" for n, v in rows[0]["need_at_one_slot_gb"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
