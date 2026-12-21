"""RFC 0008 §6's decision rules as code, and §7's output files. Pure standard library.

Outcomes, per range over all layers:
  accept        - the range holds Ultra with §6's margin
  data          - a per-model data change: gain_bits_by_layer overrides; requires a re-measure
  lean          - a Lean change, routed through RFC 0005 (Mamba ranges) or RFC 0006 (expert ranges)
  review        - §6 gives no outcome for what was measured (a gap in the table, or a measure the
                  rule needs and the run did not make); a human decides, and the reason says why
  not measured  - the statistics lack what the rule reads; never read as accept

The thresholds are ranges.HEADROOM_OCTAVES, FAINT_ACCEPT, ... (§6's, ours, unproved).

E1/E2/E3, one MoE layer and one gain at a time (latent -> p, from "moe.routed_a"; shared -> q,
from "moe.shared_a"). With e the exponent, the clamp sits at 2^(15 + e) and the floor at
2^(e - 13) in the float32 model's units (ranges.py's header). The float32 sums do not depend on
e, and both ends are whole powers of two, so the histograms give the hits and faint share at
any e exactly; we still mark every override `requires_remeasure`, as §6 asks, because the
proved function's end-to-end check (§5) must be redone on the member converted with it.
  1. e0 = the converter's exponent (stats.converter_power_exponent of :57).
  2. Accept if the converter does not refuse e0, the headroom is >= 2 octaves over all slices
     with no hits, and the faint share (mass under the floor) is <= 2^-12.
  3. Else try e0 +- 1, +- 2 (a larger e moves sums away from the clamp and toward the floor;
     experts_frame.py:69 stores gain / 2^e): the nearest that passes 2 and that the converter
     itself would take (its weight-side assert, experts_frame.py:65-67, and no bit lost, :68,
     where the run recorded them) is a data change. A refused e0 needs a fully checked
     replacement. Without one E3 goes to review and no setup gains are written.
  4. Else: Lean (E2) if every candidate has hits on non-stress texts; Lean (E1) if every
     candidate has a faint share > 2^-10; Lean if none clears both. Otherwise the nearest
     candidate with no non-stress hits and a faint share <= 2^-10 is a partial data change
     (stress-only hits or a faint share in (2^-12, 2^-10] remain), or review if that is e0.

gains.json is what the fork's run/setup.py --gains reads (series 7, functions/hybrid/gains.py there):
  {"gain_bits_by_layer": [[p, q], ...], "reasons": ["...", ...]}
one pair and one reason per MoE block, in block order, and no other key; gains.py maps the pairs
onto the converter's per-layer list itself. It is written only when every pair is known.

gain_bits_by_layer.json keeps the same pairs with their provenance:
  {
    "format": "nemoflash/gain-bits/v1",
    "model": ..., "hf_revision": ..., "requires_remeasure": bool,
    "pairs":   [[p, q], ...],            # one per MoE layer, in block order (48 for Ultra)
    "reasons": ["...", ...],             # one per pair, same order
    "moe_layers": [i, ...],              # the FlashProve layer index of each pair (null if unknown)
    "blocks":     [b, ...],              # the checkpoint block index of each pair
    "gain_bits_by_layer": [null | [p, q], ...],
        # ready for the converted member's config.json: indexed by FlashProve layer, as the
        # converter reads c["gain_bits_by_layer"][int(name[5:])] with name = f"layer{i}"
        # (upstream:functions/hybrid/experts_frame.py:126; functions/hybrid/frame.py:104-105);
        # null where a layer has no MoE half (never read there). null as a whole if the
        # FlashProve layer count is unknown.
    "entries": [{"block", "flashprove_layer", "pair", "converter", "source": {"p", "q"},
                 "reason"}, ...]       # the same, with the converter's own choice beside ours
  }
p and q are integers in [-24, 24]; the converter divides the latent and shared gains by 2^p
and 2^q and asserts that no bit is lost (experts_frame.py:68).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

from . import VERSION
from . import ranges as R
from .stats import Accumulator, Stats, centred_exponent, converter_exponent, converter_power_exponent

STRESS = ("stress",)
SIDES = (("latent", "moe.routed_a", "p"), ("shared", "moe.shared_a", "q"))
ORDER = ("accept", "data", "review", "not measured", "lean")   # worst last


def _worse(a: str, b: str) -> str:
    return a if ORDER.index(a) >= ORDER.index(b) else b


def _fmt(x, digits=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.{digits}e}"
        return f"{x:.{digits}f}"
    return str(x)


def _log2(x):
    return math.log2(x) if x and x > 0 else None


# ---------------------------------------------------------------------------- E1 / E2 / E3


def _converter_e(info: dict) -> int | None:
    """The exponent the converter would use for one gain, from the run's weight-side record."""
    if info.get("converter_e") is not None:
        return int(info["converter_e"])
    if info.get("sizes_max") is None:
        return None
    e = converter_exponent(float(info["sizes_max"]))
    ok = info.get("lossless")
    return converter_power_exponent(e, None if ok is None else (lambda k: int(k) in set(ok)))


def _converter_takes(info: dict, e: int) -> tuple[bool | None, list[str]]:
    """Would the converter take exponent e given? Its weight-side assert (experts_frame.py:65-67)
    and its no-bit-lost assert (:68), where the run recorded what they read."""
    why, ok = [], True
    if not -R.EXPONENT_LIMIT <= e <= R.EXPONENT_LIMIT:
        return False, [f"2^{e} is outside the converter's 2^-24..2^24"]
    lossless = info.get("lossless")
    if lossless is not None and e not in set(int(k) for k in lossless):
        ok = False
        why.append(f"gain / 2^{e} would lose a bit (experts_frame.py:68)")
    if info.get("sizes_max") is not None and info.get("reach") is not None:
        if not float(info["sizes_max"]) * float(info["reach"]) < 2.0 ** (e + 15):
            ok = False
            why.append(f"weight-side clamp test fails at 2^{e} (experts_frame.py:66)")
    faint, usual = (info.get("faint_by_e") or {}).get(str(e)), info.get("usual")
    if faint is not None and usual is not None and not float(faint) <= float(usual) / 2**12:
        ok = False
        why.append(f"weight-side faint test fails at 2^{e} (experts_frame.py:66)")
    complete = all(x is not None for x in (lossless, info.get("sizes_max"), info.get("reach"), faint, usual))
    return (ok if complete or not ok else None), why


def _state(all_: Accumulator, main: Accumulator | None, e: int) -> dict:
    clamp = e + R.CLAMP_LOG2
    hits_all = all_.count_at_or_above(clamp)
    hits_main = main.count_at_or_above(clamp) if main is not None else 0
    peak = all_.max_val[0] if all_.max_val and all_.max_val[0] > 0 else None
    peak_main = main.max_val[0] if main is not None and main.max_val and main.max_val[0] > 0 else None
    headroom = None if peak is None else clamp - math.log2(peak)
    headroom_main = None if peak_main is None else clamp - math.log2(peak_main)
    faint = all_.mass_share_below(e + R.FLOOR_LOG2)
    if hits_main > 0:
        e2 = "main_hits"
    elif hits_all > 0:
        e2 = "stress_only"
    elif headroom is not None and headroom < R.HEADROOM_OCTAVES:
        e2 = "thin"
    else:
        e2 = "ok"
    if faint is None:
        e1 = "not measured"
    elif faint <= R.FAINT_ACCEPT:
        e1 = "ok"
    elif faint <= R.FAINT_LEAN:
        e1 = "band"
    else:
        e1 = "over"
    return {"e": e, "hits": hits_all, "hits_non_stress": hits_main, "headroom_octaves": headroom,
            "headroom_non_stress_octaves": headroom_main, "faint_share": faint,
            "faint_share_at_converter_line": all_.mass_share_below(e + R.FAINT_LOG2),
            "e1": e1, "e2": e2}


def decide_gain(stats: Stats, block: int, side: str, hook: str) -> dict:
    all_ = stats.merged(block, hook)
    info = (stats.layers.get(block, {}).get("gains") or {}).get(side, {})
    out = {"block": block, "side": side, "hook": hook}
    if all_ is None or all_.count == 0:
        return out | {"outcome": "not measured", "cause": [], "reasons": [f"no {hook} statistics"]}
    main = stats.merged(block, hook, [s for s in stats.slices() if s not in STRESS])
    e0 = _converter_e(info)
    peak = all_.max_val[0] if all_.max_val and all_.max_val[0] > 0 else None
    out["centred_e"] = centred_exponent(peak) if peak else None
    out["peak"] = all_.max_val
    if e0 is None:
        return out | {"outcome": "not measured", "cause": [], "e0": None,
                      "reasons": ["the converter's exponent is unknown: the run recorded no weight-side sizes"]}
    s0 = _state(all_, main, e0)
    takes0, why0 = _converter_takes(info, e0)
    refused = takes0 is False
    out |= {"e0": e0, "at_e0": s0, "converter_takes": takes0, "converter_why": why0}
    if s0["e1"] == "not measured":
        return out | {"outcome": "not measured", "cause": ["E1"], "chosen": None if refused else e0,
                      "reasons": [f"{hook} kept no mass: the faint share cannot be read"]}
    if not refused and s0["e2"] == "ok" and s0["e1"] == "ok":
        return out | {"outcome": "accept", "cause": [], "chosen": e0, "shift": 0,
                      "reasons": [f"at the converter's 2^{e0}: headroom {_fmt(s0['headroom_octaves'], 2)} "
                                  f"octaves, 0 hits, faint share {_fmt(s0['faint_share'])}"]}
    cause = [r for r, bad in (("E2", s0["e2"] != "ok"), ("E1", s0["e1"] != "ok")) if bad]
    if refused:
        cause.append("E3")
    # Toward the clamp's relief first if E2 is the problem, toward the floor's if E1 is.
    up_first = "E2" in cause
    shifts = []
    for k in R.SHIFTS:
        shifts += [k, -k] if up_first else [-k, k]
    cands = []
    for k in shifts:
        e = e0 + k
        if not -R.EXPONENT_LIMIT <= e <= R.EXPONENT_LIMIT:
            continue
        takes, why = _converter_takes(info, e)
        cands.append((k, _state(all_, main, e), takes, why))
    out["candidates"] = [{"shift": k, **st, "converter_takes": t, "converter_why": w} for k, st, t, w in cands]
    usable = [(k, st) for k, st, t, _ in cands if t is True or (t is None and not refused)]
    takes = {k: t for k, _, t, _ in cands}
    unknown = " (the converter's weight-side test at it was not recorded)"
    original = ", ".join(why0) if refused else _describe(s0)
    for k, st in usable:
        if st["e2"] == "ok" and st["e1"] == "ok":
            return out | {"outcome": "data", "cause": cause, "chosen": e0 + k, "shift": k, "partial": False,
                          "reasons": [f"at the converter's 2^{e0}: {original}; 2^{e0 + k} clears both "
                                      f"(headroom {_fmt(st['headroom_octaves'], 2)} octaves, faint share "
                                      f"{_fmt(st['faint_share'])}){unknown if takes[k] is None else ''}; re-measure"]}
    if refused:
        return out | {"outcome": "review", "cause": cause, "chosen": None,
                      "reasons": [f"{original}. No checked shift by one or two powers clears both activation limits."]}
    pool = [(0, s0)] + usable
    if all(st["e2"] == "main_hits" for _, st in pool):
        return out | {"outcome": "lean", "cause": ["E2"], "chosen": e0,
                      "reasons": [f"hits on non-stress texts at every exponent 2^{e0 - 2}..2^{e0 + 2} the converter "
                                  f"takes ({_describe(s0)} at 2^{e0}): RFC 0006"]}
    if all(st["e1"] == "over" for _, st in pool):
        return out | {"outcome": "lean", "cause": ["E1"], "chosen": e0,
                      "reasons": [f"faint share over 2^-10 at every exponent tried ({_describe(s0)} at 2^{e0}): RFC 0006"]}
    partial = [(k, st) for k, st in pool if st["e2"] != "main_hits" and st["e1"] in ("ok", "band")]
    if not partial:
        return out | {"outcome": "lean", "cause": ["E1", "E2"], "chosen": e0,
                      "reasons": ["no exponent clears both E1 and E2: RFC 0006"]}
    k, st = min(partial, key=lambda kv: (abs(kv[0]), kv[0] < 0 if up_first else kv[0] > 0))
    if k == 0:
        return out | {"outcome": "review", "cause": cause, "chosen": e0, "shift": 0,
                      "reasons": [f"at the converter's 2^{e0}: {_describe(s0)}; no shift does better without "
                                  f"breaking the other end; §6 gives no outcome"]}
    return out | {"outcome": "data", "cause": cause, "chosen": e0 + k, "shift": k, "partial": True,
                  "reasons": [f"at the converter's 2^{e0}: {_describe(s0)}; 2^{e0 + k} leaves {_describe(st)} "
                              f"(partial: stress-only hits or a faint share in (2^-12, 2^-10] remain); re-measure"]}


def _describe(st: dict) -> str:
    bits = []
    if st["e2"] == "main_hits":
        bits.append(f"{st['hits_non_stress']} clamp hits on non-stress texts")
    elif st["e2"] == "stress_only":
        bits.append(f"{st['hits']} clamp hits, on stress texts only")
    elif st["e2"] == "thin":
        bits.append(f"headroom {_fmt(st['headroom_octaves'], 2)} octaves (< {R.HEADROOM_OCTAVES})")
    if st["e1"] in ("band", "over"):
        bits.append(f"faint share {_fmt(st['faint_share'])} (> 2^-12)")
    return ", ".join(bits) or "clear"


def decide_gains(stats: Stats) -> list[dict]:
    blocks = sorted(set(stats.layers_with("moe.routed_a")) | set(stats.layers_with("moe.shared_a"))
                    | {b for b, i in stats.layers.items() if i.get("kind") == "E"})
    out = []
    for b in blocks:
        info = stats.layers.get(b, {})
        sides = {side: decide_gain(stats, b, side, hook) for side, hook, _ in SIDES}
        out.append({"block": b, "flashprove_layer": info.get("flashprove_layer"), "sides": sides})
    return out


# ---------------------------------------------------------------------------- the other ranges


def _row(outcome="not measured", reasons=None, worst=None, layers=None) -> dict:
    return {"outcome": outcome, "reasons": list(reasons or []), "worst": worst, "layers": layers or {}}


def _gain_rows(gains: list[dict]) -> dict:
    rows = {k: _row("accept") for k in ("E1", "E2", "E3")}
    if not gains:
        return {k: _row("not measured", ["no MoE layer measured"]) for k in rows}
    worst_faint, worst_head = None, None
    for g in gains:
        for side, s in g["sides"].items():
            where = f"block {g['block']} {side}"
            o, cause = s["outcome"], s.get("cause", [])
            st = s.get("at_e0") or {}
            if st.get("faint_share") is not None and (worst_faint is None or st["faint_share"] > worst_faint[0]):
                worst_faint = (st["faint_share"], where)
            if st.get("headroom_octaves") is not None and (worst_head is None or st["headroom_octaves"] < worst_head[0]):
                worst_head = (st["headroom_octaves"], where)
            for rid in ("E1", "E2"):
                if o == "not measured":
                    rows[rid]["outcome"] = _worse(rows[rid]["outcome"], "not measured")
                    rows[rid]["reasons"].append(f"{where}: {s['reasons'][0]}")
                elif rid in cause:
                    rows[rid]["outcome"] = _worse(rows[rid]["outcome"], o)
                    rows[rid]["reasons"].append(f"{where}: {o}: {s['reasons'][0]}")
            if o == "data":
                rows["E3"]["outcome"] = _worse(rows["E3"]["outcome"], "data")
                rows["E3"]["reasons"].append(f"{where}: override 2^{s['e0']} -> 2^{s['chosen']}")
            elif o == "not measured":
                rows["E3"]["outcome"] = _worse(rows["E3"]["outcome"], "not measured")
            elif "E3" in cause:
                rows["E3"]["outcome"] = _worse(rows["E3"]["outcome"], o)
                rows["E3"]["reasons"].append(f"{where}: {s['reasons'][0]}")
            elif o in ("lean", "review"):
                rows["E3"]["reasons"].append(f"{where}: no override settles it ({o}); see E1/E2")
    rows["E1"]["worst"] = None if worst_faint is None else f"faint share {_fmt(worst_faint[0])} at the converter's exponent ({worst_faint[1]})"
    rows["E2"]["worst"] = None if worst_head is None else f"headroom {_fmt(worst_head[0], 2)} octaves at the converter's exponent ({worst_head[1]})"
    n = sum(1 for g in gains for s in g["sides"].values() if s["outcome"] == "data")
    rows["E3"]["worst"] = f"{n} override(s) of {2 * len(gains)} gains"
    for rid in ("E1", "E2", "E3"):
        if rows[rid]["outcome"] == "accept" and not rows[rid]["reasons"]:
            rows[rid]["reasons"].append(f"all {len(gains)} MoE layers clear it at the converter's exponents")
    return rows


def _router_row(stats: Stats) -> dict:
    blocks = sorted({int(k.split("|")[0]) for k in stats.router})
    if not blocks:
        return _row("not measured", ["no router statistics"])
    row, least = _row("accept"), None
    for b in blocks:
        r = stats.merged_router(b)
        a = r.agreement
        if a is None:
            continue
        if least is None or a < least[0]:
            least = (a, b)
        if a < R.ROUTER_LEAN:
            row["outcome"] = _worse(row["outcome"], "lean")
            row["reasons"].append(f"block {b}: top-k agreement {a:.5f} < 99%: RFC 0006")
        elif a < R.ROUTER_ACCEPT or r.disagree_out_of_band:
            row["outcome"] = _worse(row["outcome"], "review")
            row["reasons"].append(f"block {b}: agreement {a:.5f}, {r.disagree_out_of_band} disagreement(s) "
                                  f"outside E4's band: between §6's accept and Lean columns")
        row["layers"][str(b)] = r.to_json() | {"agreement": a}
    row["worst"] = None if least is None else f"agreement {least[0]:.5f} (block {least[1]})"
    if row["outcome"] == "accept":
        row["reasons"].append(f"all {len(blocks)} MoE layers: agreement >= 99.9%, every disagreement within E4's band")
    return row


def _bonus_row(stats: Stats) -> dict:
    counts = {b: i["bonus_bits_under"] for b, i in stats.layers.items() if i.get("bonus_bits_under") is not None}
    if not counts:
        return _row("not measured", ["the run recorded no bonus check"])
    bad = {b: n for b, n in counts.items() if n}
    if bad:
        return _row("review", [f"block {b}: {n} bonus value(s) with bits under 2^-133 (§6 has no rule for E5)"
                               for b, n in sorted(bad.items())], worst=f"{sum(bad.values())} values")
    return _row("accept", [f"no bonus has a bit under 2^-133 in {len(counts)} layers"], worst="0 values")


def _scale_row(stats: Stats) -> dict:
    cfg = stats.meta.get("config") or {}
    scale = cfg.get("routed_scaling_factor")
    if scale is None:
        return _row("not measured", ["no routed_scaling_factor in the run's config"])
    if R.fits_one_bf16(float(scale)):
        return _row("accept", [f"{scale} is one bf16 number (experts_frame.py:99's pieces test passes)"], worst=str(scale))
    return _row("review", [f"{scale} is not one bf16 number: the converter refuses it (experts_frame.py:99)"], worst=str(scale))


def _per_layer_share(stats: Stats, hook: str, bar_log2: int, quantile: float, rfc: str, slices_each=False) -> dict:
    """Rows whose rule is 'quantity <= bar at `quantile` of its items' (M4 by slice, M5)."""
    blocks = stats.layers_with(hook)
    if not blocks:
        return _row("not measured", [f"no {hook} statistics"])
    row, worst = _row("accept"), None
    allowed = round(1.0 - quantile, 12)   # 1 - 0.9999 is not 1e-4 in binary
    for b in blocks:
        groups = [[s] for s in stats.slices()] if slices_each else [None]
        for g in groups:
            a = stats.merged(b, hook, g)
            if a is None or a.count == 0:
                continue
            frac = a.share_at_or_above(bar_log2)
            label = f"block {b}" + (f" {g[0]}" if g else "")
            if worst is None or frac > worst[0]:
                worst = (frac, label)
            row["layers"][label] = {"over_bar": frac, "items": a.count}
            if frac > allowed:
                row["outcome"] = "lean"
                row["reasons"].append(f"{label}: {frac:.2e} of items over 2^{bar_log2} (> {allowed:.0e}): {rfc}")
    row["worst"] = None if worst is None else f"{worst[0]:.2e} of items over 2^{bar_log2} ({worst[1]})"
    if row["outcome"] == "accept":
        row["reasons"].append(f"<= 2^{bar_log2} at {quantile:.2%} of items in every layer" + (" and slice" if slices_each else ""))
    return row


def _step_row(stats: Stats) -> dict:
    blocks = stats.layers_with("mamba.step")
    if not blocks:
        return _row("not measured", ["no mamba.step statistics"])
    row = _row("accept")
    high = low_eff = 0
    for b in blocks:
        a = stats.merged(b, "mamba.step")
        hi = a.hits_high
        lo = stats.merged(b, "mamba.step_low_decay")   # decays where the step was under 2^-40
        eff = lo.count_at_or_above(-30) if lo is not None else (a.hits_low if a.hits_low else 0)
        high, low_eff = high + hi, low_eff + eff
        effect = stats.merged(b, "mamba.step_clamp_effect")
        if hi or eff:
            if effect is not None and effect.max_val and effect.max_val[0] > R.M1_EFFECT_BAR:
                row["outcome"] = _worse(row["outcome"], "lean")
                row["reasons"].append(f"block {b}: clamps change outputs by up to {effect.max_val[0]:.2e} relative "
                                      f"(> 2^-12): RFC 0005")
            elif effect is not None and effect.count:
                row["outcome"] = _worse(row["outcome"], "review")
                row["reasons"].append(f"block {b}: {hi} hits at 2^14.5, {eff} at 2^-40 with decay >= 2^-30; "
                                      f"output effect <= 2^-12: between §6's accept and Lean columns")
            else:
                row["outcome"] = _worse(row["outcome"], "review")
                row["reasons"].append(f"block {b}: {hi} hits at 2^14.5, {eff} at 2^-40 with decay >= 2^-30, "
                                      f"and no output-effect measure")
    row["worst"] = f"{high} hits at 2^14.5; {low_eff} effective hits at 2^-40"
    if not row["reasons"]:
        row["reasons"].append("0 hits at 2^14.5; hits at 2^-40 only where the decay is < 2^-30")
    return row


def _least_step_row(stats: Stats) -> dict:
    blocks = stats.layers_with("mamba.step")
    if not blocks:
        return _row("not measured", ["no mamba.step statistics"])
    under = sum(stats.merged(b, "mamba.step").count_below(math.floor(math.log2(0.001))) for b in blocks)
    m = [stats.merged_mass(b, "mamba.step_under_min") for b in blocks]
    shares = [x.share for x in m if x is not None and x.share is not None]
    worst = max(shares) if shares else None
    reasons = ["a documented departure (FUNCTION.md:52): reported, never a Lean change; a large effect is a "
               "finding for RFC 0013"]
    if worst is not None:
        reasons.append(f"worst layer share of positions with step < 0.001: {worst:.3e}")
    else:
        reasons.append(f"{under} step values under 2^-10 (the histogram's whole-octave bound under 0.001); "
                       f"no exact share recorded")
    return _row("accept", reasons, worst=None if worst is None else f"{worst:.3e} of positions under 0.001")


def _decay_row(stats: Stats, m4: dict) -> dict:
    blocks = stats.layers_with("mamba.decay")
    if not blocks:
        return _row("not measured", ["no mamba.decay statistics"])
    lo = sum(stats.merged(b, "mamba.decay").hits_low for b in blocks)
    hi = sum(stats.merged(b, "mamba.decay").hits_high for b in blocks)
    return _row(m4["outcome"], [f"{lo} decays under 2^-30 (to 0), {hi} from 32 on (to 24); decided with M4"],
                worst=f"{lo} low, {hi} high")


def _g_row(stats: Stats) -> dict:
    blocks = stats.layers_with("mamba.g")
    if not blocks:
        return _row("not measured", ["no mamba.g statistics"])
    row, worst = _row("accept"), None
    for b in blocks:
        a = stats.merged(b, "mamba.g")
        finite = a.count - a.nonfinite
        share = (a.count_below(-22, positive_only=False) + a.zeros) / finite if finite else 0.0
        row["layers"][str(b)] = {"share_under_2^-22": share}
        if worst is None or share > worst[0]:
            worst = (share, b)
        if share > R.SHARE_BAR:
            row["outcome"] = "lean"
            row["reasons"].append(f"block {b}: {share:.3e} of g under 2^-22 (> 2^-12): RFC 0005")
    row["worst"] = f"{worst[0]:.3e} under 2^-22 (block {worst[1]})"
    if row["outcome"] == "accept":
        row["reasons"].append("share under 2^-22 <= 2^-12 in every layer")
    return row


def _norm_row(stats: Stats) -> dict:
    cfg = stats.meta.get("config") or {}
    eps = cfg.get("layer_norm_epsilon", cfg.get("norm_eps"))
    if eps is None:
        return _row("not measured", ["no epsilon in the run's config"])
    ok = eps >= 2.0 ** -20
    groups = cfg.get("n_groups")
    reasons = [f"epsilon {eps} = 2^{math.log2(eps):.1f} {'>=' if ok else '<'} 2^-20"]
    if groups:
        reasons.append(f"the gated norm is per group of d_inner / n_groups, n_groups = {groups}: the group of B and C")
    return _row("accept" if ok else "review", reasons, worst=f"2^{math.log2(eps):.1f}")


def _positions_row(stats: Stats) -> dict:
    a = stats.merged(-1, "text.positions")
    if a is None or a.max_val is None:
        return _row("not measured", ["no text.positions statistics"])
    n = int(a.max_val[0])
    if n <= 8192:
        return _row("accept", [f"longest text {n} positions <= 8,192"], worst=f"{n} positions ({a.max_val[1][0]})")
    return _row("review", [f"{a.hits_high} text(s) over 8,192 positions, the longest {n} ({a.max_val[1][0]})"],
                worst=f"{n} positions")


def _lengths_row(stats: Stats) -> dict:
    cfg = stats.meta.get("config") or {}
    verdict = (stats.meta.get("checks") or {}).get("A1")
    lengths = []
    if cfg:
        d_inner = cfg.get("mamba_num_heads", 0) * cfg.get("mamba_head_dim", 0)
        lengths = sorted({d_inner, cfg.get("moe_shared_expert_intermediate_size", 0), cfg.get("hidden_size", 0)}, reverse=True)
    why = f"longest reductions {', '.join(map(str, lengths))}" if lengths else "lengths unknown"
    if verdict is None:
        return _row("not measured", [f"{why}; plan/bounds.py's verdict at Ultra's sizes is not recorded (M1 planning)"])
    return _row("accept" if verdict else "lean", [f"{why}; plan/bounds.py {'passes' if verdict else 'fails'}"])


def _e2e_row(eval_: dict | None, control_eval: dict | None) -> dict:
    if not eval_ or eval_.get("median_kl") is None:
        return _row("not measured", ["no §5 sample (eval-sample.json)"])
    u = float(eval_["median_kl"])
    if not control_eval or control_eval.get("median_kl") is None:
        return _row("not measured", [f"median KL {u:.3e}, but no Super control to compare with"], worst=f"{u:.3e}")
    c = float(control_eval["median_kl"])
    if u <= c:
        return _row("accept", [f"median per-token KL {u:.3e} <= Super's {c:.3e}"], worst=f"{u:.3e}")
    if u > R.E2E_FACTOR * c:
        return _row("review", [f"median KL {u:.3e} > 2x Super's {c:.3e}: open an investigation before any Lean change"],
                    worst=f"{u:.3e}")
    return _row("review", [f"median KL {u:.3e} between Super's {c:.3e} and twice it: §6 gives no outcome"], worst=f"{u:.3e}")


def decide(stats: Stats, control: Stats | None = None, eval_: dict | None = None,
           control_eval: dict | None = None) -> dict:
    gains = decide_gains(stats)
    rows = _gain_rows(gains)
    rows["E4"] = _router_row(stats)
    rows["E6"] = dict(rows["E4"], reasons=["decided with E4 (§6 row E4/E6)"] + rows["E4"]["reasons"], layers={})
    rows["E5"] = _bonus_row(stats)
    rows["E7"] = _scale_row(stats)
    rows["M1"] = _step_row(stats)
    rows["M2"] = _least_step_row(stats)
    rows["M4"] = _per_layer_share(stats, "mamba.dropped_share", -12, R.SHARE_QUANTILE, "RFC 0005", slices_each=True)
    rows["M3"] = _decay_row(stats, rows["M4"])
    m5 = [_per_layer_share(stats, h, -12, R.SHARE_QUANTILE, "RFC 0005") for h in ("mamba.B_subunit_share", "mamba.C_subunit_share")]
    rows["M5"] = _row(_worse(m5[0]["outcome"], m5[1]["outcome"]), ["B: " + "; ".join(m5[0]["reasons"]), "C: " + "; ".join(m5[1]["reasons"])],
                      worst=None if m5[0]["worst"] is None and m5[1]["worst"] is None
                      else f"B {_fmt(m5[0]['worst'])}; C {_fmt(m5[1]['worst'])}", layers={"B": m5[0]["layers"], "C": m5[1]["layers"]})
    rows["M6"] = _g_row(stats)
    rows["M7"] = _norm_row(stats)
    rows["M8"] = _positions_row(stats)
    rows["A1"] = _lengths_row(stats)
    rows["E2E"] = _e2e_row(eval_, control_eval)
    if control is not None:
        ctl = decide(control)["rows"]
        for rid, row in rows.items():
            row["control"] = ctl.get(rid, {}).get("worst")
    order = [r.id for r in R.RANGES] + ["E2E"]
    return {"rows": {k: rows[k] for k in order}, "gains": gains,
            "requires_remeasure": any(s["outcome"] == "data" for g in gains for s in g["sides"].values())}


# ---------------------------------------------------------------------------- writers


def gain_file(result: dict, stats: Stats) -> dict:
    pairs, reasons, moe_layers, blocks, entries = [], [], [], [], []
    for g in result["gains"]:
        pair, conv, source, why = [], [], {}, []
        for side, _, letter in SIDES:
            s = g["sides"][side]
            e0, chosen = s.get("e0"), s.get("chosen", s.get("e0"))
            conv.append(e0)
            pair.append(chosen)
            source[letter] = "override" if s["outcome"] == "data" else ("converter" if chosen is not None else "unknown")
            why.append(f"{letter}: {s['outcome']}: {s['reasons'][0]}")
        pairs.append(pair)
        reasons.append("; ".join(why))
        moe_layers.append(g["flashprove_layer"])
        blocks.append(g["block"])
        entries.append({"block": g["block"], "flashprove_layer": g["flashprove_layer"], "pair": pair,
                        "converter": conv, "source": source, "reason": reasons[-1]})
    n = stats.meta.get("flashprove_layers")
    by_layer = None
    if n is not None and all(i is not None for i in moe_layers):
        by_layer = [None] * int(n)
        for i, p in zip(moe_layers, pairs):
            by_layer[i] = p
    return {
        "format": "nemoflash/gain-bits/v1", "model": stats.meta.get("model"), "hf_revision": stats.meta.get("hf_revision"),
        "requires_remeasure": result["requires_remeasure"],
        "note": ("pairs[i] = [p, q] for the i-th MoE layer in block order; the converter divides the latent and shared "
                 "gains by 2^p and 2^q (upstream:functions/hybrid/experts_frame.py:53-70,126-128). gain_bits_by_layer "
                 "is the same, indexed by FlashProve layer as the converter reads it; null where unread. A null in a "
                 "pair means no usable exponent was selected. Do not ingest a file containing an incomplete pair."),
        "pairs": pairs, "reasons": reasons, "moe_layers": moe_layers, "blocks": blocks,
        "gain_bits_by_layer": by_layer, "entries": entries,
    }


def setup_gains_file(gain: dict) -> dict | None:
    """The file that run/setup.py --gains takes, from gain_file's result; None while any exponent is unknown."""
    pairs, reasons = gain["pairs"], gain["reasons"]
    if not pairs or any(x is None or not isinstance(x, int) or isinstance(x, bool) for pair in pairs for x in pair):
        return None
    return {"gain_bits_by_layer": [list(pair) for pair in pairs], "reasons": list(reasons)}


def summary_file(result: dict, stats: Stats) -> dict:
    layers = {}
    for layer, q, s in stats.keys():
        if str(layer) in layers and q in layers[str(layer)]:
            continue
        merged = stats.merged(layer, q)
        entry = merged.summary()
        entry["by_slice"] = {}
        for sl in stats.slices():
            a = stats.merged(layer, q, [sl])
            if a is not None:
                entry["by_slice"][sl] = {"count": a.count, "hits_low": a.hits_low, "hits_high": a.hits_high,
                                         "max": a.max_val, "min": a.min_val}
        layers.setdefault(str(layer), {})[q] = entry
    mass = {}
    for k, m in sorted(stats.mass.items()):
        layer, measure, sl = k.split("|")
        mass.setdefault(layer, {}).setdefault(measure, {})[sl] = {"share": m.share, "terms": m.n}
    router = {}
    for b in sorted({int(k.split("|")[0]) for k in stats.router}):
        r = stats.merged_router(b)
        router[str(b)] = r.to_json() | {"agreement": r.agreement}
    return {"format": "nemoflash/calibration-summary/v1", "model": stats.meta.get("model"),
            "hf_revision": stats.meta.get("hf_revision"),
            "rows": {k: {"outcome": v["outcome"], "worst": v["worst"], "control": v.get("control"), "reasons": v["reasons"]}
                     for k, v in result["rows"].items()},
            "gains": result["gains"], "layers": layers, "mass": mass, "router": router}


def histograms_file(stats: Stats) -> dict:
    from .stats import HIGH, LOW, NBINS
    return {"format": "nemoflash/calibration-histograms/v1",
            "bins": {"count": NBINS, "under": f"|q| < 2^{LOW}", "over": f"|q| >= 2^{HIGH}",
                     "bin_i": f"2^(i - 1 + {LOW}) <= |q| < 2^(i + {LOW}) for 1 <= i <= {NBINS - 2}"},
            "keys": {k: {"pos": a.to_json()["pos"], "neg": a.to_json()["neg"], "zeros": a.zeros, "nonfinite": a.nonfinite}
                     for k, a in sorted(stats.acc.items())}}


def _write_npz(stats: Stats, path: Path) -> bool:
    try:
        import numpy as np  # optional
    except ImportError:
        return False
    keys = sorted(stats.acc)
    pos = np.array([stats.acc[k].pos for k in keys], dtype=np.int64).reshape(len(keys), -1)
    neg = np.array([stats.acc[k].neg for k in keys], dtype=np.int64).reshape(len(keys), -1)
    np.savez_compressed(path, keys=np.array(keys), pos=pos, neg=neg,
                        zeros=np.array([stats.acc[k].zeros for k in keys], dtype=np.int64),
                        nonfinite=np.array([stats.acc[k].nonfinite for k in keys], dtype=np.int64))
    return True


def verdict_md(result: dict, stats: Stats, control: Stats | None) -> str:
    meta = stats.meta
    lines = [
        f"# RFC 0008 verdict: {meta.get('model', 'unknown model')} at {meta.get('hf_revision', 'unknown revision')}",
        "",
        "Written by `tools/calibrate` (decide). Thresholds are RFC 0008 §6's, ours and unproved. "
        "\"not measured\" is never an accept. A data change takes effect only after a re-measure.",
        "",
        f"- Corpus: {meta.get('corpus_sha256', 'unknown')}",
        f"- Control: {'Super, ' + str(control.meta.get('hf_revision', 'unknown revision')) if control else 'none given'}",
        f"- Re-measure required: {'yes' if result['requires_remeasure'] else 'no'}",
        "",
        "| # | Range | Fixed in | Outcome | Ultra (worst) | Super (control) | Reasons |",
        "|---|---|---|---|---|---|---|",
    ]
    for rid, row in result["rows"].items():
        r = R.BY_ID.get(rid)
        name = r.quantity if r else "End-to-end (§5)"
        level = r.level if r else "-"
        outcome = row["outcome"]
        if outcome == "lean":
            outcome = "Lean: [RFC 0005](../../../rfcs/0005-mamba2-wide-heads.md)" if rid.startswith("M") else \
                "Lean: [RFC 0006](../../../rfcs/0006-latent-moe-at-ultra-widths.md)"
        reasons = "; ".join(row["reasons"][:4]) + (f"; ... ({len(row['reasons']) - 4} more)" if len(row["reasons"]) > 4 else "")
        cells = [rid, name, level, outcome, _fmt(row.get("worst")), _fmt(row.get("control")), reasons]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    over = [(g, side, s) for g in result["gains"] for side, s in g["sides"].items() if s["outcome"] != "accept"]
    if over:
        lines += ["", "## Gains not accepted at the converter's exponent", "",
                  "| Block | FlashProve layer | Gain | Converter | Ours | Outcome | Reason |", "|---|---|---|---|---|---|---|"]
        for g, side, s in over:
            lines.append(f"| {g['block']} | {_fmt(g['flashprove_layer'])} | {side} | {_fmt(s.get('e0'))} | "
                         f"{_fmt(s.get('chosen'))} | {s['outcome']}{' (partial)' if s.get('partial') else ''} | "
                         f"{s['reasons'][0].replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def manifest_file(stats: Stats, files: dict[str, str]) -> dict:
    m = stats.meta
    tools = dict(m.get("tools") or {})
    tools.setdefault("calibrate", VERSION)
    tools.setdefault("python_decide", platform.python_version())
    return {
        "format": "nemoflash/calibration-manifest/v1",
        "model": m.get("model", "unknown"),
        "corpus_sha256": m.get("corpus_sha256", "unknown"),
        "texts": [{k: t.get(k) for k in ("id", "slice", "sha256", "source", "license", "positions")} for t in m.get("texts", [])],
        "hf_revision": m.get("hf_revision", "unknown"),
        "fork_commit": m.get("fork_commit", "unknown"),
        "upstream_pin": m.get("upstream_pin", R.PIN),
        "nemoflash_commit": m.get("nemoflash_commit", "unknown"),
        "tools": tools,
        "hardware_record": m.get("hardware_record", "unknown"),
        "ranks": m.get("ranks", []),
        "decided": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
    }


def write_outputs(result: dict, stats: Stats, out_dir, control: Stats | None = None,
                  eval_: dict | None = None) -> dict[str, str]:
    """Writes §7's files into out_dir; returns {name: sha256}. manifest.json last, with the others' digests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    texts = {
        "summary.json": json.dumps(summary_file(result, stats), indent=1, sort_keys=True, allow_nan=False),
        "gain_bits_by_layer.json": json.dumps(gain := gain_file(result, stats), indent=1, allow_nan=False),
        "histograms.json": json.dumps(histograms_file(stats), sort_keys=True, allow_nan=False),
        "verdict.md": verdict_md(result, stats, control),
    }
    if (setup := setup_gains_file(gain)) is not None:
        texts["gains.json"] = json.dumps(setup, indent=1, allow_nan=False)
    elif (out / "gains.json").exists():
        raise FileExistsError(f"{out / 'gains.json'} would be stale. Use a fresh output directory.")
    if eval_ is not None:
        texts["eval-sample.json"] = json.dumps(eval_, indent=1, sort_keys=True, allow_nan=False)
    files = {}
    for name, text in texts.items():
        (out / name).write_text(text if text.endswith("\n") else text + "\n")
        files[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    if _write_npz(stats, out / "histograms.npz"):
        files["histograms.npz"] = hashlib.sha256((out / "histograms.npz").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest_file(stats, files), indent=1, sort_keys=True) + "\n")
    return files
