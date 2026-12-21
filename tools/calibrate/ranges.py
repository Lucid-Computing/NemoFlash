"""RFC 0008 §1: the fitted ranges Ultra's run passes through, as data.

Every range carries its ID, the quantity, its ends, the level a change would land at
("lean": a constant of the function, its proofs and kernels; "data": a per-model input
to the converter; "public": a public number in the spec text), the upstream wording
it rests on, and citations `upstream:path:line` at the pin
c0b901329435f3060a9b98720529ef1d5575ae69, each opened and checked when this file was
written. Where upstream's wording differs from RFC 0008 §1, upstream is followed and
`note` says how.

Ends are in the function's units. `log2` is set where upstream states a power of two.
For E1 and E2 the units are those of the function's sums, i.e. the float32 model's
sum divided by 2^e, with e the layer's gain exponent (E3): the converter stores
gain / 2^e (upstream:functions/hybrid/experts_frame.py:69) and puts (2^e)^2 into scale
or lift (:70, :127-128). So a float32 sum a reaches the clamp when a >= 2^(15 + e)
and lies under the floor when a < 2^(e - 13).

This module also holds two small pure functions that the statistics and the driver
share: the score's error band (E4) and the converter's 8-bit scale test (E7).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

PIN = "c0b901329435f3060a9b98720529ef1d5575ae69"


@dataclass(frozen=True)
class End:
    """One end of a range. `value` in the function's units; `log2` where it is a power of two."""
    value: float
    log2: float | None
    acts: str          # what happens past it: "floor", "clamp", "zero", "one", "drop", "saturate", ...
    past: str          # "below" (value < end) or "at_or_above" (value >= end)


@dataclass(frozen=True)
class Range:
    id: str
    quantity: str
    hooks: tuple[str, ...]      # the driver's quantities (stats keys) that measure it
    low: End | None
    high: End | None
    level: str                  # "lean" | "data" | "public" | "public/lean"
    wording: str                # upstream's words
    citations: tuple[str, ...]
    note: str = ""              # where upstream and RFC 0008 §1 differ, or what the tool adds
    extra: dict = field(default_factory=dict)


def _p2(k: float, acts: str, past: str) -> End:
    return End(2.0 ** k, k, acts, past)


RANGES: tuple[Range, ...] = (
    Range(
        "E1", "Squared sum h = max(a, 0)^2: the floor on a", ("moe.routed_a", "moe.shared_a"),
        _p2(-13, "floor", "below"), None, "lean",
        "Sums under 2^-13 round toward 0, in steps of 2^-20",
        ("upstream:functions/hybrid/FUNCTION.md:12", "upstream:spec/MIXED.md:52",
         "upstream:reference/bf16_mixed.py:22-25"),
        note=("The floor acts on the sum a, before squaring (FUNCTION.md:12; relu2 in "
              "reference/bf16_mixed.py:22-25 floors x < 2^-13 to cells of 2^-20). The converter's own "
              "weight-side test calls a line faint under 2^-11 of the power, not 2^-13 "
              "(FUNCTION.md:16; experts_frame.py:62); the tool reports the activation-side share "
              "at both."),
        extra={"step_log2": -20, "converter_faint_log2": -11, "converter_margin_log2": -12},
    ),
    Range(
        "E2", "Squared sum h: the clamp on a", ("moe.routed_a", "moe.shared_a"),
        None, _p2(15, "clamp", "at_or_above"), "lean",
        "from 2^15 on h stays just under 2^30",
        ("upstream:functions/hybrid/FUNCTION.md:12", "upstream:spec/MIXED.md:52",
         "upstream:reference/bf16_mixed.py:23"),
        note="reference/bf16_mixed.py:23 clips a to 2^15 - 8 before squaring.",
    ),
    Range(
        "E3", "Latent gain power p, shared gain power q", ("moe.routed_a", "moe.shared_a"),
        _p2(-24, "least exponent", "below"), _p2(24, "largest exponent", "at_or_above"), "data",
        "The converter divides the two gains by powers of two, and puts their squares into scale "
        "and lift; powers from 2^-24 to 2^24; e = min(max(frexp(sizes.max())[1], -24), 24) unless given",
        ("upstream:functions/hybrid/experts_frame.py:53-70", "upstream:functions/hybrid/experts_frame.py:126-128",
         "upstream:functions/hybrid/FUNCTION.md:16", "upstream:functions/hybrid/FUNCTION.md:24"),
        note=("The list is indexed by FlashProve layer: the converter reads "
              "c['gain_bits_by_layer'][int(name[5:])] (experts_frame.py:126) with name = f'layer{i}' "
              "(functions/hybrid/frame.py:104-105). A larger exponent moves a away from the clamp and "
              "toward the floor (experts_frame.py:69 stores gain / power)."),
    ),
    Range(
        "E4", "Router score s(router sum)", ("moe.router_logit", "moe.router_margin"),
        End(-88.0, None, "zero", "below"), End(18.0, None, "one", "at_or_above"), "lean",
        "s never falls, is 0 under -88 and 1 from 18 on, and errs from the sigmoid by 2^-12.4 of its "
        "size from -4.8 on, 2^-10.4 from -8, 2^-8.4 from -10, 2^-6.4 from -16, 2^-4.4 from -60, "
        "and else 2^-2.3",
        ("upstream:functions/hybrid/FUNCTION.md:8", "upstream:functions/hybrid/FUNCTION.md:16",
         "upstream:reference/bf16_mixed.py:131-138"),
        note=("FUNCTION.md:16 adds that s keeps within what a rounded input may move a score, plus 2^-13 "
              "of it; the tool's band is the table's band plus 2^-13 relative."),
    ),
    Range(
        "E5", "Bonus (e_score_correction_bias)", (),
        _p2(-133, "bits dropped", "below"), None, "lean",
        "no bits of a bonus under 2^-133",
        ("upstream:functions/hybrid/FUNCTION.md:24",),
        note=("A weight check, not an activation measure: the driver counts each MoE layer's float32 bonus values "
              "with a bit under 2^-133 (ranges.bits_under). RFC 0008 §6 has no rule for E5; the tool accepts "
              "when there are none."),
    ),
    Range(
        "E6", "Share factor", ("moe.router_logit",),
        _p2(-66, "added to the total", "below"), None, "lean",
        "The factor is 1 / (the picks' scores + 2^-66), rounded down to 19 bits or more",
        ("upstream:functions/hybrid/FUNCTION.md:10", "upstream:functions/hybrid/experts_format.py:198"),
        note=("experts_format.py:198 is `SHARE_GRID, LEAST = -24, -66`. Decided with E4 (§6 row E4/E6)."),
        extra={"share_grid_log2": -24, "factor_bits": 19},
    ),
    Range(
        "E7", "Scale of the routed sum (routed_scaling_factor)", (),
        None, None, "lean",
        "a scale of 8 bits",
        ("upstream:functions/hybrid/FUNCTION.md:24", "upstream:functions/hybrid/experts_frame.py:99",
         "upstream:functions/exact/frame.py:35-41"),
        note=("The converter asserts `not pieces(scale, 2)[1]` (experts_frame.py:99): the float32 scale "
              "must equal its top bf16 piece, i.e. have at most 8 significant bits. 5.0 = 1.25 x 2^2 "
              "has 3. (RFC 0008 §1 writes '1.01 x 2^2.32', which is not a bf16 decomposition.) "
              "RFC 0008 §6 has no rule for E7; the tool accepts when the scale is one bf16 piece."),
    ),
    Range(
        "M1", "Step softplus(W n + bias)", ("mamba.step",),
        _p2(-40, "clamp", "below"), _p2(14.5, "clamp", "at_or_above"), "lean",
        "The step is held between 2^-40 and 2^14.5; the step's two clamps aren't reported",
        ("upstream:functions/hybrid/FUNCTION.md:33", "upstream:functions/hybrid/FUNCTION.md:52",
         "upstream:spec/semantics/bf16_mixed.md:48", "upstream:functions/hybrid/scan_format.py:15"),
        note=("RFC 0008 §1 lists `LEAST = -40` (scan.cuh:10) under M4. In scan_format.py:15 LEAST is where "
              "'pieces of t begin', and reference/bf16_mixed.py:52 clips t under -40: it is M1's floor, "
              "not a key window. The tool files it under M1."),
    ),
    Range(
        "M2", "Nemotron's least step 0.001", ("mamba.step",),
        End(0.001, None, "not kept", "below"), None, "public",
        "Nemotron's least step (0.001) isn't kept; the source must declare time_step_min = 0.001",
        ("upstream:functions/hybrid/FUNCTION.md:52", "upstream:statement/source.py:38"),
        note="A documented departure: reported, never a Lean change (§6).",
    ),
    Range(
        "M3", "Decay, in octaves", ("mamba.decay",),
        _p2(-30, "zero", "below"), End(32.0, 5, "saturate at 24", "at_or_above"), "lean",
        "decay: 2^(l + rate) octaves, 0 under 2^-30 and 24 from 32 on",
        ("upstream:functions/hybrid/FUNCTION.md:34", "upstream:functions/hybrid/scan_format.py:17",
         "upstream:reference/bf16_mixed.py:56-58"),
        note=("scan_format.py:17 is `FAINT, FULL = -30, 5  # the octaves of a decay`. Decided with M4 "
              "(§6 row M3/M4)."),
    ),
    Range(
        "M4", "Key window, the 8-octave bucket", ("mamba.dropped_share",),
        None, _p2(-12, "share bar (ours)", "at_or_above"), "lean",
        "The window is 2^(-8 b), with b the jumps since the key, and 0 from b = 3; a key is dropped "
        "16 to 24 octaves of decay back, however large it is",
        ("upstream:functions/hybrid/FUNCTION.md:35", "upstream:functions/hybrid/FUNCTION.md:38",
         "upstream:functions/hybrid/FUNCTION.md:52", "upstream:functions/hybrid/scan.cuh:10",
         "upstream:functions/hybrid/scan_format.py:11", "upstream:reference/bf16_mixed.py:61-67"),
        note=("BUCKET = 8, WINDOWS = 3 (scan.cuh:10; scan_format.py:11). The measured quantity is the "
              "share of a position's scan output carried by dropped keys; its bar 2^-12 is ours (§6)."),
        extra={"bucket_octaves": 8, "windows": 3},
    ),
    Range(
        "M5", "B, C to a row unit", ("mamba.B_subunit_share", "mamba.C_subunit_share"),
        None, _p2(-12, "share bar (ours)", "at_or_above"), "lean",
        "s(a), to the nearest multiple of the row's unit: the least power of two from 2^-133 on that "
        "leaves 128 entries under 2^14 units; an entry of B or C is off by up to 2^-14 of its row's largest",
        ("upstream:functions/hybrid/FUNCTION.md:32", "upstream:functions/hybrid/FUNCTION.md:52",
         "upstream:reference/bf16_mixed.py:70-74"),
        note="The share is that of a row's L2 norm in entries under 2^-14 of the row's largest (ours).",
        extra={"relative_log2": -14, "least_unit_log2": -133, "whole_bits": 14},
    ),
    Range(
        "M6", "Gate output g", ("mamba.g",),
        _p2(-22, "fewer than 8 bits", "below"), None, "lean",
        "g: RN(s(W n) y), but to a multiple of 2^-29; g has 8 bits only from 2^-22 on",
        ("upstream:functions/hybrid/FUNCTION.md:39", "upstream:functions/hybrid/FUNCTION.md:52",
         "upstream:reference/bf16_mixed.py:77-79"),
        extra={"grid_log2": -29},
    ),
    Range(
        "M7", "Group norm epsilon and groups", (),
        _p2(-20, "least epsilon", "below"), None, "public/lean",
        "its norm's epsilon is at least 2^-20; a norm's group is that of B and C",
        ("upstream:functions/hybrid/FUNCTION.md:52",),
    ),
    Range(
        "M8", "Positions a slot", ("text.positions",),
        None, End(8192.0, 13, "refused", "above"), "lean",
        "at most 8,192 positions a slot",
        ("upstream:functions/hybrid/FUNCTION.md:52",),
        note="RFC 0008 §6 has no rule for M8; the tool accepts when no corpus text exceeds 8,192 positions.",
    ),
    Range(
        "A1", "Accumulation lengths", (),
        None, None, "lean",
        "Proves that no rule can wrap: one that holds in the field holds in the integers",
        ("upstream:plan/bounds.py:3",),
        note="Not measured by activations: §6 takes plan/bounds.py's verdict at Ultra's sizes (M1 planning).",
    ),
)

BY_ID = {r.id: r for r in RANGES}

# Thresholds of RFC 0008 §6. Ours, not upstream's; 2^-12 copies the converter's own margin
# (upstream:functions/hybrid/experts_frame.py:66).
HEADROOM_OCTAVES = 2
FAINT_ACCEPT = 2.0 ** -12
FAINT_LEAN = 2.0 ** -10
ROUTER_ACCEPT = 0.999
ROUTER_LEAN = 0.99
SHARE_BAR = 2.0 ** -12
SHARE_QUANTILE = 0.9999      # M4 (positions), M5 (rows)
M1_EFFECT_BAR = 2.0 ** -12
E2E_FACTOR = 2.0             # end-to-end: over 2x Super's median KL opens an investigation
SHIFTS = (1, 2)              # "one or two powers"
EXPONENT_LIMIT = 24          # powers from 2^-24 to 2^24 (FUNCTION.md:24; experts_frame.py:57)
CLAMP_LOG2 = 15              # E2
FLOOR_LOG2 = -13             # E1
FAINT_LOG2 = -11             # the converter's faint line (experts_frame.py:62)
CENTRE_OCTAVES = 4           # RFC 0008 §4.7: centre the observed peak 4 octaves under the clamp


# E4's band, FUNCTION.md:8, as (from x on, log2 of the relative error), checked top down.
SCORE_BAND = ((-4.8, -12.4), (-8.0, -10.4), (-10.0, -8.4), (-16.0, -6.4), (-60.0, -4.4))
SCORE_BAND_ELSE = -2.3
INPUT_ROUNDING = 2.0 ** -13  # FUNCTION.md:16: "plus 2^-13 of it"


def score_band(x: float) -> float:
    """The relative error FUNCTION.md:8 allows s at router sum x, plus FUNCTION.md:16's 2^-13."""
    for start, log2 in SCORE_BAND:
        if x >= start:
            return 2.0 ** log2 + INPUT_ROUNDING
    return 2.0 ** SCORE_BAND_ELSE + INPUT_ROUNDING


def fits_one_bf16(x: float) -> bool:
    """Port of the converter's `not pieces(scale, 2)[1]` (upstream:functions/hybrid/experts_frame.py:99,
    pieces at upstream:functions/exact/frame.py:35-41): the float32 number equals its top 16 bits."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    top = struct.unpack("<f", struct.pack("<I", bits & 0xFFFF0000))[0]
    rest = struct.unpack("<f", struct.pack("<f", x - top))[0] if math.isfinite(x) else 0.0
    return rest == 0.0


def bits_under(x: float, log2: int) -> bool:
    """Whether the float32 number x has a set bit worth less than 2^log2 (E5: log2 = -133)."""
    x = struct.unpack("<f", struct.pack("<f", x))[0]
    if x == 0.0 or not math.isfinite(x):
        return False
    scaled = math.ldexp(abs(x), -log2)  # exact: a power-of-two scaling of a float32 value in a double
    return scaled != math.floor(scaled)


def table() -> list[dict]:
    """The inventory as rows, for verdict.md and --json."""
    out = []
    for r in RANGES:
        out.append({
            "id": r.id, "quantity": r.quantity, "level": r.level, "hooks": list(r.hooks),
            "low": None if r.low is None else {"value": r.low.value, "log2": r.low.log2, "acts": r.low.acts},
            "high": None if r.high is None else {"value": r.high.value, "log2": r.high.log2, "acts": r.high.acts},
            "wording": r.wording, "citations": list(r.citations), "note": r.note,
        })
    return out
