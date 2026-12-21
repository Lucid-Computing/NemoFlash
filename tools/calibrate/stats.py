"""RFC 0008 §4: streaming, mergeable statistics. Pure standard library.

Keys are (layer, quantity, slice):
  layer    - the block index in the checkpoint (0..107 for Ultra), or -1 for text-level quantities
  quantity - a hook name of ranges.RANGES (e.g. "moe.routed_a", "mamba.step")
  slice    - the corpus slice of the text ("chat", "code", "math", "long", "stress", ...)

Each key holds an Accumulator:
  * a one-octave log2 histogram of |q| from 2^-180 to 2^40, split by sign: bin k counts
    2^k <= |q| < 2^(k+1) for k in [-180, 39], with one bin under and one at or over the ends;
  * exact zeros and non-finite values;
  * optionally, a mass per bin: the sum of a weight the driver supplies (for E1, a^2 times
    the neuron's down-column norm, the activation-side twin of the converter's
    `terms = sizes**2 * downs`, upstream:functions/hybrid/experts_frame.py:61);
  * signed and absolute extremes, each with the (text id, position) that reached it;
  * hit counts past configured ends (value < low; value >= high).

Mass measures (E1's faint share at a fixed line, M2, M4, M5, M6) are Mass ratios fed sums,
and router agreement (E4/E6) is a Router accumulator.

Everything merges exactly: counts add, extremes break ties on the location, and float
sums are kept as exact partial sums (Shewchuk's algorithm, as math.fsum), so merging
eight ranks gives bit-for-bit what one pass would. Files are JSON; histograms.npz is
written beside them by decide.py only if numpy is importable.

Gain exponents (§4.7): `converter_exponent` ports upstream:functions/hybrid/experts_frame.py:57,
`converter_power_exponent` ports :58-60, `converter_check` ports :61-67, and `centred_exponent`
is ours.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable

FORMAT = "nemoflash/calibration-stats/v1"
LOW, HIGH = -180, 40                 # bins k in [LOW, HIGH): 2^k <= |q| < 2^(k+1)
NBINS = HIGH - LOW + 2               # + one under 2^LOW, + one at or over 2^HIGH
UNDER, OVER = 0, NBINS - 1


def bin_of(x: float) -> int:
    """The histogram index of a finite nonzero x: 0 under 2^-180, 1 + k - LOW for 2^k <= |x| < 2^(k+1)."""
    k = math.frexp(abs(x))[1] - 1
    if k < LOW:
        return UNDER
    if k >= HIGH:
        return OVER
    return 1 + k - LOW


def bin_low_log2(i: int) -> int | None:
    """log2 of the lower edge of bin i (None for the under bin)."""
    return None if i == UNDER else LOW + i - 1


# ---------------------------------------------------------------------------- exact float sums


class ExactSum:
    """An exactly rounded running sum (Shewchuk's partials, as in math.fsum); mergeable."""
    __slots__ = ("partials",)

    def __init__(self, partials: Iterable[float] = ()):
        self.partials: list[float] = []
        for x in partials:
            self.add(x)

    def add(self, x: float) -> None:
        if not math.isfinite(x):
            raise ValueError(f"non-finite term {x!r}: count it, don't sum it")
        i = 0
        for y in self.partials:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo:
                self.partials[i] = lo
                i += 1
            x = hi
        self.partials[i:] = [x]

    def merge(self, other: "ExactSum") -> None:
        for x in other.partials:
            self.add(x)

    @property
    def value(self) -> float:
        return math.fsum(self.partials)

    def to_json(self):
        return self.partials

    @classmethod
    def from_json(cls, x) -> "ExactSum":
        s = cls()
        s.partials = [float(v) for v in x]
        return s


# ---------------------------------------------------------------------------- extremes


def _better(new, old, larger: bool) -> bool:
    """Is (value, where) new better than old? Ties go to the smaller location, so merges commute."""
    if old is None:
        return True
    if new[0] != old[0]:
        return new[0] > old[0] if larger else new[0] < old[0]
    return tuple(new[1]) < tuple(old[1])


class Accumulator:
    """One (layer, quantity, slice): histogram, extremes, hits, optional mass per bin."""

    def __init__(self, low: float | None = None, high: float | None = None, mass: bool = False):
        self.low, self.high = low, high
        self.pos = [0] * NBINS
        self.neg = [0] * NBINS
        self.zeros = 0
        self.nonfinite = 0
        self.count = 0
        self.mass_pos: list[ExactSum] | None = [ExactSum() for _ in range(NBINS)] if mass else None
        self.mass_neg: list[ExactSum] | None = [ExactSum() for _ in range(NBINS)] if mass else None
        # (value, [text, position]) or None
        self.max_val = self.min_val = self.max_abs = self.min_abs = None
        self.hits_low = 0
        self.hits_high = 0

    # -- feeding, value by value (tests, small quantities)
    def add(self, x: float, where=("", 0), weight: float | None = None) -> None:
        self.count += 1
        where = [str(where[0]), int(where[1])]
        if not math.isfinite(x):
            self.nonfinite += 1
            return
        if self.low is not None and x < self.low:
            self.hits_low += 1
        if self.high is not None and x >= self.high:
            self.hits_high += 1
        self._extremes(x, where, x, where)
        if x == 0.0:
            self.zeros += 1
            return
        i = bin_of(x)
        (self.pos if x > 0 else self.neg)[i] += 1
        self._extreme_abs(abs(x), where, abs(x), where)
        if self.mass_pos is not None:
            if weight is None:
                raise ValueError("this accumulator keeps mass: give a weight")
            (self.mass_pos if x > 0 else self.mass_neg)[i].add(weight)

    def add_many(self, values: Iterable[float], text="", start=0, weights: Iterable[float] | None = None) -> None:
        """Values at consecutive positions start, start+1, ... of one text."""
        ws = iter(weights) if weights is not None else None
        for p, x in enumerate(values, start):
            self.add(x, (text, p), next(ws) if ws is not None else None)

    # -- feeding, pre-binned (the driver bins on the GPU and hands over counts)
    def add_binned(self, *, pos: list[int], neg: list[int], zeros: int, nonfinite: int,
                   max_val=None, min_val=None, max_abs=None, min_abs=None,
                   hits_low: int = 0, hits_high: int = 0,
                   mass_pos: list[float] | None = None, mass_neg: list[float] | None = None) -> None:
        """Extremes are (value, (text, position)) or None. Counts must be exact."""
        if len(pos) != NBINS or len(neg) != NBINS:
            raise ValueError(f"expected {NBINS} bins")
        for i in range(NBINS):
            self.pos[i] += int(pos[i])
            self.neg[i] += int(neg[i])
        self.zeros += int(zeros)
        self.nonfinite += int(nonfinite)
        self.count += int(sum(pos) + sum(neg) + zeros + nonfinite)
        self.hits_low += int(hits_low)
        self.hits_high += int(hits_high)
        given = {"max_val": max_val, "min_val": min_val, "max_abs": max_abs, "min_abs": min_abs}
        for name, larger in (("max_val", True), ("min_val", False), ("max_abs", True), ("min_abs", False)):
            got = given[name]
            if got is not None:
                got = (float(got[0]), [str(got[1][0]), int(got[1][1])])
                if _better(got, getattr(self, name), larger):
                    setattr(self, name, got)
        if mass_pos is not None or mass_neg is not None:
            if self.mass_pos is None:
                raise ValueError("this accumulator keeps no mass")
            for mine, theirs in ((self.mass_pos, mass_pos), (self.mass_neg, mass_neg)):
                for i, w in enumerate(theirs or ()):
                    if w:
                        mine[i].add(float(w))

    def _extremes(self, x, wx, y, wy):
        if _better((x, wx), self.max_val, True):
            self.max_val = (x, wx)
        if _better((y, wy), self.min_val, False):
            self.min_val = (y, wy)

    def _extreme_abs(self, x, wx, y, wy):
        if _better((x, wx), self.max_abs, True):
            self.max_abs = (x, wx)
        if _better((y, wy), self.min_abs, False):
            self.min_abs = (y, wy)

    # -- merging
    def merge(self, o: "Accumulator") -> None:
        if (self.low, self.high) != (o.low, o.high):
            raise ValueError("ends differ")
        if (self.mass_pos is None) != (o.mass_pos is None):
            raise ValueError("one keeps mass and the other doesn't")
        for i in range(NBINS):
            self.pos[i] += o.pos[i]
            self.neg[i] += o.neg[i]
        self.zeros += o.zeros
        self.nonfinite += o.nonfinite
        self.count += o.count
        self.hits_low += o.hits_low
        self.hits_high += o.hits_high
        for name, larger in (("max_val", True), ("min_val", False), ("max_abs", True), ("min_abs", False)):
            theirs = getattr(o, name)
            if theirs is not None and _better(theirs, getattr(self, name), larger):
                setattr(self, name, theirs)
        if self.mass_pos is not None:
            for mine, theirs in ((self.mass_pos, o.mass_pos), (self.mass_neg, o.mass_neg)):
                for a, b in zip(mine, theirs):
                    a.merge(b)

    # -- reading
    @property
    def histogram_total(self) -> int:
        return sum(self.pos) + sum(self.neg) + self.zeros + self.nonfinite

    @property
    def negatives(self) -> int:
        return sum(self.neg)

    def count_at_or_above(self, log2: int, positive_only: bool = True) -> int:
        """Values with q >= 2^log2 (or |q| >= 2^log2), exact at a whole log2 inside [LOW, HIGH];
        past HIGH the over bin is counted (an upper bound)."""
        sides = [self.pos] if positive_only else [self.pos, self.neg]
        first = OVER if log2 >= HIGH else (1 if log2 <= LOW else 1 + log2 - LOW)
        return sum(sum(side[first:]) for side in sides)

    def count_below(self, log2: int, positive_only: bool = True) -> int:
        """Nonzero values with 0 < q < 2^log2 (or 0 < |q| < 2^log2); exact at a whole log2."""
        sides = [self.pos] if positive_only else [self.pos, self.neg]
        stop = 1 if log2 <= LOW else (OVER if log2 >= HIGH else 1 + log2 - LOW)
        return sum(sum(side[:stop]) for side in sides)

    def mass_share_below(self, log2: int) -> float | None:
        """Positive-side mass with 0 < q < 2^log2 over all positive-side mass: E1's faint share
        at a floor of 2^log2 in the float32 model's units. Exact at a whole log2."""
        if self.mass_pos is None:
            return None
        stop = 1 if log2 <= LOW else (OVER if log2 >= HIGH else 1 + log2 - LOW)
        num, den = ExactSum(), ExactSum()
        for i, s in enumerate(self.mass_pos):
            den.merge(s)
            if i < stop:
                num.merge(s)
        return num.value / den.value if den.value else 0.0

    def headroom_high(self, end: float) -> float | None:
        """Octaves from the largest value up to the end (None: nothing positive was seen)."""
        if self.max_val is None or self.max_val[0] <= 0 or end <= 0:
            return None
        return math.log2(end) - math.log2(self.max_val[0])

    def headroom_low(self, end: float) -> float | None:
        """Octaves from a positive end up to the least positive value, or from a negative end
        to the most negative (None: no value lies on that side)."""
        if end > 0:  # a magnitude-like quantity: its least nonzero |q| (zeros count as hits)
            if self.min_abs is None:
                return None
            return math.log2(self.min_abs[0]) - math.log2(end)
        if end < 0 and self.min_val is not None and self.min_val[0] < 0:
            return math.log2(-end) - math.log2(-self.min_val[0])
        return None

    def share_at_or_above(self, log2: int) -> float:
        """Fraction of finite values (zeros included) with q >= 2^log2."""
        n = self.count - self.nonfinite
        return self.count_at_or_above(log2) / n if n else 0.0

    # -- files
    def to_json(self) -> dict:
        def sparse(xs):
            return {str(i): v for i, v in enumerate(xs) if v}
        d = {
            "low": self.low, "high": self.high, "count": self.count, "zeros": self.zeros,
            "nonfinite": self.nonfinite, "pos": sparse(self.pos), "neg": sparse(self.neg),
            "hits_low": self.hits_low, "hits_high": self.hits_high,
            "max_val": self.max_val, "min_val": self.min_val, "max_abs": self.max_abs, "min_abs": self.min_abs,
        }
        if self.mass_pos is not None:
            d["mass_pos"] = {str(i): s.to_json() for i, s in enumerate(self.mass_pos) if s.partials}
            d["mass_neg"] = {str(i): s.to_json() for i, s in enumerate(self.mass_neg) if s.partials}
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Accumulator":
        a = cls(d["low"], d["high"], mass="mass_pos" in d)
        for name in ("pos", "neg"):
            arr = getattr(a, name)
            for i, v in d[name].items():
                arr[int(i)] = int(v)
        for name in ("count", "zeros", "nonfinite", "hits_low", "hits_high"):
            setattr(a, name, int(d[name]))
        for name in ("max_val", "min_val", "max_abs", "min_abs"):
            v = d[name]
            setattr(a, name, None if v is None else (float(v[0]), [str(v[1][0]), int(v[1][1])]))
        if "mass_pos" in d:
            for name in ("mass_pos", "mass_neg"):
                arr = getattr(a, name)
                for i, v in d[name].items():
                    arr[int(i)] = ExactSum.from_json(v)
        return a

    def summary(self) -> dict:
        out = {
            "count": self.count, "zeros": self.zeros, "negatives": self.negatives, "nonfinite": self.nonfinite,
            "max": self.max_val, "min": self.min_val, "max_abs": self.max_abs, "min_abs_nonzero": self.min_abs,
        }
        if self.low is not None:
            out["low_end"], out["hits_low"] = self.low, self.hits_low
            out["headroom_low_octaves"] = self.headroom_low(self.low)
        if self.high is not None:
            out["high_end"], out["hits_high"] = self.high, self.hits_high
            out["headroom_high_octaves"] = self.headroom_high(self.high)
        return out


class Mass:
    """A ratio of exact sums: num / den, with a count of the terms fed."""

    def __init__(self):
        self.num, self.den, self.n = ExactSum(), ExactSum(), 0

    def add(self, num: float, den: float, n: int = 1) -> None:
        self.num.add(float(num))
        self.den.add(float(den))
        self.n += int(n)

    def merge(self, o: "Mass") -> None:
        self.num.merge(o.num)
        self.den.merge(o.den)
        self.n += o.n

    @property
    def share(self) -> float | None:
        d = self.den.value
        return self.num.value / d if d else None

    def to_json(self):
        return {"num": self.num.to_json(), "den": self.den.to_json(), "n": self.n}

    @classmethod
    def from_json(cls, d) -> "Mass":
        m = cls()
        m.num, m.den, m.n = ExactSum.from_json(d["num"]), ExactSum.from_json(d["den"]), int(d["n"])
        return m


class Router:
    """E4/E6: does the top-k under the function's table equal float32's top-k, per token?"""

    def __init__(self):
        self.tokens = 0
        self.agree = 0
        self.disagree_in_band = 0
        self.disagree_out_of_band = 0
        self.worst = None  # (excess over band, [text, position]) of the worst out-of-band token

    def add(self, agree: bool, in_band: bool = True, excess: float = 0.0, where=("", 0)) -> None:
        self.tokens += 1
        if agree:
            self.agree += 1
        elif in_band:
            self.disagree_in_band += 1
        else:
            self.disagree_out_of_band += 1
            cand = (float(excess), [str(where[0]), int(where[1])])
            if _better(cand, self.worst, True):
                self.worst = cand

    def add_counts(self, tokens: int, agree: int, in_band: int, out_of_band: int, worst=None) -> None:
        if agree + in_band + out_of_band != tokens:
            raise ValueError("router counts don't add up")
        self.tokens += tokens
        self.agree += agree
        self.disagree_in_band += in_band
        self.disagree_out_of_band += out_of_band
        if worst is not None:
            cand = (float(worst[0]), [str(worst[1][0]), int(worst[1][1])])
            if _better(cand, self.worst, True):
                self.worst = cand

    def merge(self, o: "Router") -> None:
        self.add_counts(o.tokens, o.agree, o.disagree_in_band, o.disagree_out_of_band, o.worst)

    @property
    def agreement(self) -> float | None:
        return self.agree / self.tokens if self.tokens else None

    def to_json(self):
        return {"tokens": self.tokens, "agree": self.agree, "disagree_in_band": self.disagree_in_band,
                "disagree_out_of_band": self.disagree_out_of_band, "worst": self.worst}

    @classmethod
    def from_json(cls, d) -> "Router":
        r = cls()
        r.tokens, r.agree = int(d["tokens"]), int(d["agree"])
        r.disagree_in_band, r.disagree_out_of_band = int(d["disagree_in_band"]), int(d["disagree_out_of_band"])
        w = d.get("worst")
        r.worst = None if w is None else (float(w[0]), [str(w[1][0]), int(w[1][1])])
        return r


def topk_disagreement_in_band(choice: list[float], logits: list[float], scores: list[float],
                              k: int, picked_ref: set[int], picked_fn: set[int]) -> tuple[bool, float]:
    """Is a disagreement between float32's picks and the function's explained by E4's band?

    choice = float32 score + bonus, scores = float32 sigmoid, logits = router sums, per expert.
    For each expert the function picked that float32 did not (and vice versa), the choice gap to
    the other set's boundary must be within the band the table may move the two scores:
    band(x_a) s_a + band(x_b) s_b (ranges.score_band). Returns (in band, worst excess)."""
    from .ranges import score_band
    worst = 0.0
    only_fn, only_ref = picked_fn - picked_ref, picked_ref - picked_fn
    for a in only_fn:
        for b in only_ref:
            gap = choice[b] - choice[a]        # float32 put b above a
            allowed = score_band(logits[a]) * scores[a] + score_band(logits[b]) * scores[b]
            worst = max(worst, gap - allowed)
    return worst <= 0.0, worst


def router_margin(choice: list[float], k: int) -> float:
    """§4.6: the gap between the k-th and (k+1)-th largest score + bonus."""
    s = sorted(choice, reverse=True)
    return s[k - 1] - s[k]


# ---------------------------------------------------------------------------- M4: dropped keys


def jumps_from_decays(decays: list[float], clamp: bool = False) -> list[int]:
    """The jumps so far at each position: floor of the decays summed from position 1, over 8 octaves
    (upstream:reference/bf16_mixed.py:61-67, walk; the first position's decay is not used).
    With clamp, M3's ends first: 0 under 2^-30, 24 from 32 on (FUNCTION.md:34)."""
    total, out = 0.0, [0]
    for d in decays[1:]:
        if clamp:
            d = 0.0 if d < 2.0 ** -30 else (24.0 if d >= 32.0 else d)
        total += d
        out.append(int(total // 8))
    return out


def dropped(jumps: list[int], i: int, j: int, windows: int = 3) -> bool:
    """A key j <= i is dropped from position i's sum when b = jumps_i - jumps_j >= WINDOWS
    (FUNCTION.md:38, 'window ... 0 from b = 3'; scan.cuh:10 WINDOWS = 3)."""
    return jumps[i] - jumps[j] >= windows


def dropped_shares(decays: list[float], weights: list[list[float]], clamp: bool = False) -> list[float]:
    """Per position i: sum of weights[i][j] over dropped keys j <= i, over the sum over all j <= i.
    weights[i][j] is |C_i . B_j| times the decayed step times |x_j| (the driver's terms)."""
    jumps = jumps_from_decays(decays, clamp)
    out = []
    for i, row in enumerate(weights):
        den = math.fsum(row[: i + 1])
        num = math.fsum(w for j, w in enumerate(row[: i + 1]) if dropped(jumps, i, j))
        out.append(num / den if den else 0.0)
    return out


def subunit_share(row: list[float], relative_log2: int = -14) -> float:
    """M5: the share of a row's L2 norm in entries under 2^relative_log2 of its largest |entry|."""
    big = max((abs(v) for v in row), default=0.0)
    if big == 0.0:
        return 0.0
    line = big * 2.0 ** relative_log2
    small = math.fsum(v * v for v in row if abs(v) < line)
    return math.sqrt(small / math.fsum(v * v for v in row))


# ---------------------------------------------------------------------------- gain exponents (E3)


def converter_exponent(sizes_max: float) -> int:
    """Port of upstream:functions/hybrid/experts_frame.py:57:
        e = min(max(math.frexp(sizes.max())[1], -24), 24)"""
    return min(max(math.frexp(sizes_max)[1], -24), 24)


def bf16_exact(v: float) -> bool:
    """Is v a bf16 number (8 significant bits, exponent of float32, subnormals to 2^-133)?"""
    if v == 0.0:
        return True
    if not math.isfinite(v) or abs(v) >= 2.0 ** 128:
        return False
    m, e = math.frexp(abs(v))            # |v| = m 2^e, m in [0.5, 1)
    unit = 2.0 ** max(e - 8, -133)       # normal: 8 bits; subnormal: 2^-133
    return abs(v) / unit == math.floor(abs(v) / unit)


def lossless(gains: Iterable[float], k: float) -> bool:
    """torch.equal(gain / 2^k * 2^k, gain) for bf16 gains, emulated: gain / 2^k is a bf16 number."""
    x = 2.0 ** k
    return all(bf16_exact(g / x) for g in gains)


def converter_power_exponent(e: int, is_lossless: Callable[[float], bool] | None = None) -> int:
    """Port of upstream:functions/hybrid/experts_frame.py:58-60: the power is 2^e, or the nearest
    toward 1 that loses no bit:
        power = next(x for k in range(abs(e), -1, -1)
                     if torch.equal(gain / (x := 2.0 ** math.copysign(k, e)) * x, gain))
    is_lossless(k) answers for the signed exponent k; None means every power is lossless."""
    for k in range(abs(e), -1, -1):
        signed = math.copysign(k, e)
        if is_lossless is None or is_lossless(signed):
            return int(signed)
    raise AssertionError("unreachable: 2^0 loses no bit")


def _quantile(xs: list[float], q: float) -> float:
    """torch.quantile's default (linear) interpolation."""
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def converter_check(sizes: list[list[float]], downs: list[list[float]], reach: float, power: float) -> dict:
    """Port of upstream:functions/hybrid/experts_frame.py:61-67 on lists (expert x neuron):
        terms = sizes**2 * downs
        faint = (terms * (sizes < power / 2**11)).sum(1).max()
        usual = terms.sort().values[:, : terms.shape[1] * 15 // 16].sum(1).quantile(0.25)
        assert sizes.max() * reach < power * 2**15 and faint <= usual / 2**12  (unless unlike/drawn)
    Sums here are exactly rounded (fsum); torch sums in double, so a value on the edge may differ."""
    terms = [[s * s * d for s, d in zip(srow, drow)] for srow, drow in zip(sizes, downs)]
    faint = max(math.fsum(t for t, s in zip(trow, srow) if s < power / 2**11) for trow, srow in zip(terms, sizes))
    width = len(terms[0])
    usual = _quantile([math.fsum(sorted(trow)[: width * 15 // 16]) for trow in terms], 0.25)
    smax = max(max(r) for r in sizes)
    clamp_ok = smax * reach < power * 2**15
    faint_ok = faint <= usual / 2**12
    return {"sizes_max": smax, "reach": reach, "power": power, "faint": faint, "usual": usual,
            "clamp_ok": clamp_ok, "faint_ok": faint_ok, "ok": clamp_ok and faint_ok}


def centred_exponent(peak: float, clamp_log2: int = 15, octaves_under: int = 4) -> int:
    """§4.7, ours: the exponent e that puts the observed peak |a| in [2^10, 2^11) of the function's
    units, i.e. 4 to 5 octaves under the clamp 2^15, clamped to the converter's [-24, 24] as :57 is."""
    if peak <= 0 or not math.isfinite(peak):
        raise ValueError("peak must be finite and positive")
    return min(max(math.frexp(peak)[1] - (clamp_log2 - octaves_under), -24), 24)


# ---------------------------------------------------------------------------- the whole set


def _key(layer: int, quantity: str, slice_: str) -> str:
    return f"{layer}|{quantity}|{slice_}"


def _unkey(k: str) -> tuple[int, str, str]:
    layer, quantity, slice_ = k.split("|")
    return int(layer), quantity, slice_


class Stats:
    """All accumulators of a run (or of one rank of it), plus what the decision needs to know.

    meta:   model, config, hf_revision, corpus_sha256, texts, fork_commit, upstream_pin, tools, ...
    layers: block -> {"kind": "M"|"E"|"*", "flashprove_layer": int, "moe_index": int | None,
                      "gains": {"latent"|"shared": weight-side converter inputs, see forward.py},
                      "bonus_bits_under": int}
    """

    def __init__(self, meta: dict | None = None):
        self.meta: dict = dict(meta or {})
        self.layers: dict[int, dict] = {}
        self.acc: dict[str, Accumulator] = {}
        self.mass: dict[str, Mass] = {}
        self.router: dict[str, Router] = {}

    # -- access
    def accumulator(self, layer: int, quantity: str, slice_: str, low=None, high=None, mass=False) -> Accumulator:
        k = _key(layer, quantity, slice_)
        if k not in self.acc:
            self.acc[k] = Accumulator(low, high, mass)
        return self.acc[k]

    def mass_of(self, layer: int, measure: str, slice_: str) -> Mass:
        return self.mass.setdefault(_key(layer, measure, slice_), Mass())

    def router_of(self, layer: int, slice_: str) -> Router:
        return self.router.setdefault(_key(layer, "router", slice_), Router())

    def keys(self, quantity: str | None = None):
        for k in sorted(self.acc, key=lambda s: _unkey(s)):
            layer, q, s = _unkey(k)
            if quantity is None or q == quantity:
                yield layer, q, s

    def slices(self) -> list[str]:
        return sorted({_unkey(k)[2] for k in (*self.acc, *self.mass, *self.router)})

    def layers_with(self, quantity: str) -> list[int]:
        return sorted({layer for layer, q, _ in self.keys(quantity)})

    def merged(self, layer: int, quantity: str, slices: Iterable[str] | None = None) -> Accumulator | None:
        """One accumulator over the chosen slices (all by default), or None if none was measured."""
        out = None
        for l, q, s in self.keys(quantity):
            if l != layer or (slices is not None and s not in slices):
                continue
            a = self.acc[_key(l, q, s)]
            if out is None:
                out = Accumulator(a.low, a.high, a.mass_pos is not None)
            out.merge(a)
        return out

    def merged_mass(self, layer: int, measure: str, slices: Iterable[str] | None = None) -> Mass | None:
        out = None
        for k, m in sorted(self.mass.items()):
            l, q, s = _unkey(k)
            if l == layer and q == measure and (slices is None or s in slices):
                out = out or Mass()
                out.merge(m)
        return out

    def merged_router(self, layer: int, slices: Iterable[str] | None = None) -> Router | None:
        out = None
        for k, r in sorted(self.router.items()):
            l, _, s = _unkey(k)
            if l == layer and (slices is None or s in slices):
                out = out or Router()
                out.merge(r)
        return out

    # -- merging ranks
    def merge(self, o: "Stats") -> None:
        for k, v in o.meta.items():
            if k == "texts":
                self.meta.setdefault("texts", [])
                seen = {t["id"] for t in self.meta["texts"]}
                self.meta["texts"] += [t for t in v if t["id"] not in seen]
                self.meta["texts"].sort(key=lambda t: t["id"])
            elif k == "ranks":
                self.meta["ranks"] = sorted(set(self.meta.get("ranks", [])) | set(v))
            elif k not in self.meta:
                self.meta[k] = v
            elif self.meta[k] != v:
                raise ValueError(f"meta {k!r} differs between the parts: {self.meta[k]!r} != {v!r}")
        for b, info in o.layers.items():
            if b in self.layers and self.layers[b] != info:
                raise ValueError(f"layer {b}'s weight-side record differs between the parts")
            self.layers[b] = info
        for k, a in o.acc.items():
            if k in self.acc:
                self.acc[k].merge(a)
            else:
                self.acc[k] = Accumulator.from_json(a.to_json())
        for k, m in o.mass.items():
            self.mass.setdefault(k, Mass()).merge(m)
        for k, r in o.router.items():
            self.router.setdefault(k, Router()).merge(r)

    # -- files
    def to_json(self) -> dict:
        return {
            "format": FORMAT, "meta": self.meta,
            "layers": {str(b): v for b, v in sorted(self.layers.items())},
            "acc": {k: a.to_json() for k, a in sorted(self.acc.items())},
            "mass": {k: m.to_json() for k, m in sorted(self.mass.items())},
            "router": {k: r.to_json() for k, r in sorted(self.router.items())},
        }

    @classmethod
    def from_json(cls, d: dict) -> "Stats":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        s = cls(d["meta"])
        s.layers = {int(b): v for b, v in d["layers"].items()}
        s.acc = {k: Accumulator.from_json(v) for k, v in d["acc"].items()}
        s.mass = {k: Mass.from_json(v) for k, v in d["mass"].items()}
        s.router = {k: Router.from_json(v) for k, v in d["router"].items()}
        return s

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), sort_keys=True, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path) -> "Stats":
        return cls.from_json(json.loads(Path(path).read_text()))


def merge_files(out, inputs) -> Stats:
    total = Stats()
    for p in inputs:
        total.merge(Stats.load(p))
    total.save(out)
    return total
