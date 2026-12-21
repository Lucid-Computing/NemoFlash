#!/usr/bin/env python3
"""RFC 0013's pre-registered analysis of FlashProve scores on Ultra (§4, §5, §6).

Pure Python 3.10+, standard library only. Nothing here touches GPUs, weights or upstream.

    python3 eval/analyze.py report SCORES.jsonl --prereg eval/PREREG.md > eval/REPORT.md
    python3 eval/analyze.py report SCORES.jsonl --prereg eval/PREREG.md --draft --set redrawn_groups=500
    python3 eval/analyze.py coverage --sims 1000          # RFC 0013 test plan item 1
    python3 eval/analyze.py prereg eval/PREREG.md         # parse and print the parameters

`report` refuses a PREREG.md whose parameters still say TO FILL, unless --draft; a draft
report says DRAFT in its first line. --set overrides a parameter, only under --draft (the
dry run of test plan item 3), and the report lists every override.

SCORES.jsonl: one JSON object per line, one reply each:

    {"cond": "H", "lang": "en", "len": "1K", "prompt_id": "en-cal-0001",
     "prompt_len": 812,                      # or "prompt": [token ids]
     "reply": [token ids],                   # needed: n, and the rule's seed test (rule.rs:253)
     "seed": "<64 hex digits>", "temperature": 0, "limit": 1024,
     "ending": "finished", "cut": false, "state": "yes",
     "score": [G, K, E],                     # from check.py's yes; null if no proof passed
     "run": "<RFC 0016 manifest id>"}

- cond: H, H-mtp, A1..A9 (RFC 0013 §2). A6 may instead be built here from H and its
  source condition by PREREG's `mixes` (k of 30 replies replaced, per group).
- lang: en ja pl es wo so ha zu. len: "1K" or "8K". T is temperature / 256.
- temperature counts 256ths, as upstream's requests do (rule.rs:52): 0, 256, or e.g. 154
  for 0.6. G counts 2^-10 nats (spec/ENDS.md:44).
- The other fields are the client's own request (eval/rule.py, class Request).
- One reply per prompt per cell; conditions are paired by prompt_id (RFC 0013 §4).

Definitions (fixed here, before any score is read):
- A group is `size` replies to distinct prompts of one cell, judged by eval/rule.py's
  `group` with PREREG's salt and no --line-alarm. Passed is code 0; alarm is code 4.
- Redrawn estimator (RFC 0013 §4.1): `redrawn_groups` groups drawn without replacement;
  the rate is the share that pass. Its interval is the percentile interval of
  `bootstrap_resamples` resamples of the cell's prompts; within each resample the rate is
  redrawn with `bootstrap_inner_groups` groups (Monte Carlo noise only widens it). Copies
  of a prompt in a resample count as distinct prompts and seeds (Request.copy).
- Disjoint estimator (§4.2): a seeded shuffle into floor(n / size) groups; x of m pass;
  Clopper-Pearson exact interval.
- Units per token of a reply: G / n, in 2^-10 nats (the group bar 7.75/256 nats is 31).
  Percentiles interpolate linearly (type 7). Replies without a score are left out and counted.
- AUC: P(dishonest value > honest value) + half the ties (Mann-Whitney), by reply units per
  token on prompts that both arms scored, with Hanley-McNeil and paired-bootstrap intervals;
  and by group mean, on a shared disjoint partition of those prompts.
- Words: exact, consistent, too short to tell; "np" is every other word. Shown at T 0 and 1
  only (guide/scores.md:77: inexact replies at other temperatures aren't judged).
- At limit: n >= limit.
- A "lower bound" or "upper bound" is an end of the reported two-sided interval at `level`.
- Coverage (`coverage`, RFC 0013 test plan item 1) on synthetic rules: the disjoint
  Clopper-Pearson interval holds >= 94% at every rate tried; the redrawn percentile interval
  does not (0.81-0.935 at 1,000 simulations when a group tolerates 2 misses of 30; far less
  near 1 when it tolerates 0 or 1). Which interval decides is PREREG.md's to fix.
- Bonferroni: headline cells get intervals at 1 - (1 - level) / k, k = number of headline
  conditions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rule  # noqa: E402

TO_FILL = "TO FILL"
LANG_ORDER = ["en", "ja", "pl", "es", "wo", "so", "ha", "zu"]
COND_ORDER = ["H", "H-mtp", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"]
COLUMNS = ("cond", "lang", "T", "len", "n", "m", "pass (redrawn) [95%]", "pass (disjoint) [CP 95%]",
           "alarm", "exact/cons/short/np %", "units/tok p5/p50/p95", "AUC vs H [95%]", "runs")  # RFC 0013 §6

# Defaults for a --draft run only; a real report takes every value from PREREG.md.
DEFAULTS = {
    "seed": "0", "rule_salt": "nemoflash-rfc0013", "group_size": "30", "redrawn_groups": "10000",
    "bootstrap_resamples": "2000", "bootstrap_inner_groups": "200", "level": "0.95",
    "reference": "H", "headline": "A1, A2, A3, A4", "mixes": "",
    "d8_en_lower": "0.90", "d8_ja_pl_lower": "0.75", "d8_a3_upper": "0.10",
    "accept_languages": "en, ja, pl, es", "accept_temperatures": "0, 1", "accept_lower": "0.90",
}
REQUIRED_KEYS = ("tag", "analysis_commit", "fork_commit", "upstream_pin", "model_revision", "a1_mode",
                 *DEFAULTS)


# ====================================================================== statistics
def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b), by Lentz's continued fraction (NR 6.4)."""
    if not (a > 0 and b > 0):
        raise ValueError("a and b must be positive")
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x > (a + 1) / (a + b + 2):
        return 1.0 - betainc(b, a, 1.0 - x)
    tiny, eps = 1e-300, 1e-15
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < eps:
            break
    return math.exp(ln_front) * h / a


def beta_ppf(q: float, a: float, b: float) -> float:
    """The q-quantile of Beta(a, b), by bisection on betainc (monotone in x)."""
    if not 0 <= q <= 1:
        raise ValueError("q must lie in [0, 1]")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return (lo + hi) / 2


def clopper_pearson(x: int, n: int, level: float = 0.95, sides: int = 2) -> tuple[float, float]:
    """Exact binomial interval for x successes of n.

    sides=2: the two-sided interval at `level` (alpha/2 in each tail); 0 of 10 at 0.95 gives
    an upper end of 1 - 0.025^(1/10) = 0.3085.
    sides=1: each end is a one-sided bound at `level` on its own; 0 of m gives an upper bound
    of 1 - 0.05^(1/m) (0.2589 at m = 10), the numbers of RFC 0013 §4 "Power".
    """
    if not 0 <= x <= n or n < 1:
        raise ValueError("need 0 <= x <= n and n >= 1")
    tail = (1 - level) / (2 if sides == 2 else 1)
    lo = 0.0 if x == 0 else beta_ppf(tail, x, n - x + 1)
    hi = 1.0 if x == n else beta_ppf(1 - tail, x + 1, n - x)
    return lo, hi


def binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, min(k, n) + 1))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k)."""
    return 1.0 - binom_cdf(k - 1, n, p) if k > 0 else 1.0


def hypergeom_cdf(k: int, total: int, marked: int, draws: int) -> float:
    """P(X <= k) for X marked items among `draws` drawn without replacement from `total`."""
    den = math.comb(total, draws)
    return sum(math.comb(marked, i) * math.comb(total - marked, draws - i)
               for i in range(0, min(k, marked, draws) + 1)) / den


def percentile(sorted_xs: list, q: float) -> float:
    """Linear interpolation between order statistics (Hyndman-Fan type 7, numpy's default)."""
    if not sorted_xs:
        return float("nan")
    h = (len(sorted_xs) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (h - lo) * (sorted_xs[hi] - sorted_xs[lo])


def interval(dist_sorted: list, level: float) -> tuple[float, float]:
    """Percentile interval of a sorted bootstrap distribution."""
    tail = (1 - level) / 2
    return percentile(dist_sorted, tail), percentile(dist_sorted, 1 - tail)


def bootstrap(n: int, stat, n_boot: int, rng: random.Random) -> list:
    """Sorted stat(indices) over n_boot resamples of range(n) with replacement."""
    pop = range(n)
    return sorted(stat(rng.choices(pop, k=n)) for _ in range(n_boot))


def auc(neg: list, pos: list) -> float:
    """Mann-Whitney AUC: P(pos > neg) + P(pos == neg) / 2."""
    if not neg or not pos:
        return float("nan")
    tagged = sorted([(v, 0) for v in neg] + [(v, 1) for v in pos], key=lambda t: t[0])
    rank_pos, i = 0.0, 0
    while i < len(tagged):
        j = i
        while j + 1 < len(tagged) and tagged[j + 1][0] == tagged[i][0]:
            j += 1
        mid = (i + j) / 2 + 1  # 1-based midrank
        rank_pos += mid * sum(t[1] for t in tagged[i:j + 1])
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def hanley_mcneil(a: float, n_pos: int, n_neg: int, level: float = 0.95) -> tuple[float, float]:
    """Hanley & McNeil (1982) interval: a +- z se, clipped to [0, 1]. pos = the dishonest arm."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    se = math.sqrt(max(var, 0.0))
    return max(0.0, a - z * se), min(1.0, a + z * se)


def korn_graubard(p_hat: float, se: float, n_cap: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson on an effective sample n_eff = p(1 - p) / se^2, capped at n_cap (Korn & Graubard 1998).

    Not the RFC's interval, and not used in reports: `coverage` reports it beside the percentile
    interval as a candidate that was tried. It holds near 1 when a group tolerates two misses,
    and fails when one or two rare replies fail a group (0.15 at p = 0.98 with allowed = 0).
    With p in {0, 1} or se = 0, n_eff = n_cap.
    """
    n_eff = n_cap if (se <= 0 or p_hat <= 0 or p_hat >= 1) else min(n_cap, p_hat * (1 - p_hat) / se ** 2)
    x, tail = p_hat * n_eff, (1 - level) / 2
    lo = 0.0 if x <= 0 else beta_ppf(tail, x, n_eff - x + 1)
    hi = 1.0 if x >= n_eff else beta_ppf(1 - tail, x + 1, n_eff - x)
    return lo, hi


def sd(xs: list) -> float:
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / max(len(xs) - 1, 1))


def bonferroni_level(level: float, k: int) -> float:
    """Each of k claims at 1 - (1 - level) / k keeps the family's error at 1 - level."""
    return 1 - (1 - level) / max(k, 1)


# ====================================================================== groups and estimators
Unit = tuple  # the replies of one prompt that a group may use: (reply,) or (honest, cheat)


def plain_builder(rng, units, size):
    return [u[0] for u in units]


def mix_builder(k: int):
    """A6 (RFC 0013 §2): k of the group's replies come from the cheat, the rest from H."""
    def build(rng, units, size):
        cheat = set(rng.sample(range(size), k))
        return [u[1] if i in cheat else u[0] for i, u in enumerate(units)]
    return build


def judge(reqs: list, salt: str) -> int:
    return rule.group(reqs, salt, False)[1]


def redrawn(units: list, rng: random.Random, groups: int, size: int, salt: str, build=plain_builder):
    """(pass rate, alarm rate) over `groups` groups of `size` distinct units, or (None, None)."""
    if len(units) < size or groups < 1:
        return None, None
    passed = alarms = 0
    for _ in range(groups):
        code = judge(build(rng, rng.sample(units, size), size), salt)
        passed += code == rule.CODE_PASSED
        alarms += code == rule.CODE_ALARM
    return passed / groups, alarms / groups


def disjoint(units: list, rng: random.Random, size: int, salt: str, build=plain_builder):
    """(passes, m, alarms) over floor(n / size) non-overlapping groups of a seeded shuffle."""
    order = list(units)
    rng.shuffle(order)
    m = len(order) // size
    x = alarms = 0
    for g in range(m):
        code = judge(build(rng, order[g * size:(g + 1) * size], size), salt)
        x += code == rule.CODE_PASSED
        alarms += code == rule.CODE_ALARM
    return x, m, alarms


class Copies:
    """Resampled units, each copy relabelled so that it counts as its own prompt and seed."""

    def __init__(self, units):
        self.units, self.cache = units, {}

    def take(self, idx: list) -> list:
        seen: dict = {}
        out = []
        for i in idx:
            c = seen.get(i, 0)
            seen[i] = c + 1
            key = (i, c)
            u = self.cache.get(key)
            if u is None:
                u = self.units[i] if c == 0 else tuple(replace(r, copy=c) for r in self.units[i])
                self.cache[key] = u
            out.append(u)
        return out


def redrawn_with_interval(units, rng, p: "Params", build=plain_builder, levels=(0.95,)):
    """Point estimate (B groups) and percentile intervals (bootstrap of prompts) at each level."""
    rate, alarm = redrawn(units, rng, p.redrawn_groups, p.group_size, p.rule_salt, build)
    if rate is None:
        return None
    copies = Copies(units)
    dist = bootstrap(len(units), lambda idx: redrawn(copies.take(idx), rng, p.bootstrap_inner_groups,
                                                     p.group_size, p.rule_salt, build)[0],
                     p.bootstrap_resamples, rng)
    return {"rate": rate, "alarm": alarm, "ci": {lv: interval(dist, lv) for lv in levels}}


# ====================================================================== records and cells
@dataclass
class Record:
    cond: str
    lang: str
    T: str
    length: str
    prompt_id: str
    req: rule.Request
    run: str | None


def t_label(temperature) -> str:
    if temperature is None:
        return "?"
    t = f"{temperature / 256:.2f}".rstrip("0").rstrip(".")
    return t or "0"


def read_records(lines) -> tuple[list[Record], list[str]]:
    records, problems = [], []
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        d = json.loads(line)
        for key in ("cond", "lang", "len", "prompt_id", "seed", "temperature", "state"):
            if key not in d:
                problems.append(f"line {no}: lacks {key!r}")
        if "reply" not in d and "n" not in d:
            problems.append(f"line {no}: lacks 'reply' (or 'n')")
        d = dict(d)
        if "prompt" not in d or not isinstance(d["prompt"], list):
            d.setdefault("prompt_len", 0)
        req = rule.Request.from_json(d)
        req.prompt_key = str(d.get("prompt_id"))  # our prompts are named; equal ids are one ask
        records.append(Record(str(d.get("cond")), str(d.get("lang")), t_label(req.temperature),
                              str(d.get("len")), str(d.get("prompt_id")), req, d.get("run")))
    return records, problems


def cell_key(r: Record) -> tuple:
    return (r.cond, r.lang, r.T, r.length)


def sort_key(key: tuple) -> tuple:
    cond, lang, t, length = key
    base = cond.split("(")[0]
    return (COND_ORDER.index(base) if base in COND_ORDER else 99, cond,
            LANG_ORDER.index(lang) if lang in LANG_ORDER else 99, lang,
            float(t) if t.replace(".", "", 1).isdigit() else 9.0, length)


def units_per_token(req: rule.Request) -> float | None:
    if req.score is None or req.n == 0:
        return None
    return req.score[0] / req.n


def words(reqs: list) -> dict:
    counts = {"exact": 0, "cons": 0, "short": 0, "np": 0}
    for r in reqs:
        w = rule.reply(r)[0]
        counts["exact" if w == rule.EXACT else "cons" if w == rule.CONSISTENT
               else "short" if w == rule.TOO_SHORT else "np"] += 1
    return counts


# ====================================================================== parameters
@dataclass
class Params:
    raw: dict
    seed: str
    rule_salt: str
    group_size: int
    redrawn_groups: int
    bootstrap_resamples: int
    bootstrap_inner_groups: int
    level: float
    reference: str
    headline: list
    mixes: list
    d8_en_lower: float
    d8_ja_pl_lower: float
    d8_a3_upper: float
    accept_languages: list
    accept_temperatures: list
    accept_lower: float
    draft: bool = False
    overrides: dict = field(default_factory=dict)


def parse_prereg(text: str) -> dict:
    """The `key: value` lines of PREREG.md's ```prereg block (comments after #)."""
    start = text.find("```prereg\n")
    if start < 0:
        raise ValueError("PREREG.md has no ```prereg block")
    end = text.find("```", start + 10)
    out = {}
    for line in text[start + 10:end].splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"bad prereg line {line!r}")
        out[key.strip()] = value.strip()
    return out


def prereg_pools(text: str) -> list[dict]:
    """Rows of the table under '## Pools': pool, file (under eval/corpora/), sha256, prompts."""
    at = text.find("\n## Pools")
    if at < 0:
        raise ValueError("PREREG.md has no '## Pools' section")
    body = text[at + 1:]
    nxt = body.find("\n## ", 3)
    body = body if nxt < 0 else body[:nxt]
    rows = []
    for line in body.splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not line.lstrip().startswith("|") or set(cells[0]) <= {"-", " ", ":"}:
            continue
        if cells[0].lower() == "pool":
            continue
        rows.append({"pool": cells[0], "file": cells[1], "sha256": cells[2], "prompts": cells[3]})
    return rows


def params_from(raw: dict, draft: bool, overrides: dict) -> Params:
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(f"PREREG.md lacks {', '.join(missing)}")
    if overrides and not draft:
        raise ValueError("--set needs --draft: a pre-registered analysis takes PREREG.md's values")
    vals = dict(raw)
    vals.update(overrides)
    unfilled = [k for k in REQUIRED_KEYS if vals.get(k, "").upper().startswith(TO_FILL)]
    if unfilled and not draft:
        raise ValueError(f"PREREG.md still says TO FILL for: {', '.join(unfilled)} (use --draft for a dry run)")
    v = {k: (DEFAULTS[k] if vals[k].upper().startswith(TO_FILL) and k in DEFAULTS else vals[k]) for k in vals}

    def items(s):
        return [x.strip() for x in s.split(",") if x.strip()]

    return Params(
        raw=vals, seed=v["seed"], rule_salt=v["rule_salt"], group_size=int(v["group_size"]),
        redrawn_groups=int(v["redrawn_groups"]), bootstrap_resamples=int(v["bootstrap_resamples"]),
        bootstrap_inner_groups=int(v["bootstrap_inner_groups"]), level=float(v["level"]),
        reference=v["reference"], headline=items(v["headline"]),
        mixes=[tuple(m.split("/")) for m in items(v["mixes"])],
        d8_en_lower=float(v["d8_en_lower"]), d8_ja_pl_lower=float(v["d8_ja_pl_lower"]),
        d8_a3_upper=float(v["d8_a3_upper"]), accept_languages=items(v["accept_languages"]),
        accept_temperatures=items(v["accept_temperatures"]), accept_lower=float(v["accept_lower"]),
        draft=draft, overrides=overrides)


def cell_rng(p: Params, key: tuple, purpose: str) -> random.Random:
    """One RNG per cell and purpose, from PREREG's seed: results don't depend on cell order."""
    return random.Random(f"{p.seed}|{'|'.join(key)}|{purpose}")


# ====================================================================== one cell
def analyse_cell(key: tuple, units: list, build, ref_values: dict | None, p: Params,
                 headline_level: float | None) -> dict:
    levels = (p.level,) + ((headline_level,) if headline_level else ())
    reqs = [u[0] for u in units] if build is plain_builder else []
    out = {"key": key, "n": len(units), "m": len(units) // p.group_size}
    out["redrawn"] = redrawn_with_interval(units, cell_rng(p, key, "redrawn"), p, build, levels)
    x, m, alarms = disjoint(units, cell_rng(p, key, "disjoint"), p.group_size, p.rule_salt, build)
    out["disjoint"] = {"x": x, "m": m, "alarms": alarms,
                       "ci": {lv: clopper_pearson(x, m, lv) for lv in levels} if m else {}}
    out["unproved"] = sum(r.score is None for r in reqs)
    out["words"] = words(reqs) if reqs and key[2] in ("0", "1") else None
    upt = sorted(v for v in (units_per_token(r) for r in reqs) if v is not None)
    out["upt"] = (percentile(upt, 0.05), percentile(upt, 0.5), percentile(upt, 0.95)) if upt else None
    out["upt_mean"] = sum(upt) / len(upt) if upt else None
    out["at_limit"] = (sum(r.limit is not None and r.n >= r.limit for r in reqs) / len(reqs)) if reqs else None
    out["auc"] = out["auc_group"] = None
    if ref_values is not None and reqs:
        own = {r.prompt_key: units_per_token(r) for r in reqs}
        common = sorted(k for k in own if own[k] is not None and ref_values.get(k) is not None)
        if common:
            hv, av = [ref_values[k] for k in common], [own[k] for k in common]
            a = auc(hv, av)
            rng = cell_rng(p, key, "auc")
            dist = bootstrap(len(common), lambda idx: auc([hv[i] for i in idx], [av[i] for i in idx]),
                             p.bootstrap_resamples, rng)
            out["auc"] = {"auc": a, "n": len(common), "hm": {lv: hanley_mcneil(a, len(av), len(hv), lv) for lv in levels},
                          "boot": {lv: interval(dist, lv) for lv in levels}}
            order = list(common)
            rng.shuffle(order)
            g = p.group_size
            parts = [order[i * g:(i + 1) * g] for i in range(len(order) // g)]
            if parts:
                hm_ = [sum(ref_values[k] for k in part) / g for part in parts]
                am_ = [sum(own[k] for k in part) / g for part in parts]
                ag = auc(hm_, am_)
                out["auc_group"] = {"auc": ag, "m": len(parts), "hm": {lv: hanley_mcneil(ag, len(am_), len(hm_), lv) for lv in levels}}
    return out


def _cell_job(args):
    key, units, mix_k, ref_values, p, headline_level = args
    build = plain_builder if mix_k is None else mix_builder(mix_k)
    return analyse_cell(key, units, build, ref_values, p, headline_level)


# ====================================================================== decisions (§5)
def _bounds(res: dict | None, level: float):
    if res is None or res.get("redrawn") is None:
        return None
    return res["redrawn"]["ci"][level]


def rule_d8(results: dict, p: Params) -> tuple[str, list[str]]:
    """RFC 0013 §5 rule D8: list bars to 8,192 for ultra-bf16-8K, or exact replies only past 1K.

    Lists only if, at 8K, H's redrawn lower bound is >= d8_en_lower in English and
    >= d8_ja_pl_lower in Japanese and Polish, at every temperature measured there, and A3's
    redrawn upper bound at 8K is <= d8_a3_upper in every A3 8K cell. A missing cell fails.
    """
    reasons, ok = [], True
    for lang, bar in (("en", p.d8_en_lower), ("ja", p.d8_ja_pl_lower), ("pl", p.d8_ja_pl_lower)):
        cells = sorted(k for k in results if k[0] == p.reference and k[1] == lang and k[3] == "8K")
        if not cells:
            ok = False
            reasons.append(f"{p.reference} {lang} 8K: no cell")
        for k in cells:
            b = _bounds(results[k], p.level)
            if b is None:
                ok = False
                reasons.append(f"{p.reference} {lang} T={k[2]} 8K: no redrawn rate (n < {p.group_size})")
            elif b[0] < bar:
                ok = False
                reasons.append(f"{p.reference} {lang} T={k[2]} 8K: lower bound {b[0]:.3f} < {bar:.2f}")
            else:
                reasons.append(f"{p.reference} {lang} T={k[2]} 8K: lower bound {b[0]:.3f} >= {bar:.2f}")
    a3 = sorted(k for k in results if k[0] == "A3" and k[3] == "8K")
    if not a3:
        ok = False
        reasons.append("A3 8K: no cell (RFC 0013 §4's table plans none; D8 cannot list without one)")
    for k in a3:
        b = _bounds(results[k], p.level)
        if b is None or b[1] > p.d8_a3_upper:
            ok = False
            reasons.append(f"A3 {k[1]} T={k[2]} 8K: upper bound {'none' if b is None else f'{b[1]:.3f}'} > {p.d8_a3_upper:.2f}")
        else:
            reasons.append(f"A3 {k[1]} T={k[2]} 8K: upper bound {b[1]:.3f} <= {p.d8_a3_upper:.2f}")
    decision = ("list bars to 8,192 for ultra-bf16-8K" if ok
                else "no line: only exact replies pass past 1K, as upstream does for unlisted lengths")
    return decision, reasons


def honest_acceptance(results: dict, p: Params) -> tuple[bool, list[str]]:
    """RFC 0013 §5: H's redrawn lower bound >= accept_lower in each accepted language and T, at 1K."""
    ok, reasons = True, []
    for lang in p.accept_languages:
        for t in p.accept_temperatures:
            key = (p.reference, lang, t, "1K")
            b = _bounds(results.get(key), p.level)
            if b is None:
                ok = False
                reasons.append(f"{p.reference} {lang} T={t} 1K: missing")
            elif b[0] < p.accept_lower:
                ok = False
                reasons.append(f"{p.reference} {lang} T={t} 1K: lower bound {b[0]:.3f} < {p.accept_lower:.2f}")
            else:
                reasons.append(f"{p.reference} {lang} T={t} 1K: lower bound {b[0]:.3f} >= {p.accept_lower:.2f}")
    return ok, reasons


# ====================================================================== the report (§6)
def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def fmt_ci(x, ci) -> str:
    if x is None or ci is None:
        return "—"
    return f"{100 * x:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def report_row(res: dict, level: float, runs: list) -> str:
    """One row of RFC 0013 §6's table, in its column order."""
    cond, lang, t, length = res["key"]
    rd, dj = res["redrawn"], res["disjoint"]
    w = res["words"]
    if w:
        tot = sum(w.values())
        wtxt = "/".join(f"{100 * w[k] / tot:.0f}" for k in ("exact", "cons", "short", "np"))
    else:
        wtxt = "—"
    upt = "—" if res["upt"] is None else "/".join(f"{v:.1f}" for v in res["upt"])
    a = res["auc"]
    atxt = "—" if a is None else f"{a['auc']:.3f} [{a['boot'][level][0]:.3f}, {a['boot'][level][1]:.3f}]"
    cells = [cond, lang, t, length, str(res["n"]), str(res["m"]),
             fmt_ci(rd and rd["rate"], rd and rd["ci"][level]),
             "—" if not dj["m"] else f"{dj['x']}/{dj['m']} [{100 * dj['ci'][level][0]:.1f}, {100 * dj['ci'][level][1]:.1f}]",
             pct(rd and rd["alarm"]), wtxt, upt, atxt, ", ".join(runs) or "—"]
    return "| " + " | ".join(cells) + " |"


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "absent"


def build_report(records: list[Record], problems: list[str], p: Params, prereg_path: Path,
                 jobs: int = 1) -> str:
    cells: dict = {}
    for r in records:
        cells.setdefault(cell_key(r), []).append(r)
    for key, rs in cells.items():
        ids = [r.prompt_id for r in rs]
        if len(set(ids)) != len(ids):
            problems.append(f"{'/'.join(key)}: a prompt has more than one reply")
    runs = {key: sorted({r.run for r in rs if r.run}) for key, rs in cells.items()}
    k_head = len(p.headline)
    head_level = bonferroni_level(p.level, k_head) if k_head else None
    jobs_in = []
    for key, rs in cells.items():
        ref = cells.get((p.reference, *key[1:])) if key[0] != p.reference else None
        ref_values = ({r.prompt_id: units_per_token(r.req) for r in ref} if ref else None)
        hl = head_level if key[0] in p.headline else None
        jobs_in.append((key, [(r.req,) for r in sorted(rs, key=lambda r: r.prompt_id)], None, ref_values, p, hl))
    for cond, src, k in p.mixes:  # e.g. A6/A3/8: k of 30 from A3, the rest from H
        for key, rs in list(cells.items()):
            if key[0] != src:
                continue
            honest = {r.prompt_id: r.req for r in cells.get((p.reference, *key[1:]), [])}
            units = [(honest[r.prompt_id], r.req) for r in sorted(rs, key=lambda r: r.prompt_id) if r.prompt_id in honest]
            mkey = (f"{cond}({src},k={k})", *key[1:])
            runs[mkey] = sorted(set(runs.get(key, [])) | set(runs.get((p.reference, *key[1:]), [])))
            jobs_in.append((mkey, units, int(k), None, p, None))
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            outs = list(ex.map(_cell_job, jobs_in))
    else:
        outs = [_cell_job(j) for j in jobs_in]
    results = {o["key"]: o for o in outs}

    prereg_text = prereg_path.read_text(encoding="utf-8")
    raw = p.raw
    lines = []
    if p.draft:
        lines.append("**DRAFT: not a pre-registered result.** PREREG.md is unfilled or parameters were overridden.")
        lines.append("")
    lines += [
        "# RFC 0013 report: score calibration and adversarial evaluation",
        "",
        f"- Pre-registration tag: `{raw.get('tag')}`; PREREG.md sha256 `{hashlib.sha256(prereg_text.encode()).hexdigest()}`",
        f"- Analysis code commit (PREREG): `{raw.get('analysis_commit')}`; as run: eval/analyze.py sha256 "
        f"`{file_digest(HERE / 'analyze.py')}`, eval/rule.py sha256 `{file_digest(HERE / 'rule.py')}`",
        f"- Fork commit: `{raw.get('fork_commit')}`; upstream pin: `{raw.get('upstream_pin')}`; model revision: `{raw.get('model_revision')}`",
        f"- A1 served: {raw.get('a1_mode')} (native NVFP4, or *simulated*: NVFP4 dequantized and served as FP8)",
        f"- Parameters: seed `{p.seed}`, salt `{p.rule_salt}`, groups of {p.group_size}, B = {p.redrawn_groups}, "
        f"{p.bootstrap_resamples} resamples x {p.bootstrap_inner_groups} inner groups, level {p.level}",
    ]
    if p.overrides:
        lines.append(f"- Overrides (draft only): {', '.join(f'{k}={v}' for k, v in sorted(p.overrides.items()))}")
    dev = HERE / "DEVIATIONS.md"
    lines.append(f"- Deviations: {'see eval/DEVIATIONS.md, sha256 `' + file_digest(dev) + '`' if dev.exists() else 'none logged (eval/DEVIATIONS.md absent)'}")
    lines.append("- Writer settings diff per condition: see PREREG.md, Conditions.")
    all_runs = sorted({x for v in runs.values() for x in v})
    lines.append(f"- Manifest IDs (RFC 0016): {', '.join(all_runs) if all_runs else 'none in the scores'}")
    lines += ["", "Units: G in 2^-10 nats (upstream spec/ENDS.md:44); units/tok is G / n; the group bar of 7.75/256 nats a token is 31 units.",
              "Rates in percent. Intervals two-sided at the level above; disjoint intervals are Clopper-Pearson.", "",
              "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    order = sorted(results, key=sort_key)
    for key in order:
        lines.append(report_row(results[key], p.level, runs.get(key, [])))

    lines += ["", "## Other metrics per cell", "",
              "| cond | lang | T | len | mean units/tok | at limit % | unproved | AUC by group mean [HM] | AUC reply [Hanley-McNeil] |",
              "|---|---|---|---|---|---|---|---|---|"]
    for key in order:
        r = results[key]
        ag = r["auc_group"]
        a = r["auc"]
        lines.append("| " + " | ".join([*key, "—" if r["upt_mean"] is None else f"{r['upt_mean']:.2f}", pct(r["at_limit"]),
                                        str(r["unproved"]),
                                        "—" if ag is None else f"{ag['auc']:.3f} [{ag['hm'][p.level][0]:.3f}, {ag['hm'][p.level][1]:.3f}] (m={ag['m']})",
                                        "—" if a is None else f"{a['auc']:.3f} [{a['hm'][p.level][0]:.3f}, {a['hm'][p.level][1]:.3f}]"]) + " |")
    if head_level:
        lines += ["", f"## Headline claims, Bonferroni-adjusted (k = {k_head}, each at {100 * head_level:.2f}%)", "",
                  "| cond | lang | T | len | pass (redrawn) | pass (disjoint, CP) | AUC vs H (paired bootstrap) |", "|---|---|---|---|---|---|---|"]
        for key in order:
            if key[0] not in p.headline:
                continue
            r = results[key]
            rd, dj, a = r["redrawn"], r["disjoint"], r["auc"]
            lines.append("| " + " | ".join([*key, fmt_ci(rd and rd["rate"], rd and rd["ci"].get(head_level)),
                                            "—" if not dj["m"] else f"{dj['x']}/{dj['m']} [{100 * dj['ci'][head_level][0]:.1f}, {100 * dj['ci'][head_level][1]:.1f}]",
                                            "—" if a is None else f"{a['auc']:.3f} [{a['boot'][head_level][0]:.3f}, {a['boot'][head_level][1]:.3f}]"]) + " |")
    ok, why = honest_acceptance(results, p)
    d8, d8why = rule_d8(results, p)
    lines += ["", "## Decisions (PREREG.md, Decision rules)", "",
              f"**Honest acceptance (M4): {'holds' if ok else 'fails'}.**", *[f"- {x}" for x in why], "",
              f"**Rule D8: {d8}.**", *[f"- {x}" for x in d8why]]
    if problems:
        lines += ["", "## Problems in the input", *[f"- {x}" for x in problems]]
    lines += ["", "## Summary", "",
              "TO WRITE by a person, in upstream's register: with honest weights, a pass means near this model, "
              "not this precision (upstream guide/scores.md:5); \"not passed\" accuses nobody (upstream spec/ENDS.md:75).", ""]
    return "\n".join(lines)


# ====================================================================== coverage (test plan item 1)
def q_for_rate(target: float, size: int, allowed: int) -> float:
    """The per-reply miss rate q at which P(at most `allowed` misses of `size`) equals target."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(allowed, size, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def coverage(sims: int, n_boot: int, seed: int = 1, targets=(0.5, 0.9), pool: int = 300, size: int = 30,
             allowed: int = 2, level: float = 0.95, auc_deltas=(1.0, 1.8), auc_n: int = 300,
             candidates: bool = True) -> dict:
    """Share of simulations whose interval holds the truth, per estimator and scenario.

    Synthetic rule: a reply misses with probability q; a group passes if at most `allowed` of
    its `size` replies miss, so the true pass rate is BinomCDF(allowed; size, q). Prompts are
    iid, so a pool of `pool` is a sample of the population the rate is defined on.
    - redrawn: the B -> infinity limit of the redrawn rate of a pool with K misses is
      HypergeomCDF(allowed; pool, K, size); the bootstrap resamples prompts as in a report.
      (At B = 10,000 the Monte Carlo sd is at most 0.5 points; test_eval checks that the
      Monte Carlo path converges to this limit.)
    - redrawn-KG: not the RFC's; korn_graubard on the same resamples, reported as a candidate.
    - disjoint: floor(pool / size) groups, Clopper-Pearson.
    - AUC: N(0,1) honest against N(delta,1) dishonest, auc_n each, true AUC Phi(delta / sqrt 2),
      Hanley-McNeil interval.
    """
    rng = random.Random(seed)
    out = {}
    for target in targets:
        q = q_for_rate(target, size, allowed)
        truth = binom_cdf(allowed, size, q)
        memo: dict = {}

        def rate(k):
            if k not in memo:
                memo[k] = hypergeom_cdf(allowed, pool, k, size)
            return memo[k]

        hit_r = hit_k = hit_d = 0
        for _ in range(sims):
            miss = [1 if rng.random() < q else 0 for _ in range(pool)]
            dist = bootstrap(pool, lambda idx: rate(sum(miss[i] for i in idx)), n_boot, rng)
            lo, hi = interval(dist, level)
            hit_r += lo <= truth <= hi
            if candidates:
                lo, hi = korn_graubard(rate(sum(miss)), sd(dist), pool, level)
                hit_k += lo <= truth <= hi
            order = miss[:]
            rng.shuffle(order)
            m = pool // size
            x = sum(sum(order[g * size:(g + 1) * size]) <= allowed for g in range(m))
            lo, hi = clopper_pearson(x, m, level)
            hit_d += lo <= truth <= hi
        out[f"redrawn p={target}"] = hit_r / sims
        if candidates:
            out[f"redrawn-KG p={target}"] = hit_k / sims
        out[f"disjoint p={target}"] = hit_d / sims
    nd = NormalDist()
    for delta in auc_deltas:
        truth = nd.cdf(delta / math.sqrt(2))
        hit = 0
        for _ in range(sims):
            neg = [rng.gauss(0, 1) for _ in range(auc_n)]
            pos = [rng.gauss(delta, 1) for _ in range(auc_n)]
            a = auc(neg, pos)
            lo, hi = hanley_mcneil(a, auc_n, auc_n, level)
            hit += lo <= truth <= hi
        out[f"AUC={truth:.3f}"] = hit / sims
    return out


def coverage_floor(sims: int, nominal_floor: float = 0.94, alpha: float = 0.01) -> float:
    """The least observed coverage that a true coverage of nominal_floor gives with prob >= 1 - alpha.

    Observed hits ~ Binomial(sims, c). We fail a run only if it rejects c >= nominal_floor
    one-sidedly at alpha: the floor is the largest h / sims with P(X < h | nominal_floor) <= alpha.
    At sims = 200 that is 0.900; at 1,000 RFC 0013 asks for 0.94 itself, which run_coverage uses.
    """
    h = 0
    while h <= sims and binom_cdf(h - 1, sims, nominal_floor) <= alpha:
        h += 1
    return (h - 1) / sims


# ====================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="write REPORT.md (RFC 0013 §6) to stdout")
    rp.add_argument("scores")
    rp.add_argument("--prereg", required=True)
    rp.add_argument("--draft", action="store_true", help="allow TO FILL values and --set (dry runs only)")
    rp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    rp.add_argument("--jobs", type=int, default=1, help="cells in parallel (results do not depend on it)")
    cp = sub.add_parser("coverage", help="RFC 0013 test plan item 1")
    cp.add_argument("--sims", type=int, default=1000)
    cp.add_argument("--boot", type=int, default=2000)
    cp.add_argument("--seed", type=int, default=1)
    cp.add_argument("--targets", default="0.5,0.8,0.9,0.95")
    cp.add_argument("--allowed", type=int, default=2, help="misses a passing group may hold (synthetic rule)")
    pp = sub.add_parser("prereg", help="parse PREREG.md and print its parameters")
    pp.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "prereg":
        text = Path(a.path).read_text(encoding="utf-8")
        print(json.dumps({"params": parse_prereg(text), "pools": prereg_pools(text)}, indent=2))
        return 0
    if a.cmd == "coverage":
        res = coverage(a.sims, a.boot, a.seed, tuple(float(x) for x in a.targets.split(",")), allowed=a.allowed)
        for k, v in res.items():
            print(f"{k:24s} {v:.3f}  {'ok' if v >= 0.94 else 'UNDER 0.94'}")
        return 0 if all(v >= 0.94 for v in res.values()) else 1
    prereg = Path(a.prereg)
    overrides = dict(s.split("=", 1) for s in a.set)
    try:
        p = params_from(parse_prereg(prereg.read_text(encoding="utf-8")), a.draft, overrides)
    except ValueError as e:
        print(f"analyze.py: {e}", file=sys.stderr)
        return 2
    with open(a.scores, encoding="utf-8") as f:
        records, problems = read_records(f)
    print(build_report(records, problems, p, prereg, a.jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
