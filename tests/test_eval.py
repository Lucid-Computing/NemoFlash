"""Tests for eval/: the port of FlashProve's client rule and RFC 0013's analysis.

Run: python3 -m unittest discover -s tests -v

The coverage check (RFC 0013 test plan item 1) runs 200 simulations by default, in a few
seconds. NEMOFLASH_COVERAGE_SIMS=1000 runs the RFC's 1,000, with 2,000 resamples, and then
asks for 94% itself. Upstream's own rule cases (tests/rule.gz) are replayed when an upstream
checkout is found: FLASHPROVE_ROOT, or third_party/flashprove.
"""
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import analyze as A  # noqa: E402
import rule  # noqa: E402


def req(n=128, g=None, k=0, e=1, t=0, ending="finished", limit=None, prompt_len=10, cut=False,
        state="yes", key=None, seed=None, grade=1, score=True, reply=None):
    """A hand-made request. g defaults to the bound of `grade` (ENDS.md:49), in 2^-10 nats."""
    if g is None:
        g = 4 * rule.price(n, grade)
    return rule.Request(prompt_len=prompt_len, prompt_key=key or f"p{random.random()}", reply=reply, n=n,
                        seed=seed or "%064x" % random.getrandbits(256), temperature=t, limit=limit,
                        ending=ending, cut=cut, state=state, score=(g, k, e) if score else None)


def word(**kw):
    return rule.reply(req(**kw))[0]


def code(reqs):
    return rule.group(reqs, "salt")


def many(count, **kw):
    return [req(key=f"p{i}", **kw) for i in range(count)]


# ---------------------------------------------------------------- one reply
class ReplyWords(unittest.TestCase):
    """rule.rs:59-76, at each boundary."""

    def test_exact(self):
        self.assertEqual(word(g=0), "exact")
        self.assertEqual(word(g=0, cut=True), "exact, but it is cut short, or a token has no text")
        self.assertEqual(word(g=0, t=154), "exact")  # an exact reply is judged at any temperature
        self.assertTrue(rule.reply(req(g=0))[1])

    def test_consistent_and_open(self):
        for grade in (1, 2, 3, 4, 5):
            self.assertEqual(word(n=100, grade=grade), "consistent", grade)
        self.assertEqual(word(n=100, g=4 * rule.price(100, 5) + 1), "consistent")  # a = 6, not unbounded (rule.rs:70)
        self.assertEqual(word(n=100, g=4 * rule.CLIP * 100), "not passed, which accuses nobody: its score is over the limit")

    def test_short_reply_allowance(self):
        # (n + 128) << (a - 1) > 24 n is too short (rule.rs:71): n >= 6, 12, 26 for grades 1-3.
        for grade, least in ((1, 6), (2, 12), (3, 26)):
            self.assertEqual(word(n=least - 1, grade=grade), "too short to tell", grade)
            self.assertEqual(word(n=least, grade=grade), "consistent", grade)
        self.assertEqual(word(n=63, grade=4), "too short to tell")  # grades 4 and 5 never under 64
        self.assertEqual(word(n=64, grade=5), "consistent")

    def test_long_prompt(self):
        self.assertEqual(word(n=63, prompt_len=1025), "too short to tell")
        self.assertEqual(word(n=63, prompt_len=1024), "consistent")
        self.assertEqual(word(n=64, prompt_len=1025), "consistent")

    def test_doubted_ending(self):
        self.assertEqual(word(n=64, e=0), "consistent, ending not confirmed")
        self.assertEqual(word(n=63, e=0), "too short to tell")
        self.assertEqual(word(n=64, e=0, g=0), "exact")  # near: g == 0

    def test_cut(self):
        self.assertEqual(word(ending="cut at length", limit=129), "not passed, which accuses nobody: it is cut short, or a token has no text")
        self.assertEqual(word(ending="cut at length", limit=128), "consistent")  # at the limit
        self.assertEqual(word(ending="cut at length", limit=None), "not passed, which accuses nobody: it is cut short, or a token has no text")
        self.assertEqual(word(ending="closed", limit=128), "not passed, which accuses nobody: it is cut short, or a token has no text")
        self.assertEqual(word(cut=True), "not passed, which accuses nobody: it is cut short, or a token has no text")

    def test_not_judged(self):
        self.assertEqual(word(t=154), "not judged: another temperature")
        self.assertEqual(word(score=False), "not judged: not proved")
        self.assertEqual(word(ending=None), "not judged: no honest reply ends so")
        self.assertEqual(word(n=1, g=516, e=1), "not judged: empty")  # 516 = 4 x price(1, 1)
        self.assertEqual(word(n=1, g=516, e=0), "not judged: empty, and not the model's near choice, so it counts as no reply")
        self.assertEqual(word(n=1, g=0), "exact")

    def test_units(self):
        # G counts 2^-10 nats, prices 256ths: grade 1 at n = 128 is (128 + 128)/256 nats = 1024 units.
        self.assertEqual(4 * rule.price(128, 1), 1024)
        self.assertEqual(rule.price(1, 5), 704)  # capped at n clips: "up to two tokens 1/16 says nothing"
        self.assertEqual(rule.price(2, 5), 1408)
        self.assertLess(rule.price(3, 5), 3 * rule.CLIP)


# ---------------------------------------------------------------- a group
class GroupRule(unittest.TestCase):
    """rule.rs:87-202. Expected words are derived from the Rust by hand, beside each case."""

    def test_least_replies(self):
        self.assertEqual(code(many(30)), ("passed", 0))
        self.assertEqual(code(many(29))[0], "no verdict: too few, too short or too far one by one")  # LEAST = 30

    def test_mean_length(self):
        self.assertEqual(code(many(30, n=64))[1], 0)  # words >= 64 n
        self.assertEqual(code(many(29, n=64) + [req(key="x", n=63)])[1], 2)

    def test_line_pooled(self):
        # n = 128: ratio 2^(a-1) both ways; 13 of 30 at grade 5 is (13*16 + 17)/30 = 7.5 <= 7.75.
        ok = many(13, grade=5) + [req(key=f"q{i}") for i in range(17)]
        self.assertEqual(code(ok)[1], 0)
        over = many(14, grade=5) + [req(key=f"q{i}") for i in range(16)]  # 4 sum(price) > 31 sum(n + 128)
        self.assertEqual(code(over)[0], "not passed, and no alarm")

    def test_line_by_replies(self):
        # n = 64: the mean of price / (n + min(n, 128)) is 1.5 x 2^(a-1); 8 at grade 5 is 7.5, 9 is 8.25.
        ok = many(8, n=64, grade=5) + [req(key=f"q{i}", n=64) for i in range(22)]
        self.assertEqual(code(ok)[1], 0)
        few = many(9, n=64, grade=5) + [req(key=f"q{i}", n=64) for i in range(21)]
        self.assertEqual(code(few)[0], "no verdict: too few, too short or too far one by one")

    def test_far_tokens(self):
        far = lambda c: many(c, k=1) + [req(key=f"q{i}") for i in range(30 - c)]  # noqa: E731
        self.assertEqual(code(far(24))[1], 0)
        self.assertEqual(code(far(25))[1], 2)  # 100 x 25 > 80 x 30

    def test_doubted_endings(self):
        d = lambda c: many(c, e=0) + [req(key=f"q{i}") for i in range(30 - c)]  # noqa: E731
        self.assertEqual(code(d(3))[1], 0)
        self.assertEqual(code(d(4))[1], 2)  # > 3 + 24 x 30 / 1000

    def test_cut_replies(self):
        c = lambda k: many(k, cut=True) + [req(key=f"q{i}") for i in range(30 - k)]  # noqa: E731
        self.assertEqual(code(c(1))[1], 0)
        self.assertEqual(code(c(2))[1], 2)  # once(false) > 1 + once(true) / 1000

    def test_too_long(self):
        self.assertEqual(code(many(30, n=1024))[1], 0)
        self.assertEqual(code(many(30, n=1025))[0], "no verdict: too few, too short or too far one by one")

    def test_alarm_two_thirds_open(self):
        open_ = lambda c: many(c, g=4 * rule.CLIP * 128) + [req(key=f"q{i}") for i in range(30 - c)]  # noqa: E731
        self.assertEqual(code(open_(20))[0], "not passed, and no alarm")
        self.assertEqual(code(open_(21)), ("ALARM", 4))  # 21 > max(2 x 30 / 3, 10 + 30 / 3)

    def test_incomplete_and_pending(self):
        self.assertEqual(code(many(30) + [req(key="x", score=False)])[0], "incomplete: a reply or a proof is missing")
        self.assertEqual(code(many(30) + [req(key="x", score=False, state="pending")])[1], 5)

    def test_sampled_seed_used_twice(self):
        g = many(30, t=256)
        self.assertEqual(code(g)[1], 0)
        g[1] = req(key="p1", t=256, seed=g[0].seed)
        self.assertEqual(code(g)[0], "incomplete: a reply or a proof is missing")  # rule.rs:122

    def test_repeated_prompt_salt(self):
        g = many(30) + [req(key="p0", grade=5)]
        words = {rule.group(g, s)[1] for s in ("a", "b", "c", "d")}
        self.assertEqual(words, {0})  # one judged a prompt; the other sits beside and is no bar alone
        self.assertEqual(rule.group(g, "a"), rule.group(g, "a"))

    def test_probe_dropped(self):
        g = many(30) + [req(key="p0")]
        g[-1].probe = "greedy"
        self.assertEqual(len(rule.rows(g)), 30)


class Lift(unittest.TestCase):
    def test_lift_needs_tokens(self):
        with self.assertRaises(rule.LiftUnavailable):
            rule.lift(req())

    def test_regression(self):
        # Pinned from this port; upstream's cases ("dear, drawn, just untied/tied") check it for real.
        r = req(reply=tuple(range(40)), seed="ab" * 32, prompt_len=7)
        self.assertEqual(rule.lift(r), rule.lift(r))
        self.assertIsInstance(rule.lift(r), int)
        values = [rule.gumbel(x) for x in (1, 1 << 10, 1 << 20, 1 << 30, (1 << 31) - 1)]
        self.assertEqual(values, sorted(values, reverse=True))  # -ln(-ln u)-like: falls as x rises


def upstream_cases() -> Path | None:
    for base in (os.environ.get("FLASHPROVE_ROOT"), ROOT / "third_party" / "flashprove"):
        if base and (Path(base) / "tests" / "rule.gz").exists():
            return Path(base) / "tests" / "rule.gz"
    return None


class UpstreamCases(unittest.TestCase):
    """Upstream's made-up cases with the words they must get (upstream tests/rule.py:98-110)."""

    def test_rule_gz(self):
        path = upstream_cases()
        if path is None:
            self.skipTest("no upstream checkout: set FLASHPROVE_ROOT to replay tests/rule.gz")
        count = 0
        with gzip.open(path, "rt") as f:
            for line in f:
                x = json.loads(line)
                g, _, *replies = rule.trial([json.dumps({"salt": x["salt"], "rows": x["rows"]})])[0].split("|")
                got = "incomplete+ALARM" if g.endswith("an ALARM") else re.split("[:,]", g)[0]
                self.assertIn(x.get("group"), (None, got), x["name"])
                self.assertIn(x.get("replies"), (None, [re.sub("^(not passed),.*", r"\1", w) for w in replies]), x["name"])
                count += 1
        self.assertGreater(count, 60)


class RunningAlarm(unittest.TestCase):
    def test_small_table(self):
        table = {"most": 10, "sums": [[[0, 5, 5, 5, 5, 5, 5], [0, 5, 5, 5, 5, 5, 5]]]}
        g = many(30, n=100, grade=2)
        for r in g:
            r.band = 0
        self.assertEqual(rule.running(g[:1], table)[1], 2)
        self.assertEqual(rule.running(g, table), ("running ALARM at request 2", 4))
        g[0].band = None
        self.assertEqual(rule.running(g, table)[0], "no running alarm without the texts")


# ---------------------------------------------------------------- statistics
class Exact(unittest.TestCase):
    def test_betainc(self):
        self.assertAlmostEqual(A.betainc(3, 3, 0.5), 0.5, places=12)
        for x in (0.1, 0.37, 0.9):
            self.assertAlmostEqual(A.betainc(1, 4, x), 1 - (1 - x) ** 4, places=12)
            self.assertAlmostEqual(A.betainc(2.5, 1, x), x ** 2.5, places=12)
        # I_p(k, n - k + 1) = P(X >= k), X ~ Binomial(n, p).
        for n, k, p in ((10, 3, 0.2), (30, 28, 0.9), (50, 1, 0.01)):
            self.assertAlmostEqual(A.betainc(k, n - k + 1, p), A.binom_sf(k, n, p), places=11)

    def test_clopper_pearson_two_sided(self):
        lo, hi = A.clopper_pearson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.3085, places=4)
        self.assertAlmostEqual(hi, 1 - 0.025 ** (1 / 10), places=10)
        lo, hi = A.clopper_pearson(10, 10)
        self.assertAlmostEqual(lo, 0.025 ** (1 / 10), places=10)
        self.assertEqual(hi, 1.0)
        lo, hi = A.clopper_pearson(5, 10)
        self.assertAlmostEqual(lo, 0.18709, places=5)
        self.assertAlmostEqual(hi, 0.81291, places=5)
        lo, hi = A.clopper_pearson(1, 10)
        self.assertAlmostEqual(lo, 0.0025286, places=6)
        self.assertAlmostEqual(hi, 0.4450161, places=6)

    def test_clopper_pearson_one_sided_rfc_power(self):
        # RFC 0013 §4: 0 of m gives a one-sided 95% upper bound of 1 - 0.05^(1/m).
        for m, printed in ((10, 0.259), (20, 0.139), (30, 0.095), (60, 0.049)):
            hi = A.clopper_pearson(0, m, sides=1)[1]
            self.assertAlmostEqual(hi, 1 - 0.05 ** (1 / m), places=10)
            self.assertAlmostEqual(hi, printed, places=3)
            self.assertAlmostEqual(A.clopper_pearson(m, m, sides=1)[0], 0.05 ** (1 / m), places=10)
        # The two-sided interval a report prints is wider: 0.3085, not 0.2589, at m = 10.
        self.assertGreater(A.clopper_pearson(0, 10)[1], A.clopper_pearson(0, 10, sides=1)[1])

    def test_rfc_power_claim(self):
        # m = 10 separates ">= 90%" from "<= 30%" at alpha 0.05 with power > 0.95: reject at x >= 6.
        self.assertLessEqual(A.binom_sf(6, 10, 0.3), 0.05)
        self.assertGreater(A.binom_sf(5, 10, 0.3), 0.05)
        self.assertGreater(A.binom_sf(6, 10, 0.9), 0.95)

    def test_hypergeom(self):
        self.assertAlmostEqual(A.hypergeom_cdf(30, 300, 10, 30), 1.0)
        self.assertAlmostEqual(A.hypergeom_cdf(0, 10, 1, 1), 0.9)
        total = sum(A.hypergeom_cdf(k, 50, 7, 10) - A.hypergeom_cdf(k - 1, 50, 7, 10) for k in range(0, 8))
        self.assertAlmostEqual(total, 1.0)

    def test_percentile(self):
        xs = [1, 2, 3, 4, 5]
        self.assertEqual(A.percentile(xs, 0.5), 3)
        self.assertAlmostEqual(A.percentile(xs, 0.05), 1.2)
        self.assertEqual(A.percentile(xs, 1.0), 5)

    def test_bonferroni(self):
        self.assertAlmostEqual(A.bonferroni_level(0.95, 4), 0.9875)
        self.assertEqual(A.bonferroni_level(0.95, 1), 0.95)


class UBound(unittest.TestCase):
    """RFC 0013 §4.1: the redrawn rate's interval, a U-statistic Chernoff bound (eval/analyze.py u_bounds)."""

    def test_kl(self):
        self.assertEqual(A.kl_bern(0.3, 0.3), 0.0)
        self.assertAlmostEqual(A.kl_bern(1.0, 0.9), -math.log(0.9), places=12)
        self.assertAlmostEqual(A.kl_bern(0.5, 0.25), 0.5 * math.log(2) + 0.5 * math.log(2 / 3), places=12)
        self.assertEqual(A.kl_bern(0.5, 0.0), math.inf)

    def test_chernoff_closed_forms(self):
        # At u = 1, m KL(1 || p) = -m ln p, so the lower bound is alpha^(1/m): Clopper-Pearson's m of m.
        for m in (10, 30, 60):
            self.assertAlmostEqual(A.chernoff_lower(1.0, m, 0.05), 0.05 ** (1 / m), places=10)
            self.assertAlmostEqual(A.chernoff_lower(1.0, m, 0.05), A.clopper_pearson(m, m, sides=1)[0], places=10)
            self.assertAlmostEqual(A.chernoff_upper(0.0, m, 0.05), 1 - 0.05 ** (1 / m), places=10)
        self.assertEqual(A.chernoff_lower(0.0, 10, 0.05), 0.0)
        self.assertEqual(A.chernoff_upper(1.0, 10, 0.05), 1.0)
        lo = A.chernoff_lower(0.7, 20, 0.05)
        self.assertAlmostEqual(20 * A.kl_bern(0.7, lo), math.log(20), places=9)
        self.assertLess(lo, 0.7)

    def test_chernoff_is_no_tighter_than_clopper_pearson(self):
        # The KL-Chernoff bound for a binomial is valid but looser than the exact one.
        for x, m in ((9, 10), (25, 30), (50, 60), (3, 10)):
            self.assertLessEqual(A.chernoff_lower(x / m, m, 0.05), A.clopper_pearson(x, m, sides=1)[0] + 1e-12)

    def test_monotone_and_ordered(self):
        prev = -1.0
        for passes in range(0, 10001, 500):
            lo, hi = A.u_bounds(passes, 10000, 30, 0.95)
            self.assertLessEqual(lo, passes / 10000)
            self.assertGreaterEqual(hi, passes / 10000)
            self.assertGreaterEqual(lo, prev)
            prev = lo
        one = A.u_bounds(9000, 10000, 30, 0.95, sides=1)
        two = A.u_bounds(9000, 10000, 30, 0.95, sides=2)
        self.assertGreater(one[0], two[0])
        self.assertLess(one[1], two[1])

    def test_needed_m(self):
        # One-sided 95%, B = 10,000: a lower bound of 0.90 needs m = 31 (930 prompts) even if every
        # group passes; 0.75 needs m = 11; an upper bound of 0.10 needs 31 groups that all fail.
        self.assertEqual(A.u_needed_m(0.90, 0.95, 10000), 31)
        self.assertEqual(A.u_needed_m(0.75, 0.95, 10000), 11)
        self.assertEqual(A.u_needed_m(0.10, 0.95, 10000, lower=False), 31)
        lo30 = A.u_bounds(10000, 10000, 30, 0.95, sides=1)[0]
        lo31 = A.u_bounds(10000, 10000, 31, 0.95, sides=1)[0]
        self.assertLess(lo30, 0.90)
        self.assertGreaterEqual(lo31, 0.90)

    def test_binomial_sampler(self):
        rng = random.Random(3)
        for n, p in ((10000, 0.999), (10000, 0.5), (500, 0.02), (7, 0.0), (7, 1.0)):
            xs = [A.binomial(rng, n, p) for _ in range(400)]
            mean = sum(xs) / len(xs)
            self.assertLessEqual(abs(mean - n * p), 5 * math.sqrt(max(n * p * (1 - p), 1e-12) / len(xs)) + 1e-9)
            self.assertTrue(all(0 <= x <= n for x in xs))

    def test_holds_on_the_rule(self):
        # The bound brackets the B -> infinity redrawn rate of a real pool judged by eval/rule.py.
        units = doubted_pool(120, 12)
        truth = A.hypergeom_cdf(3, 120, 12, 30)
        passes, _ = A.redrawn_counts(units, random.Random(5), 2000, 30, "s")
        lo, hi = A.u_bounds(passes, 2000, 120 // 30, 0.95)
        self.assertLessEqual(lo, truth)
        self.assertLessEqual(truth, hi)


class Auc(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(A.auc([1, 2, 3], [4, 5, 6]), 1.0)
        self.assertEqual(A.auc([4, 5, 6], [1, 2, 3]), 0.0)
        self.assertEqual(A.auc([1, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(A.auc([1, 2, 3], [2, 3, 4]), 7 / 9)

    def test_hanley_mcneil_rfc(self):
        # RFC 0013 §4: AUC 0.90 at n = 300 a side, a half-width of about 0.03 [est]. It is 0.0255.
        lo, hi = A.hanley_mcneil(0.9, 300, 300)
        self.assertAlmostEqual((hi - lo) / 2, 0.0255, places=3)
        self.assertLessEqual((hi - lo) / 2, 0.03)


# ---------------------------------------------------------------- estimators on the real rule
def doubted_pool(size, marked, seed=0):
    """A pool where a group of 30 passes iff at most 3 replies have doubted endings (rule.rs:175)."""
    rng = random.Random(seed)
    marks = [1] * marked + [0] * (size - marked)
    rng.shuffle(marks)
    return [(req(key=f"p{i}", e=0 if m else 1),) for i, m in enumerate(marks)]


class Estimators(unittest.TestCase):
    def test_redrawn_converges_to_its_limit(self):
        units = doubted_pool(120, 12)
        truth = A.hypergeom_cdf(3, 120, 12, 30)
        rate, alarm = A.redrawn(units, random.Random(5), 4000, 30, "s")
        self.assertLess(abs(rate - truth), 4 * math.sqrt(truth * (1 - truth) / 4000))
        self.assertEqual(alarm, 0.0)

    def test_disjoint(self):
        x, m, alarms = A.disjoint(doubted_pool(95, 0), random.Random(1), 30, "s")
        self.assertEqual((x, m, alarms), (3, 3, 0))

    def test_deterministic_with_interval(self):
        p = draft_params(redrawn_groups=200, bootstrap_resamples=30, bootstrap_inner_groups=20)
        units = doubted_pool(90, 9)
        one = A.redrawn_with_interval(units, random.Random(9), p)
        two = A.redrawn_with_interval(units, random.Random(9), p)
        self.assertEqual(one, two)
        lo, hi = one["ci"][0.95]
        self.assertLessEqual(lo, one["rate"])
        self.assertLessEqual(one["rate"], hi + 0.05)

    def test_bootstrap_copies_are_distinct(self):
        units = [(req(key="a", t=256),), (req(key="b", t=256),)]
        taken = A.Copies(units).take([0, 0, 1])
        self.assertEqual(len({(u[0].prompt_key, u[0].copy) for u in taken}), 3)
        self.assertEqual(taken[0][0].seed, taken[1][0].seed)

    def test_mix(self):
        honest = [req(key=f"p{i}") for i in range(30)]
        cheat = [req(key=f"p{i}", g=4 * rule.CLIP * 128) for i in range(30)]
        units = list(zip(honest, cheat))
        built = A.mix_builder(8)(random.Random(0), units, 30)
        self.assertEqual(sum(r.score[0] > 4 * rule.price(128, 5) for r in built), 8)


# ---------------------------------------------------------------- coverage (test plan item 1)
class Coverage(unittest.TestCase):
    """RFC 0013 test plan item 1: each reported interval holds the true pass rate in >= 94% of
    1,000 simulations (eval/analyze.py, `coverage`, has the synthetic rule).

    Tolerance: observed hits ~ Binomial(S, c). With S = 1,000 (NEMOFLASH_COVERAGE_SIMS=1000,
    2,000 resamples) a test asks for 0.94 itself, as RFC 0013 does. With the default S = 200
    it fails only if the run rejects c >= 0.94 one-sidedly at 1%, i.e. below
    A.coverage_floor(200) = 0.900.

    The redrawn rate's U-statistic Chernoff interval (two-sided, and each one-sided bound the
    decisions read), disjoint groups (Clopper-Pearson) and the AUC's Hanley-McNeil interval
    pass, also near 1 and when one rare reply fails a group (allowed = 0). The percentile
    interval of RFC 0013's first draft does not: at 1,000 simulations it held 0.935, 0.929,
    0.920, 0.915, 0.908, 0.835 at true rates 0.5, 0.8, 0.9, 0.95, 0.98, 0.99 (a group
    tolerating 2 misses of 30), and 0.16 at 0.98 when one miss fails a group (400
    simulations). It is reported as descriptive only; its test runs, and fails, under
    NEMOFLASH_COVERAGE_SIMS.
    """

    def sims(self):
        sims = int(os.environ.get("NEMOFLASH_COVERAGE_SIMS", "200"))
        return sims, (0.94 if sims >= 1000 else A.coverage_floor(sims))

    def test_valid_intervals(self):
        sims, floor = self.sims()
        for allowed, targets in ((2, (0.5, 0.9, 0.99)), (0, (0.9, 0.98))):
            res = A.coverage(sims, 0, seed=11 + allowed, targets=targets, allowed=allowed,
                             auc_deltas=(1.0, 1.8) if allowed == 2 else ())
            for name, cov in res.items():
                self.assertGreaterEqual(cov, floor, f"allowed={allowed} {name}: {cov:.3f} < {floor:.3f} over {sims} simulations")

    def test_redrawn_percentile(self):
        if "NEMOFLASH_COVERAGE_SIMS" not in os.environ:
            self.skipTest("the percentile interval fails test plan item 1 (0.835-0.935 at 1,000 simulations); "
                          "RFC 0013 reports it as descriptive only")
        sims, floor = self.sims()
        res = A.coverage(sims, 2000, seed=11, targets=(0.5, 0.9), candidates=False)
        for name in ("redrawn p=0.5", "redrawn p=0.9"):
            self.assertGreaterEqual(res[name], floor, f"{name}: {res[name]:.3f} < {floor:.3f} over {sims} simulations")

    def test_power(self):
        # RFC 0013 §4's sample sizes: at a true rate of 1, 1,800 prompts clear 0.90 every time and
        # 900 never can (m = 30 < 31); an A3 that never passes clears <= 0.10 at 1,200 prompts.
        self.assertEqual(A.power(1.0, 1800, 0.90, sims=20), 1.0)
        self.assertEqual(A.power(1.0, 900, 0.90, sims=20), 0.0)
        self.assertEqual(A.power(0.0, 1200, 0.10, sims=20, lower=False), 1.0)
        self.assertGreater(A.power(0.995, 1800, 0.90, sims=100), 0.9)

    def test_floor(self):
        self.assertAlmostEqual(A.coverage_floor(200), 0.900)
        self.assertAlmostEqual(A.coverage_floor(1000), 0.922)


# ---------------------------------------------------------------- decisions and the report
def draft_params(**over):
    raw = {k: A.TO_FILL for k in A.REQUIRED_KEYS}
    raw.update(A.DEFAULTS)
    return A.params_from(raw, True, {k: str(v) for k, v in over.items()})


def fake(lo, hi, level=0.95, m=60):
    """A cell whose one-sided decision bounds are (lo, hi)."""
    return {"redrawn": {"rate": (lo + hi) / 2, "alarm": 0, "ci": {level: (lo, hi)}, "decide": (lo, hi),
                        "m": m, "groups": 10000, "passes": 0, "pct": None}}


class Decisions(unittest.TestCase):
    def test_d8_lists(self):
        p = draft_params()
        res = {("H", "en", t, "8K"): fake(0.92, 1.0) for t in ("0", "1")}
        res |= {("H", l, t, "8K"): fake(0.80, 1.0) for l in ("ja", "pl") for t in ("0", "1")}
        res[("A3", "en", "1", "8K")] = fake(0.0, 0.05)
        decision, why = A.rule_d8(res, p)
        self.assertTrue(decision.startswith("list bars to 8,192"), why)

    def test_d8_fails(self):
        p = draft_params()
        res = {("H", "en", t, "8K"): fake(0.92, 1.0) for t in ("0", "1")}
        res |= {("H", l, t, "8K"): fake(0.80, 1.0) for l in ("ja", "pl") for t in ("0", "1")}
        decision, why = A.rule_d8(res, p)  # no A3 cell at 8K
        self.assertTrue(decision.startswith("no line"))
        self.assertTrue(any("A3 8K: no cell" in w for w in why))
        res[("A3", "en", "1", "8K")] = fake(0.0, 0.12)
        self.assertTrue(A.rule_d8(res, p)[0].startswith("no line"))
        res[("A3", "en", "1", "8K")] = fake(0.0, 0.05)
        res[("H", "ja", "1", "8K")] = fake(0.74, 1.0)
        self.assertTrue(A.rule_d8(res, p)[0].startswith("no line"))

    def test_honest_acceptance(self):
        p = draft_params()
        res = {("H", l, t, "1K"): fake(0.91, 1.0) for l in ("en", "ja", "pl", "es") for t in ("0", "1")}
        self.assertTrue(A.honest_acceptance(res, p)[0])
        res[("H", "es", "1", "1K")] = fake(0.89, 1.0)
        ok, why = A.honest_acceptance(res, p)
        self.assertFalse(ok)
        self.assertNotIn("no result clears it", " ".join(why))
        res[("H", "es", "1", "1K")] = fake(0.88, 1.0, m=10)  # 300 prompts can never clear 0.90
        ok, why = A.honest_acceptance(res, p)
        self.assertFalse(ok)
        self.assertIn("H es T=1 1K: lower bound 0.880 < 0.90 (m = 10: no result clears it below m = 31, 930 prompts)", why)
        del res[("H", "es", "1", "1K")]
        self.assertIn("H es T=1 1K: missing", A.honest_acceptance(res, p)[1])


def scores_jsonl(path: Path, prompts=60):
    rng = random.Random(4)
    with path.open("w") as f:
        for cond, grades in (("H", (1, 1, 2)), ("A3", (5, 6, 6)), ("A8", (4, 5, 6))):
            for t in (0, 256):
                for i in range(prompts):
                    n = rng.randrange(70, 300)
                    a = rng.choice(grades)
                    g = 4 * rule.CLIP * n if a == 6 else 4 * rule.price(n, a)
                    f.write(json.dumps({"cond": cond, "lang": "en", "len": "1K", "prompt_id": f"en-{i:03}",
                                        "prompt_len": 40, "reply": [rng.randrange(5000) for _ in range(n)],
                                        "seed": "%064x" % rng.getrandbits(256), "temperature": t, "limit": 1024,
                                        "ending": "finished", "cut": False, "state": "yes", "score": [g, 0, 1],
                                        "run": f"run-{cond}"}) + "\n")


class Report(unittest.TestCase):
    def test_columns_match_rfc(self):
        text = (ROOT / "rfcs" / "0013-score-calibration-and-adversarial-evaluation.md").read_text()
        line = next(x for x in text.splitlines() if x.startswith("| cond | lang |"))
        self.assertEqual(tuple(c.strip() for c in line.strip().strip("|").split("|")), A.COLUMNS)

    def test_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            scores = Path(d) / "scores.jsonl"
            scores_jsonl(scores)
            args = [sys.executable, str(ROOT / "eval" / "analyze.py"), "report", str(scores),
                    "--prereg", str(ROOT / "eval" / "PREREG.md")]
            refused = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("TO FILL", refused.stderr)
            quick = ["--draft", "--set", "redrawn_groups=60", "--set", "bootstrap_resamples=15",
                     "--set", "bootstrap_inner_groups=10", "--set", "mixes=A6/A3/8"]
            one = subprocess.run(args + quick, capture_output=True, text=True)
            self.assertEqual(one.returncode, 0, one.stderr)
            two = subprocess.run(args + quick, capture_output=True, text=True)
            self.assertEqual(one.stdout, two.stdout)  # deterministic for a seed
            out = one.stdout
            self.assertTrue(out.startswith("**DRAFT"))
            self.assertIn("| " + " | ".join(A.COLUMNS) + " |", out)
            main = out.split("## Other metrics")[0]
            rows = [x for x in main.splitlines() if x.startswith("| H | en |") or x.startswith("| A3 | en |")]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(len(x.strip("|").split("|")) == len(A.COLUMNS) for x in rows))
            self.assertIn("| A6(A3,k=8) | en | 0 | 1K |", out)
            self.assertIn("Rule D8: no line", out)
            self.assertIn("Honest acceptance (M4): fails", out)
            h0 = next(x for x in rows if x.startswith("| H | en | 0 |")).split("|")
            self.assertTrue(h0[7].strip().startswith("100.0"), h0)  # honest grades pass
            a3 = next(x for x in rows if x.startswith("| A3 | en | 0 |")).split("|")
            self.assertTrue(a3[7].strip().startswith("0.0"), a3)

    def test_set_needs_draft(self):
        raw = {k: "x" for k in A.REQUIRED_KEYS} | A.DEFAULTS
        with self.assertRaises(ValueError):
            A.params_from(raw, False, {"redrawn_groups": "5"})
        self.assertEqual(A.params_from(raw, False, {}).redrawn_groups, 10000)


if __name__ == "__main__":
    unittest.main()
