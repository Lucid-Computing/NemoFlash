"""Tests for tools/calibrate (RFC 0008): ranges, statistics, decision rules, outputs, the dry plan.

Synthetic layers drive each outcome of §6. Nothing here needs torch, weights or a GPU.
Run: python3 -m unittest discover -s tests -v
"""
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from calibrate import decide as D  # noqa: E402
from calibrate import forward as FW  # noqa: E402
from calibrate import ranges as R  # noqa: E402
from calibrate import stats as S  # noqa: E402


def load(name):
    return json.loads((ROOT / "configs" / f"nemotron-3-{name}.json").read_text())


def moe_stats(main, stress=(), e0=0, shared=None, meta=None):
    """One MoE layer (block 1, FlashProve layer 0): routed a values (value, weight) by slice."""
    st = S.Stats(dict({"model": "synthetic", "flashprove_layers": 2}, **(meta or {})))
    st.layers[1] = {"kind": "E", "flashprove_layer": 0, "moe_index": 0,
                    "gains": {"latent": {"converter_e": e0}, "shared": {"converter_e": e0}}}
    for slice_, vals in (("chat", main), ("stress", stress)):
        for side, hook in (("latent", "moe.routed_a"), ("shared", "moe.shared_a")):
            vs = shared if side == "shared" and slice_ == "chat" and shared is not None else vals
            if not vs:
                continue
            acc = st.accumulator(1, hook, slice_, mass=True)
            for p, (v, w) in enumerate(vs):
                acc.add(v, (f"{slice_}-0", p), w)
    return st


CLEAN = [(2.0 ** k, 1.0) for k in range(-5, 11)]          # 2^-5 .. 2^10, no faint mass


class Ranges(unittest.TestCase):
    def test_inventory(self):
        ids = [r.id for r in R.RANGES]
        self.assertEqual(ids, ["E1", "E2", "E3", "E4", "E5", "E6", "E7",
                               "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "A1"])
        for r in R.RANGES:
            self.assertIn(r.level, ("lean", "data", "public", "public/lean"))
            self.assertTrue(r.citations and all(c.startswith("upstream:") and ":" in c[9:] for c in r.citations), r.id)
            for h in r.hooks:
                self.assertIn(h, FW.HOOKS, r.id)
        self.assertEqual((R.BY_ID["E1"].low.log2, R.BY_ID["E2"].high.log2), (-13, 15))
        self.assertEqual((R.BY_ID["M1"].low.log2, R.BY_ID["M1"].high.log2), (-40, 14.5))
        self.assertEqual(R.BY_ID["M4"].extra, {"bucket_octaves": 8, "windows": 3})

    def test_score_band(self):
        self.assertAlmostEqual(R.score_band(0.0), 2 ** -12.4 + 2 ** -13)
        self.assertAlmostEqual(R.score_band(-9.0), 2 ** -8.4 + 2 ** -13)
        self.assertAlmostEqual(R.score_band(-70.0), 2 ** -2.3 + 2 ** -13)

    def test_scale_and_bonus_ports(self):
        self.assertTrue(R.fits_one_bf16(5.0))           # Ultra's routed_scaling_factor (E7)
        self.assertTrue(R.fits_one_bf16(2.5))           # Nano's
        self.assertFalse(R.fits_one_bf16(5.0 + 2 ** -10))
        self.assertTrue(R.bits_under(2.0 ** -140, -133))
        self.assertFalse(R.bits_under(2.0 ** -133, -133))
        self.assertFalse(R.bits_under(-1.5, -133))


class Histograms(unittest.TestCase):
    def test_bins(self):
        self.assertEqual(S.bin_of(1.0), 1 + 0 - S.LOW)
        self.assertEqual(S.bin_of(0.999), S.bin_of(0.5))
        self.assertEqual(S.bin_of(2.0 ** -181), S.UNDER)
        self.assertEqual(S.bin_of(2.0 ** 40), S.OVER)
        self.assertEqual(S.bin_low_log2(S.bin_of(3.0)), 1)

    def test_counts_sum_to_items(self):
        rng = random.Random(1)
        a = S.Accumulator(low=-88.0, high=18.0)
        vals = [rng.gauss(0, 30) for _ in range(5000)] + [0.0, 0.0, math.inf, math.nan, 2.0 ** -200, 2.0 ** 50]
        a.add_many(vals, "t", 0)
        self.assertEqual(a.histogram_total, len(vals))
        self.assertEqual(a.count, len(vals))
        self.assertEqual((a.zeros, a.nonfinite), (2, 2))
        finite = [v for v in vals if math.isfinite(v)]
        self.assertEqual(a.hits_low, sum(v < -88 for v in finite))
        self.assertEqual(a.hits_high, sum(v >= 18 for v in finite))
        self.assertEqual(a.max_val[0], 2.0 ** 50)
        self.assertEqual(a.count_at_or_above(5), sum(v >= 32 for v in finite))
        self.assertEqual(a.count_below(-3), sum(0 < v < 0.125 for v in finite))

    def test_merge_equals_single_pass(self):
        rng = random.Random(7)
        vals = [(rng.choice([-1, 1]) * 2.0 ** rng.uniform(-30, 20), rng.random()) for _ in range(4000)]
        single = S.Stats({"model": "m"})
        acc = single.accumulator(3, "moe.routed_a", "chat", mass=True)
        for p, (v, w) in enumerate(vals):
            acc.add(v, ("t0", p), w)
        single.mass_of(3, "mamba.step_under_min", "chat").add(0.1, 0.3)
        parts = []
        for r in range(8):
            st = S.Stats({"model": "m", "ranks": [r]})
            a = st.accumulator(3, "moe.routed_a", "chat", mass=True)
            for p, (v, w) in enumerate(vals):
                if p % 8 == r:
                    a.add(v, ("t0", p), w)
            if r == 0:
                st.mass_of(3, "mamba.step_under_min", "chat").add(0.1, 0.3)
            parts.append(st)
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, st in enumerate(reversed(parts)):
                st.save(p := Path(d) / f"rank{i}.json")
                paths.append(p)
            merged = S.merge_files(Path(d) / "all.json", paths)
            merged = S.Stats.load(Path(d) / "all.json")
        m, s = merged.acc["3|moe.routed_a|chat"], single.acc["3|moe.routed_a|chat"]
        self.assertEqual(m.summary(), s.summary())
        self.assertEqual((m.pos, m.neg), (s.pos, s.neg))
        self.assertEqual([x.value for x in m.mass_pos], [x.value for x in s.mass_pos])
        self.assertEqual(m.mass_share_below(-10), s.mass_share_below(-10))
        self.assertEqual(merged.meta["ranks"], list(range(8)))

    def test_exact_sum(self):
        s = S.ExactSum([1e100, 1.0, -1e100, 2 ** -60])
        self.assertEqual(s.value, 1.0 + 2 ** -60)

    def test_dropped_keys(self):
        self.assertEqual(S.jumps_from_decays([5.0, 8.0, 8.0, 8.0]), [0, 1, 2, 3])
        self.assertEqual(S.jumps_from_decays([0.0, 40.0], clamp=True), [0, 3])
        shares = S.dropped_shares([0.0, 8.0, 8.0, 8.0], [[1.0] * 4] * 4)
        self.assertEqual(shares, [0.0, 0.0, 0.0, 0.25])

    def test_subunit_share(self):
        self.assertEqual(S.subunit_share([1.0, 0.5, 0.0]), 0.0)
        self.assertAlmostEqual(S.subunit_share([1.0, 2.0 ** -15]), 2.0 ** -15 / math.hypot(1.0, 2.0 ** -15))


class Gains(unittest.TestCase):
    def test_converter_exponent_port(self):
        # e = min(max(frexp(sizes.max())[1], -24), 24): upstream functions/hybrid/experts_frame.py:57
        self.assertEqual(S.converter_exponent(0.75), 0)
        self.assertEqual(S.converter_exponent(1.0), 1)
        self.assertEqual(S.converter_exponent(3.0), 2)
        self.assertEqual(S.converter_exponent(2.0 ** -30), -24)
        self.assertEqual(S.converter_exponent(2.0 ** 40), 24)
        self.assertEqual(S.converter_exponent(0.0), 0)          # frexp(0.0) is (0.0, 0): sizes all 0 give 2^0, as upstream

    def test_power_toward_one(self):
        self.assertEqual(S.converter_power_exponent(5, lambda k: k <= 3), 3)
        self.assertEqual(S.converter_power_exponent(-4, lambda k: k >= -3), -3)
        self.assertEqual(S.converter_power_exponent(7), 7)
        gains = [1.0, 2.0 ** -126]
        self.assertTrue(S.lossless(gains, 7))           # 2^-133: bf16's least subnormal
        self.assertFalse(S.lossless(gains, 8))
        self.assertEqual(S.converter_power_exponent(10, lambda k: S.lossless(gains, k)), 7)

    def test_converter_check_port(self):
        sizes = [[0.5, 0.25, 0.0001, 0.6], [0.4, 0.4, 0.4, 0.4]]
        downs = [[1.0, 2.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
        c = S.converter_check(sizes, downs, reach=10.0, power=1.0)
        self.assertAlmostEqual(c["faint"], 0.0001 ** 2)
        # usual: each row's 3 smallest terms (4 * 15 // 16), then the 0.25 quantile of the two sums
        r0, r1 = 0.0001 ** 2 + 0.25 + 0.25 ** 2 * 2, 0.16 * 3
        self.assertAlmostEqual(c["usual"], min(r0, r1) + 0.25 * abs(r1 - r0))
        self.assertTrue(c["clamp_ok"])
        self.assertTrue(c["ok"])
        self.assertFalse(S.converter_check(sizes, downs, reach=2 ** 16, power=1.0)["clamp_ok"])

    def test_centred(self):
        self.assertEqual(S.centred_exponent(2.0 ** 20), 10)     # 2^20 / 2^10 in [2^10, 2^11)
        self.assertEqual(S.centred_exponent(3.0), -9)
        self.assertEqual(S.centred_exponent(2.0 ** 60), 24)


class Decide(unittest.TestCase):
    def side(self, st, side="latent"):
        return D.decide_gain(st, 1, side, dict((s, h) for s, h, _ in D.SIDES)[side])

    def test_accept(self):
        res = D.decide(moe_stats(CLEAN))
        for rid in ("E1", "E2", "E3"):
            self.assertEqual(res["rows"][rid]["outcome"], "accept", res["rows"][rid])
        self.assertFalse(res["requires_remeasure"])

    def test_e2_thin_headroom_shifts_up(self):
        st = moe_stats(CLEAN + [(2.0 ** 14, 1.0)])
        s = self.side(st)
        self.assertEqual((s["outcome"], s["chosen"], s["cause"]), ("data", 1, ["E2"]))
        res = D.decide(st)
        self.assertEqual(res["rows"]["E2"]["outcome"], "data")
        self.assertEqual(res["rows"]["E3"]["outcome"], "data")
        self.assertTrue(res["requires_remeasure"])

    def test_e2_stress_only_hits(self):
        s = self.side(moe_stats(CLEAN, stress=[(2.0 ** 15, 1.0)]))
        self.assertEqual(s["at_e0"]["e2"], "stress_only")
        self.assertEqual((s["outcome"], s["chosen"]), ("data", 2))

    def test_e2_lean(self):
        res = D.decide(moe_stats(CLEAN + [(2.0 ** 18, 1.0)]))
        self.assertEqual(res["rows"]["E2"]["outcome"], "lean")
        self.assertIn("RFC 0006", " ".join(res["rows"]["E2"]["reasons"]))

    def test_e1_band_shifts_down(self):
        st = moe_stats(CLEAN + [(2.0 ** -13.5, 2.0 ** -11 * 16)])   # faint mass just over 2^-12 of the total
        s = self.side(st)
        self.assertEqual(s["at_e0"]["e1"], "band")
        self.assertEqual((s["outcome"], s["chosen"], s["cause"]), ("data", -1, ["E1"]))
        self.assertEqual(D.decide(st)["rows"]["E1"]["outcome"], "data")

    def test_e1_lean(self):
        res = D.decide(moe_stats(CLEAN + [(2.0 ** -20, 16.0)]))
        self.assertEqual(res["rows"]["E1"]["outcome"], "lean")

    def test_converter_refusal_blocks_override(self):
        st = moe_stats(CLEAN + [(2.0 ** 14, 1.0)])
        st.layers[1]["gains"]["latent"]["lossless"] = [0, -1, -2]      # 2^1, 2^2 would lose a bit
        s = self.side(st)
        self.assertNotEqual(s["outcome"], "data")

    def test_router(self):
        for agree, in_band, out_band, want in ((9995, 5, 0, "accept"), (9950, 50, 0, "review"),
                                              (9999, 0, 1, "review"), (9800, 200, 0, "lean")):
            st = S.Stats()
            st.router_of(1, "chat").add_counts(10000, agree, in_band, out_band)
            self.assertEqual(D.decide(st)["rows"]["E4"]["outcome"], want, (agree, in_band, out_band))

    def test_router_band(self):
        choice, logits, scores = [0.9, 0.5000001, 0.5, 0.1], [2.2, 0.0, 0.0, -2.2], [0.9, 0.5, 0.5, 0.1]
        ok, _ = S.topk_disagreement_in_band(choice, logits, scores, 2, {0, 1}, {0, 2})
        self.assertTrue(ok)
        choice[1] = 0.6
        ok, excess = S.topk_disagreement_in_band(choice, logits, scores, 2, {0, 1}, {0, 2})
        self.assertFalse(ok)
        self.assertGreater(excess, 0)
        self.assertAlmostEqual(S.router_margin([0.9, 0.6, 0.5, 0.1], 2), 0.1)

    def window(self, over):
        st = S.Stats()
        for sl in ("chat", "long"):
            a = st.accumulator(0, "mamba.dropped_share", sl, *FW.HOOKS["mamba.dropped_share"])
            for p in range(10000):
                a.add(2.0 ** -11 if (sl == "long" and p < over) else 0.0, (sl, p))
            st.accumulator(0, "mamba.decay", sl, *FW.HOOKS["mamba.decay"]).add(1.0, (sl, 0))
        return D.decide(st)["rows"]

    def test_m3_m4(self):
        rows = self.window(over=1)                         # 1e-4 of positions over: at the bar
        self.assertEqual((rows["M4"]["outcome"], rows["M3"]["outcome"]), ("accept", "accept"))
        rows = self.window(over=2)
        self.assertEqual((rows["M4"]["outcome"], rows["M3"]["outcome"]), ("lean", "lean"))
        self.assertIn("long", " ".join(rows["M4"]["reasons"]))

    def test_m5(self):
        st = S.Stats()
        for name in ("B", "C"):
            a = st.accumulator(0, f"mamba.{name}_subunit_share", "chat", *FW.HOOKS[f"mamba.{name}_subunit_share"])
            for p in range(1000):
                a.add(2.0 ** -10 if name == "C" and p == 0 else 0.0, ("t", p))
        self.assertEqual(D.decide(st)["rows"]["M5"]["outcome"], "lean")

    def test_nothing_measured_is_not_accept(self):
        rows = D.decide(S.Stats())["rows"]
        self.assertTrue(all(r["outcome"] == "not measured" for r in rows.values()), rows)

    def test_config_rows(self):
        st = S.Stats({"config": load("ultra")})
        rows = D.decide(st)["rows"]
        self.assertEqual(rows["E7"]["outcome"], "accept")
        self.assertEqual(rows["M7"]["outcome"], "accept")
        self.assertEqual(rows["A1"]["outcome"], "not measured")


class Outputs(unittest.TestCase):
    def test_no_setup_file_while_an_exponent_is_unknown(self):
        self.assertIsNone(D.setup_gains_file({"pairs": [[1, None]], "reasons": ["r"]}))
        self.assertIsNone(D.setup_gains_file({"pairs": [], "reasons": []}))
        self.assertIsNone(D.setup_gains_file({"pairs": [[True, 0]], "reasons": ["r"]}))
        self.assertEqual(D.setup_gains_file({"pairs": [[1, 0]], "reasons": ["r"]}), {"gain_bits_by_layer": [[1, 0]], "reasons": ["r"]})

    def test_files(self):
        st = moe_stats(CLEAN + [(2.0 ** 14, 1.0)], shared=CLEAN, meta={"hf_revision": "rev", "corpus_sha256": "c" * 64})
        st.layers[3] = {"kind": "E", "flashprove_layer": 1, "moe_index": 1,
                        "gains": {"latent": {"converter_e": 0}, "shared": {"converter_e": 0}}}
        for hook in ("moe.routed_a", "moe.shared_a"):
            st.accumulator(3, hook, "chat", mass=True).add_many([v for v, _ in CLEAN], "t", 0, [w for _, w in CLEAN])
        control = moe_stats(CLEAN)
        res = D.decide(st, control, {"median_kl": 0.01}, {"median_kl": 0.02})
        with tempfile.TemporaryDirectory() as d:
            files = D.write_outputs(res, st, d, control, {"median_kl": 0.01})
            out = Path(d)
            gains = json.loads((out / "gain_bits_by_layer.json").read_text())
            self.assertEqual(gains["pairs"], [[1, 0], [0, 0]])
            self.assertEqual(len(gains["reasons"]), 2)
            self.assertEqual(gains["moe_layers"], [0, 1])
            self.assertEqual(gains["gain_bits_by_layer"], [[1, 0], [0, 0]])
            self.assertTrue(gains["requires_remeasure"])
            self.assertEqual(gains["entries"][0]["source"], {"p": "override", "q": "converter"})
            setup = json.loads((out / "gains.json").read_text())  # the fork's run/setup.py --gains form, exactly
            self.assertEqual(set(setup), {"gain_bits_by_layer", "reasons"})
            self.assertEqual(setup["gain_bits_by_layer"], gains["pairs"])
            self.assertEqual(setup["reasons"], gains["reasons"])
            self.assertTrue(all(isinstance(x, int) and -24 <= x <= 24 for pair in setup["gain_bits_by_layer"] for x in pair))
            self.assertIn("gains.json", files)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["files"], files)
            for key in ("corpus_sha256", "hf_revision", "fork_commit", "tools", "hardware_record", "texts"):
                self.assertIn(key, manifest)
            verdict = (out / "verdict.md").read_text()
            for r in R.RANGES:
                self.assertIn(f"| {r.id} |", verdict)
            self.assertIn("| E2E |", verdict)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["rows"]["E2E"]["outcome"], "accept")
            self.assertEqual(summary["rows"]["E2"]["outcome"], "data")
            self.assertIn("1", summary["layers"])


class Plan(unittest.TestCase):
    def test_ultra_dry_plan(self):
        p = FW.plan(load("ultra"))
        self.assertEqual((p["blocks"], p["moe_layers"], p["mamba_layers"], p["attention_layers"]), (108, 48, 48, 12))
        self.assertEqual(p["flashprove_layers"], 60)
        self.assertEqual(sum(b["moe_index"] is not None for b in p["plan"]), 48)
        self.assertEqual(p["plan"][1]["hooks"], FW.KIND_HOOKS["E"])
        self.assertIn("written, not run", FW.format_plan(p))

    def test_nano_dry_plan(self):
        p = FW.plan(load("nano"))
        self.assertEqual((p["blocks"], p["moe_layers"], p["mamba_layers"]), (52, 23, 23))

    def test_cli(self):
        r = subprocess.run([sys.executable, "-m", "tools.calibrate", "plan", "configs/nemotron-3-ultra.json"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("blocks 108: Mamba 48, MoE 48, attention 12", r.stdout)
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / "tools/calibrate/__main__.py"), "run",
                                str(ROOT / "configs/nemotron-3-ultra.json"), "--dry"],
                               cwd=d, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("FlashProve layers 60", r.stdout)
            moe_stats(CLEAN).save(Path(d) / "a.json")
            moe_stats(CLEAN).save(Path(d) / "b.json")
            r = subprocess.run([sys.executable, "-m", "tools.calibrate", "merge", f"{d}/m.json", f"{d}/a.json", f"{d}/b.json"],
                               cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([sys.executable, "-m", "tools.calibrate", "decide", f"{d}/m.json", "--control",
                                f"{d}/a.json", "--out", f"{d}/out"], cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(d) / "out" / "verdict.md").exists())


if __name__ == "__main__":
    unittest.main()


from calibrate import parity as PA  # noqa: E402
import nemotron_params as NP  # noqa: E402  (tools/ is on sys.path above)


class Parity(unittest.TestCase):
    """The parts of the CPU parity harness that need no torch; its run needs the writer venv."""

    def test_toy_is_ultra_shaped(self):
        cfg = PA.toy_config()
        self.assertEqual(NP.pattern(cfg), "MEM*EME*M")      # each kind after each other kind
        s = NP.sizes(cfg)
        self.assertGreater(s["mamba_heads"] // s["mamba_groups"], 1)   # B and C shared by several heads
        self.assertGreater(s["top_k"], 1)
        self.assertTrue(s["latent"])                          # fc1/fc2_latent_proj present
        self.assertEqual(s["shared_experts"], 1)
        self.assertEqual(s["kv_heads"] * 2, s["attn_heads"])  # GQA
        self.assertEqual([b["kind"] for b in FW.block_plan(cfg)], list("MEM*EME*M"))

    def test_verdict(self):
        good = [{"block": 0, "kind": "Mamba", "rel": 2e-6}]
        lg = {"rel": 1e-6, "argmax_agree": 61, "positions": 61}
        self.assertEqual(PA.verdict(good, lg, 1e-4), (True, []))
        ok, why = PA.verdict([{"block": 3, "kind": "MoE", "rel": 2e-3}], lg | {"argmax_agree": 60}, 1e-4)
        self.assertFalse(ok)
        self.assertEqual(why, ["block 3 (MoE): 0.002 > 0.0001", "argmax: 60 of 61 positions agree"])
        ok, why = PA.verdict(good, lg | {"rel": float("nan")}, 1e-4)   # a NaN never passes
        self.assertFalse(ok)

    def test_report(self):
        blk = {"block": 0, "kind": "Mamba", "rel": 2e-6,
               "contribution": {"max_abs": 7e-7, "ref_max": 3.6, "rel": 2e-7}, "residual": {"max_abs": 7e-7, "ref_max": 5.2, "rel": 1.4e-7}}
        rep = {"transformers": "5.19.0", "torch": "2.13.0", "seed": 0, "lengths": [21, 40], "floor": True,
               "under_floor": 5, "steps": 1952, "tol": 1e-4, "blocks": [blk], "passed": True, "reasons": [],
               "logits": {"max_abs": 3.6e-6, "ref_max": 3.7, "rel": 9.8e-7, "argmax_agree": 61, "positions": 61}}
        text = PA.format_report(rep)
        self.assertIn("steps under 0.001: 5 of 1952", text)
        self.assertTrue(text.endswith("parity: PASSED (tolerance 0.0001, relative to each output's largest value)"))

    def test_missing_libraries(self):
        if PA._libs() is None:
            self.skipTest("torch, transformers and safetensors are installed here")
        import argparse
        a = argparse.Namespace(upstream="/nonexistent", seed=0, lengths="21", floor=False, tol=1e-4, keep=None, json=None)
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(PA.main(a), PA.MISSING_EXIT)
        self.assertTrue(out.getvalue().startswith("MISSING: "))


class ParityCounts(unittest.TestCase):
    def test_expected_counts(self):
        cfg = PA.toy_config()
        e = PA.expected_counts(NP.sizes(cfg), NP.pattern(cfg), [21, 40])
        self.assertEqual(e[(-1, "text.positions")], 2)
        self.assertEqual(e[(0, "mamba.step")], 61 * 8)
        self.assertEqual(e[(0, "mamba.B_subunit_share")], 61 * 2)
        self.assertEqual(e[(0, "mamba.g")], 61 * 64)
        self.assertEqual(e[(1, "moe.routed_a")], 61 * 3 * 32)
        self.assertEqual(e[(1, "moe.shared_a")], 61 * 48)
        self.assertNotIn((3, "moe.router_logit"), e)          # block 3 is attention
        self.assertEqual(len(e), 1 + 4 * 6 + 3 * 4)

    def test_count_problems(self):
        e = {(0, "mamba.step"): 10, (1, "moe.router_margin"): 5}
        self.assertEqual(PA.count_problems(e, {(0, "mamba.step"): (10, 10, 0), (1, "moe.router_margin"): (5, 5, 0)}), [])
        bad = PA.count_problems(e, {(0, "mamba.step"): (9, 10, 1)})
        self.assertEqual(bad, ["histogram mamba.step of block 0: sums to 9 (count 10), 10 values fed",
                               "histogram mamba.step of block 0: 1 non-finite values",
                               "histogram moe.router_margin of block 1: missing, 5 values expected"])
