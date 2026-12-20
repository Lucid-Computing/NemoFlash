"""The mini-Ultra toy family (RFC 0014, rung 4) and the proposed UltraWide bounds (fork/ultrawide-limits.json).

Each toy must parse as a source, keep Ultra's Mamba-2 and shared widths, and be refused by upstream's bf16
hybrid shape exactly on the bounds it is meant to exercise, and on no other. Under UltraWide it must pass.

Run: python3 -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import nemotron_params as np_  # noqa: E402
import nemotron_source as ns  # noqa: E402

LIMITS = json.loads((ROOT / "configs" / "flashprove-limits.json").read_text())
OVERLAY = json.loads((ROOT / "fork" / "ultrawide-limits.json").read_text())
TOYS = {  # name: (d_model, FlashProve layers, experts, top_k, expert hidden)
    "mu-2": (256, 2, 32, 4, 640),
    "mu-3": (512, 3, 32, 6, 1280),
    "mu-7": (1024, 7, 64, 22, 1280),
    "mu-60": (256, 60, 32, 4, 640),
    "mu-wide": (8192, 2, 32, 4, 5120),
}
# B2, B3 and B4 (docs/SPEC.md §5.2): every toy keeps Ultra's Mamba-2 and shared widths.
WIDTHS = {
    ("mamba_heads", "python"), ("mamba_heads", "lean"),
    ("mamba_d_inner", "python"), ("mamba_d_inner", "lean"),
    ("mamba_heads_per_group", "python"), ("mamba_heads_per_group", "kernel"), ("mamba_heads_per_group", "lean-check"),
    ("shared_hidden", "python"), ("shared_hidden", "lean"),
}
DEPTH = {("flashprove_layers", "python")}  # B1
TABLE = {("experts_x_max_hidden_latent", "python"), ("experts_over_8_x_expert_hidden", "lean-check")}  # B5


def report(name):
    m = ns.parse((ROOT / "texts" / "mini-ultra" / f"{name}.model").read_text())
    return m, np_.count(ns.words(m))


def over(r, limits):
    return {(v["key"], v["level"]) for v in np_.check_limits(r, limits) if not v["ok"]}


def ultra():
    return np_.count(json.loads((ROOT / "configs" / "nemotron-3-ultra.json").read_text()))


class Toys(unittest.TestCase):
    def test_family_is_complete(self):
        self.assertEqual(sorted(p.stem for p in (ROOT / "texts" / "mini-ultra").glob("*.model")), sorted(TOYS))

    def test_sizes(self):
        for name, (d, layers, experts, top_k, hidden) in TOYS.items():
            with self.subTest(name):
                _, r = report(name)
                s = r["sizes"]
                self.assertEqual((s["d_model"], r["flashprove_layers"], s["experts"], s["top_k"], s["expert_hidden"]),
                                 (d, layers, experts, top_k, hidden))
                # The widths under test are Ultra's in every member (RFC 0014: they do not depend on d_model).
                u = ultra()["sizes"]
                for key in ("mamba_heads", "mamba_groups", "mamba_d_inner", "mamba_heads_per_group", "mamba_norm_group_width",
                            "latent", "shared_hidden", "attn_heads", "kv_heads", "head_dim", "ssm_state", "conv_kernel"):
                    self.assertEqual(s[key], u[key], key)

    def test_kinds(self):
        # Every member has all three of Ultra's block kinds, and its pattern is a run of Ultra's own.
        u = ultra()["pattern"]
        for name in TOYS:
            with self.subTest(name):
                m, r = report(name)
                self.assertEqual({b["is"] for b in m["layers"]}, {"Mamba2", "Attention", "MoE"})
        self.assertEqual(report("mu-60")[1]["pattern"], u)
        self.assertTrue(u.startswith(report("mu-7")[1]["pattern"]))
        self.assertEqual(set(np_.flashprove_layers(report("mu-7")[1]["pattern"])), {"ME", "M", "*E"})

    def test_upstream_refuses_exactly_the_intended_bounds(self):
        for name in TOYS:
            with self.subTest(name):
                want = WIDTHS | (DEPTH if name == "mu-60" else set())
                self.assertEqual(over(report(name)[1], LIMITS), want)

    def test_ultrawide_admits_every_toy(self):
        wide = np_.with_overlay(LIMITS, OVERLAY)
        for name in TOYS:
            with self.subTest(name):
                self.assertEqual(over(report(name)[1], wide), set())

    def test_no_toy_reaches_b5(self):
        # A known gap: B5 needs Ultra's 512 experts of hidden 5120, which no member has. RFC 0014 records it.
        for name in TOYS:
            self.assertFalse(over(report(name)[1], LIMITS) & TABLE, name)


class Overlay(unittest.TestCase):
    def test_ultra_fits_ultrawide_exactly_where_proposed(self):
        self.assertEqual(over(ultra(), np_.with_overlay(LIMITS, OVERLAY)), set())
        # Every bound Ultra breaks upstream is one the overlay changes, and the overlay changes nothing else.
        changed = {(c["key"], c["level"]) for c in OVERLAY["changes"]}
        self.assertEqual(over(ultra(), LIMITS), changed)

    def test_super_still_fits(self):
        s = np_.count(json.loads((ROOT / "configs" / "nemotron-3-super.json").read_text()))
        self.assertEqual(over(s, np_.with_overlay(LIMITS, OVERLAY)), set())

    def test_overlay_names_one_entry_each(self):
        with self.assertRaises(ValueError):
            np_.with_overlay(LIMITS, {"changes": [{"key": "no_such_key", "level": "python", "where": "x"}]})

    def test_overlay_leaves_the_table_unchanged(self):
        before = json.dumps(LIMITS, sort_keys=True)
        np_.with_overlay(LIMITS, OVERLAY)
        self.assertEqual(json.dumps(LIMITS, sort_keys=True), before)

    def test_proposed_bounds_stay_under_lean_limits(self):
        # RFC 0005 §1: not beyond 256 heads, which would break the d_inner <= 2^14 the theorems need;
        # RFC 0007: depth 64 is within Lean's 96.
        wide = {(lim["key"], lim["level"]): lim for lim in np_.with_overlay(LIMITS, OVERLAY)["limits"]}
        self.assertEqual(wide[("mamba_d_inner", "lean")]["max"], 2**14)
        self.assertLessEqual(wide[("flashprove_layers", "python")]["max"], wide[("flashprove_layers", "lean")]["max"])


if __name__ == "__main__":
    unittest.main()
