"""Tests for tools/m1.py, the M1 texts check (RFC 0010 §1, RFC 0014 rungs 3 and 4).

Upstream's ./fp is not run here: a fake tree judges texts by the pin's and the fork's bounds,
worded as upstream words its refusals (the lines below are verbatim from a run of tools/m1.py
all on the pin and the queue, 2026-12-21). The run itself needs a tree, numpy and an
unprivileged account; RFC 0010's implementation status records it.
"""
import io
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import m1  # noqa: E402

SEEN = {  # last lines of ./fp check, verbatim
    "NO: MoE.shared.hidden = 10240 isn't offered in bf16; offered: 128 to 8192, step 128": ("B4", 10240, 8192),
    "NO: Mamba2.heads = 256 isn't offered in bf16; offered: 8 to 248, step 8": ("B2", 256, 248),
    "NO: Mamba2.groups = 8 isn't offered beside heads = 248; offered: 2 to 16 heads a group, step 2": ("B3", 248, 16),
    "NO: MoE.experts = 512 isn't offered beside hidden or latent = 5120; offered: up to 384": ("B5", 512, 384),
    "NO: layers: a depth = 60 isn't offered beside Mamba2 or latent; offered: up to 48": ("B1", 60, 48),
    "NO: Key.slots = 112 isn't offered beside length = 1024 and these sizes; offered: up to 80, for the cards' memory": ("room", 112, 80),
    "NO: Key.slots = 8 isn't offered beside length = 8192 and these sizes; offered: up to 0, for the cards' memory": ("room", 8, 0),
    "NO: Mamba2.heads = 264 isn't offered in bf16; offered: 8 to 256, step 8": ("B2", 264, 256),
    "NO: MoE.experts = 896 isn't offered beside hidden or latent = 5120; offered: up to 800": ("B5", 896, 800),
}

# A model in ./fp lower's canonical form, as the fork wrote Ultra's (blocks inlined, one layers line).
LAYERS = ("[b1, b2], [b1, b2], [b1, b2], [b1], [b3, b2], [b1, b2], [b1, b2], [b1], [b3, b2], [b1, b2], [b1, b2], "
          "[b1, b2], [b1], [b3, b2]")
ULTRA_LOWERED = f"""model M {{
  numerics = bf16
  vocab = 131072
  d_model = 8192
  context = 8192
  softmax = exact_scores
  norm = RMSNorm(eps = 1511157236343242752)
  b1 = Mamba2(heads = 256, groups = 8, head_dim = 64, state = 128, conv = 4, bc_bits = 14, dt_clamp = [-40, 32768], decay_cutoff = 24, gate_grid_bits = 29, norm = RMSNorm(eps = private))
  b2 = MoE(experts = 512, top_k = 22, router = sigmoid_lut, selection_bias, normalize = chosen, weight = on_output, latent = 2048, gain = private, shared_gain = private, input_gains = separate, expert = MLP(hidden = 5120, act = relu2(min_step_bits = 20, clamp_bits = 15)), shared = MLP(hidden = 10240, act = relu2(min_step_bits = 20, clamp_bits = 15)))
  b3 = Attention(heads = 64, kv_heads = 2, head_dim = 128, pos = none)
  layers = [{", ".join([LAYERS] * 4)}, [b1, b2], [b1, b2], [b1, b2], [b1, b2]]
}}
"""
PAR = (ROOT / "texts" / "ultra-bf16" / "ultra-bf16-8K.par").read_text()


def sizes(model: str) -> dict:
    _, _, items = m1.layer_items(model)
    return {"depth": len(items), "heads": m1._get(m1.HEADS, model), "groups": m1._get(m1.GROUPS, model),
            "shared": m1._get(m1.SHARED, model), "experts": m1._get(m1.EXPERTS, model),
            "hidden": m1._get(m1.HIDDEN, model), "latent": m1._get(m1.LATENT, model)}


class FakeTree:
    """./fp check by the pin's bounds (or the fork's), worded as upstream words them; slots offered by length."""

    def __init__(self, wide=False, offered=None):
        self.wide = wide
        self.offered = offered or {1024: 80, 2048: 32, 4096: 8, 8192: 0}
        self.calls = 0

    def fp(self, cmd, model, *rest, card=None):
        assert cmd == "check"
        self.calls += 1
        s = sizes(Path(model).read_text())
        lim = dict(shared=16384, heads=256, per=32, depth=64, table=4194304) if self.wide else \
            dict(shared=8192, heads=248, per=16, depth=48, table=2097152)
        if s["shared"] > lim["shared"]:
            return 1, f"NO: MoE.shared.hidden = {s['shared']} isn't offered in bf16; offered: 128 to {lim['shared']}, step 128"
        if s["heads"] > lim["heads"]:
            return 1, f"NO: Mamba2.heads = {s['heads']} isn't offered in bf16; offered: 8 to {lim['heads']}, step 8"
        if s["heads"] // s["groups"] > lim["per"]:
            return 1, (f"NO: Mamba2.groups = {s['groups']} isn't offered beside heads = {s['heads']}; "
                       f"offered: 2 to {lim['per']} heads a group, step 2")
        width = max(s["hidden"], s["latent"])
        if s["experts"] * width > lim["table"]:
            return 1, (f"NO: MoE.experts = {s['experts']} isn't offered beside hidden or latent = {width}; "
                       f"offered: up to {lim['table'] // width // 32 * 32}")
        if s["depth"] > lim["depth"]:
            return 1, f"NO: layers: a depth = {s['depth']} isn't offered beside Mamba2 or latent; offered: up to {lim['depth']}"
        if rest:
            par = Path(rest[1]).read_text()
            for length, slots in re.findall(r"length = (\d+), slots = (\d+)", par):
                if int(slots) > self.offered[int(length)]:
                    return 1, (f"NO: Key.slots = {slots} isn't offered beside length = {length} and these sizes; "
                               f"offered: up to {self.offered[int(length)]}, for the cards' memory")
        return 0, "yes"


class Classify(unittest.TestCase):
    def test_every_seen_refusal(self):
        for line, (bound, value, most) in SEEN.items():
            with self.subTest(line):
                r = m1.classify(line)
                self.assertEqual((r.bound, r.value, r.max), (bound, value, most))
        self.assertEqual(m1.classify(next(x for x in SEEN if "length = 8192" in x)).fields, {"length": 8192})
        self.assertIsNone(m1.classify("yes"))
        self.assertIsNone(m1.classify("NO: a block is for UltraBf16, and the model is M"))
        self.assertIsNone(m1.classify("NO: Key.slots takes pos, not 0"))

    def test_bound_of_key_covers_the_overlay(self):
        for c in m1.OVERLAY["changes"]:
            self.assertIn(c["key"], m1.BOUND_OF_KEY, c["key"])


class Shrink(unittest.TestCase):
    def test_each_bound_moves_one_size(self):
        base = sizes(ULTRA_LOWERED)
        self.assertEqual(base, {"depth": 60, "heads": 256, "groups": 8, "shared": 10240, "experts": 512,
                                "hidden": 5120, "latent": 2048})
        for line, (bound, _, _) in SEEN.items():
            if bound == "room" or "= 264" in line or "= 896" in line:
                continue
            with self.subTest(bound):
                after = sizes(m1.shrink(ULTRA_LOWERED, m1.classify(line)))
                moved = {k for k in base if after[k] != base[k]}
                want = {"B1": {"depth"}, "B2": {"heads"}, "B3": {"heads"}, "B4": {"shared"}, "B5": {"experts"}}[bound]
                self.assertEqual(moved, want)
        self.assertEqual(sizes(m1.shrink(ULTRA_LOWERED, m1.classify(
            "NO: Mamba2.groups = 8 isn't offered beside heads = 248; offered: 2 to 16 heads a group, step 2")))["heads"], 128)

    def test_experts_allowed(self):
        self.assertEqual(m1.experts_allowed(5120, 2048, m1.LIMITS), 384)  # 2^21 / 5120 = 409.6, a multiple of 128
        wide = m1.np_.with_overlay(m1.LIMITS, m1.OVERLAY)
        self.assertEqual(m1.experts_allowed(5120, 2048, wide), 768)  # 2^22 / 5120 = 819.2; 800 is not 32, 64 or 128k
        self.assertEqual(m1.experts_allowed(640, 2048, m1.LIMITS), 1024)

    def test_slots_and_name(self):
        par = m1.set_slots(PAR, 4096, 8)
        self.assertIn("length = 4096, slots = 8)", par)
        self.assertIn("length = 8192, slots = 8)", par)
        with self.assertRaises(ValueError):
            m1.set_slots(PAR, 512, 1)
        self.assertTrue(m1.renamed(ULTRA_LOWERED, "UltraBf16").startswith("model UltraBf16 {"))


class Predict(unittest.TestCase):
    def test_ultra_and_toys(self):
        self.assertEqual(m1.predicted(m1.ULTRA_SOURCE), {"B1", "B2", "B3", "B4", "B5"})
        wide = m1.np_.with_overlay(m1.LIMITS, m1.OVERLAY)
        self.assertEqual(m1.predicted(m1.ULTRA_SOURCE, wide), set())
        for toy in m1.TOYS:
            with self.subTest(toy.stem):
                self.assertEqual(m1.predicted(toy), {"B2", "B3", "B4"} | ({"B1"} if toy.stem == "mu-60" else set()))
                self.assertEqual(m1.predicted(toy, wide), set())


class Peel(unittest.TestCase):
    def test_ultra_1k_on_the_pin(self):
        with tempfile.TemporaryDirectory() as d:
            par = (ROOT / "texts" / "ultra-bf16" / "ultra-bf16.par").read_text()
            log = m1.peel(FakeTree(), ULTRA_LOWERED, Path(d), Path("cons"), par)
        self.assertEqual(m1.bounds_met(log), ["B4", "B2", "B3", "B5", "B1", "room"])
        self.assertEqual(log[-1][1:3], (0, "yes"))

    def test_ultra_8k_stops_at_a_length_with_no_slot(self):
        with tempfile.TemporaryDirectory() as d:
            log = m1.peel(FakeTree(), ULTRA_LOWERED, Path(d), Path("cons"), PAR)
        self.assertEqual(m1.bounds_met(log), ["B4", "B2", "B3", "B5", "B1", "room", "room", "room", "room"])
        last = log[-1][3]
        self.assertEqual((last.bound, last.max, last.fields["length"]), ("room", 0, 8192))

    def test_fork_takes_ultra(self):
        with tempfile.TemporaryDirectory() as d:
            log = m1.peel(FakeTree(wide=True, offered={1024: 112, 2048: 56, 4096: 24, 8192: 8}), ULTRA_LOWERED,
                          Path(d), Path("cons"), PAR)
        self.assertEqual(log, [("step 0", 0, "yes", None)])

    def test_stops_on_an_unmapped_refusal(self):
        class Odd(FakeTree):
            def fp(self, *a, **k):
                return 1, "NO: something new"
        with tempfile.TemporaryDirectory() as d:
            log = m1.peel(Odd(), ULTRA_LOWERED, Path(d))
        self.assertEqual(len(log), 1)
        self.assertIsNone(log[0][3])


class Edges(unittest.TestCase):
    def test_edges_pass_and_fail_where_the_overlay_says(self):
        fork = FakeTree(wide=True)
        with tempfile.TemporaryDirectory() as d:
            for name, model, should in m1.edge_models(m1.renamed(ULTRA_LOWERED, "UltraBf16")):
                with self.subTest(name):
                    path = Path(d) / "m.model"
                    path.write_text(model)
                    code, last = fork.fp("check", path)
                    self.assertEqual(code == 0, should, last)
                    if not should:
                        self.assertEqual(m1.classify(last).bound, name.split()[0])
                    if name.startswith("B1"):
                        self.assertEqual(sizes(model)["depth"], int(name.split()[-1]))
        names = [n for n, _, _ in m1.edge_models(ULTRA_LOWERED)]
        self.assertEqual(names, ["B1 depth 64", "B1 depth 65", "B2 heads 256", "B2 heads 264", "B3 32 a group",
                                 "B3 34 a group", "B4 shared 16384", "B4 shared 16512", "B5 experts 768", "B5 experts 896"])


class Preflight(unittest.TestCase):
    def test_refuses_root(self):
        with mock.patch.object(m1.os, "geteuid", return_value=0, create=True):
            with self.assertRaises(m1.Unusable):
                m1.preflight()

    def test_main_exit_3_for_a_wrong_tree(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(m1, "preflight"), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(m1.main(["all", "--fork", d, "--pin", d, "--out", d]), 3)
        self.assertIn("is not a FlashProve tree", out.getvalue())

    def test_predict_needs_no_upstream(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(m1.main(["predict"]), 0)
        self.assertIn("texts/nemotron-ultra.model: B1, B2, B3, B4, B5", out.getvalue())


if __name__ == "__main__":
    unittest.main()
