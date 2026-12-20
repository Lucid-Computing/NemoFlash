"""Tests for tools/nemotron_source.py: RFC 0004's normaliser, the port of upstream's source writer, and the reader.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import nemotron_params  # noqa: E402
import nemotron_source as ns  # noqa: E402


def load(name):
    return json.loads((ROOT / "configs" / f"nemotron-3-{name}.json").read_text())


def text(path):
    return (ROOT / path).read_text()


ULTRA_TEXT = "texts/nemotron-ultra.model"
SUPER_TEXT = "tests/fixtures/upstream/nemotron.model"  # upstream examples/nemotron.model at the pin, unmodified


class Normaliser(unittest.TestCase):
    """RFC 0004 §2 and its test plan items 1 and 3."""

    def test_ultra_becomes_super_form(self):
        u = ns.normalized(load("ultra"))
        self.assertNotIn("layers_block_type", u)
        self.assertNotIn("mtp_layers_block_type", u)
        self.assertEqual(u["num_hidden_layers"], 108)
        self.assertEqual(u["hybrid_override_pattern"], nemotron_params.pattern(load("ultra")))
        self.assertEqual(u["mtp_hybrid_override_pattern"], "*E")

    def test_super_unchanged(self):
        s = load("super")
        self.assertIs(ns.normalized(s), s)

    def test_both_forms_of_super_agree(self):
        s = load("super")
        listed = {k: v for k, v in s.items() if k not in ("hybrid_override_pattern", "num_hidden_layers")}
        word = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}
        listed["layers_block_type"] = [word[x] for x in s["hybrid_override_pattern"]]
        self.assertEqual(ns.normalized(listed), s)
        self.assertEqual(ns.source_text(listed, 10), ns.source_text(s, 10))

    def test_renamed_words(self):
        c = {"model_type": "nemotron_h", "layers_block_type": ["linear_attention", "moe", "full_attention", "mlp"]}
        self.assertEqual(ns.normalized(c)["hybrid_override_pattern"], "ME*-")

    def test_disagreements_refused(self):
        u = load("ultra")
        for odd in ({"hybrid_override_pattern": "M" * 108}, {"num_hidden_layers": 107},
                    {"layers_block_type": u["layers_block_type"][:-1] + ["ssm"]},
                    {"mtp_layers_block_type": ["attention", "ssm"]}):
            with self.subTest(odd=list(odd)), self.assertRaises(ns.Misfit):
                ns.normalized(u | odd)

    def test_agreeing_forms_accepted(self):
        u = load("ultra")
        both = u | {"hybrid_override_pattern": nemotron_params.pattern(u), "num_hidden_layers": 108}
        self.assertEqual(ns.normalized(both)["num_hidden_layers"], 108)


class FixedWords(unittest.TestCase):
    """RFC 0004 §3 and test plan item 4: Ultra matches every word upstream fixes."""

    def test_ultra_passes(self):
        ns.check(ns.normalized(load("ultra")))

    def test_flipped_word_refused(self):
        u = ns.normalized(load("ultra"))
        for key, x in (("use_conv_bias", False), ("mlp_hidden_act", "silu"), ("n_group", 2), ("time_step_min", 0.0),
                       ("quantization_config", {"quant_method": "fp8"}), ("some_new_word", 1),
                       ("auto_map", {"AutoModelForCausalLM": "my_code.Model"}),
                       ("architectures", ["LlamaForCausalLM"])):
            with self.subTest(key=key), self.assertRaises(ns.Misfit):
                ns.check(u | {key: x})

    def test_idle_and_free_words_pass(self):
        u = ns.normalized(load("ultra"))
        ns.check(u | {"attention_dropout": 0.1, "use_cache": False, "rope_theta": 1, "mtp_anything": 3})


class Writer(unittest.TestCase):
    """RFC 0004 §7 and test plan item 2, by model rather than by byte (see the RFC's note)."""

    def test_ultra_text_is_the_spec_text(self):
        written = ns.parse(ns.source_text(load("ultra"), 10))
        self.assertEqual(ns.same(written, ns.parse(text(ULTRA_TEXT))), [])
        self.assertEqual(written["start_token"], 10)

    def test_super_text_is_upstreams_example(self):
        # The port, run on Super's config, gives upstream's hand-written example back, block for block.
        self.assertEqual(ns.same(ns.parse(ns.source_text(load("super"), 10)), ns.parse(text(SUPER_TEXT))), [])

    def test_raw_form(self):
        # Upstream's writer names blocks b1, b2, ... by first use and writes one layer a block.
        raw = ns.source_text(load("ultra"), 10)
        self.assertTrue(raw.startswith("model Source {\n  vocab = 131072\n"))
        self.assertIn("  norm = RMSNorm(eps = 1e-5)\n", raw)
        self.assertIn("  b1 = Mamba2(heads = 256, head_dim = 64, state = 128, conv = 4, groups = 8)\n", raw)
        self.assertIn("gain = 5, latent = 2048,", raw)
        self.assertIn("  layers = 1 * [[b1], [b2], ", raw)

    def test_start_token_left_out_when_unknown(self):
        self.assertNotIn("start_token", ns.source_text(load("ultra"), None))

    def test_numbers(self):
        self.assertEqual(ns.number(1e-05), "1e-5")
        self.assertEqual(ns.number(5.0), "5")
        self.assertEqual(ns.number(2.5), "2.5")
        self.assertEqual(ns.number(7), 7)

    def test_other_last_norm_refused(self):
        with self.assertRaises(ns.Misfit):
            ns.source_text(load("ultra") | {"norm_eps": 1e-6})


class Reader(unittest.TestCase):
    def test_blocks_and_layers(self):
        m = ns.parse(text(ULTRA_TEXT))
        self.assertEqual(ns.pattern(m), nemotron_params.pattern(load("ultra")))
        self.assertEqual(len(nemotron_params.flashprove_layers(ns.pattern(m))), 60)

    def test_words_round_trip(self):
        m = ns.parse(text(ULTRA_TEXT))
        c = ns.words(m)
        self.assertEqual(nemotron_params.count(c)["backbone_params"], 549_308_968_960)
        self.assertEqual(ns.same(ns.parse(ns.source_text(c, 10)), m), [])

    def test_words_match_the_pinned_config(self):
        c, u = ns.words(ns.parse(text(ULTRA_TEXT))), ns.normalized(load("ultra"))
        for key in ns.READS.split():
            if key in ("expand", "norm_eps", "intermediate_size"):
                continue  # not written by the text: expand is 2 for every NemotronH, and Ultra has no dense MLP block
            with self.subTest(key=key):
                self.assertEqual(c[key], u[key])

    def test_refusals(self):
        for odd in ("model X { private d_model <= 1024\n layers = [] }",
                    "model X { mixer = a | b\n layers = [] }",
                    "model X { vocab = 1 }",
                    "model X { numerics = bf16\n layers = [] }",
                    "model X { layers = [3] }",
                    "model X { a = 1\n a = 2\n layers = [] }"):
            with self.subTest(odd=odd), self.assertRaises(ns.Misfit):
                ns.parse(odd)

    def test_two_kinds_of_one_block_refused_by_words(self):
        two = text(ULTRA_TEXT).replace("layers = ", "m2 = Mamba2(heads = 128, head_dim = 64, state = 128, conv = 4, groups = 8)\n  layers = [m2] + ")
        with self.assertRaises(ns.Misfit):
            ns.words(ns.parse(two))

    def test_cli(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self._cli()

    def _cli(self):
        self.assertEqual(ns.main(["same", str(ROOT / ULTRA_TEXT), str(ROOT / ULTRA_TEXT)]), 0)
        self.assertEqual(ns.main(["same", str(ROOT / ULTRA_TEXT), str(ROOT / SUPER_TEXT)]), 1)


if __name__ == "__main__":
    unittest.main()
