"""RFC 0010's texts for the fork: examples/ultra-bf16.{model,constraints,par} and ultra-bf16-8K.par.

texts/ultra-bf16/ holds copies of the four texts as the fork's series for RFC 0010 adds them. The fork repository
doesn't exist yet and fork/patches/ is written only by `tools/fork.py export`, so the copies are what this
repository can test; once the series is in fork/patches/, the copies must equal what its patches add, as
texts/nemotron-ultra.model is held to its patch (tests/test_fork.py).

These tests read the texts; they run nothing of FlashProve. `./fp lower`, `./fp check` and the planner have
not met them ("written, not run").

Run: python3 -m unittest discover -s tests -v
"""
import json
import re
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import nemotron_params as np_  # noqa: E402
import nemotron_source as ns  # noqa: E402

TEXTS = ROOT / "texts" / "ultra-bf16"
NAMES = ("ultra-bf16.model", "ultra-bf16.constraints", "ultra-bf16.par", "ultra-bf16-8K.par")
CONFIG = json.loads((ROOT / "configs" / "nemotron-3-ultra.json").read_text())
SOURCE = ns.parse((ROOT / "texts" / "nemotron-ultra.model").read_text())
KEY = re.compile(r'Key\((?:name = "([\w-]+)", )?length = (\d+), slots = (\d+)\)')


def text(name):
    return (TEXTS / name).read_text()


def eps_bits(eps, width):
    """spec/MODELS.md §6: "In bf16 eps becomes the first 24 bits of 2^64 d_model eps" (upstream statement/sources.py:279-280)."""
    n = int(Fraction(str(eps)) * width * 2**64)
    low = max(n.bit_length() - 24, 0)
    return n >> low << low


def keys(name):
    return [(n, int(length), int(slots)) for n, length, slots in KEY.findall(text(name))]


class Layers(unittest.TestCase):
    def setUp(self):
        self.model, self.layers = ns.layer_list(text("ultra-bf16.model"))

    def test_sixty_layers(self):
        self.assertEqual(len(self.layers), 60)

    def test_kinds_are_ultras_grouping(self):
        # The same grouping as tools/nemotron_params.py gives the pinned config: 12 *E, 12 M, 36 ME, in order.
        want = np_.flashprove_layers(np_.pattern(CONFIG))
        self.assertEqual(ns.layer_kinds(self.layers), want)
        self.assertEqual({k: want.count(k) for k in set(want)}, {"*E": 12, "M": 12, "ME": 36})

    def test_blocks_are_the_sources(self):
        # Written out, the 60 layers are the 108 blocks of texts/nemotron-ultra.model, in order.
        self.assertEqual("".join(ns.layer_kinds(self.layers)), ns.pattern(SOURCE))
        self.assertEqual(len([b for layer in self.layers for b in layer]), 108)

    def test_no_mixer_shares_a_layer(self):
        # A layer is one mixer and at most one half; a Mamba2 ahead of attention is a layer alone.
        for i, layer in enumerate(self.layers):
            kinds = [b["is"] for b in layer]
            self.assertIn(kinds, (["Mamba2"], ["Mamba2", "MoE"], ["Attention", "MoE"]), i)

    def test_the_line_is_written_as_rfc_0010_drafts_it(self):
        line = re.search(r"layers = (.*?)\n}", text("ultra-bf16.model"), re.S)[1]
        self.assertEqual(" ".join(line.split()), "4 * [[m, e], [m, e], [m, e], [m], [a, e], [m, e], [m, e], [m], [a, e], "
                         "[m, e], [m, e], [m, e], [m], [a, e]] + 4 * [[m, e]]")

    def test_splices_as_upstream_lists_do(self):
        # spec/LANGUAGES.md, "Lists": 2 * [7, 8] + [9] is [7, 8, 7, 8, 9]; [1, 2 * [0]] is [1, 0, 0].
        _, layers = ns.layer_list("model T { a = Attention(heads = 8) e = MoE(experts = 32)\n"
                                  "  layers = [[a, e], 2 * [[a]]] + 2 * [[a, e]] + [e] }")
        self.assertEqual(ns.layer_kinds(layers), ["*E", "*", "*", "*E", "*E", "E"])


class Sizes(unittest.TestCase):
    """The public sizes are the source's, and the fixed numerics are hidden-bf16's (RFC 0010 §2)."""

    def setUp(self):
        self.model, layers = ns.layer_list(text("ultra-bf16.model"))
        self.blocks = {b["is"]: b for layer in layers for b in layer}
        self.source = {b["is"]: b for b in SOURCE["layers"]}

    def test_model_fields(self):
        m = self.model
        self.assertEqual((m["numerics"], m["vocab"], m["d_model"], m["context"], m["softmax"]),
                         ("bf16", SOURCE["vocab"], SOURCE["d_model"], 8192, "exact_scores"))
        self.assertNotIn("used_tokens", m)  # all, the default: the vocab is a power of two
        self.assertEqual(m["vocab"] & (m["vocab"] - 1), 0)

    def test_eps(self):
        # Upstream's own value for Maverick checks the rule: examples/maverick-bf16.model:11.
        self.assertEqual(eps_bits(1e-5, 5120), 944473272714526720)
        self.assertEqual(self.model["norm"]["eps"], eps_bits(SOURCE["norm"]["eps"], SOURCE["d_model"]))
        self.assertEqual(self.model["norm"]["eps"], 1511157236343242752)

    def test_blocks_keep_the_sources_sizes(self):
        for kind, keys_ in (("Mamba2", ("heads", "head_dim", "state", "conv", "groups")),
                            ("Attention", ("heads", "kv_heads", "head_dim", "pos")),
                            ("MoE", ("experts", "top_k", "selection_bias", "normalize", "latent"))):
            for key in keys_:
                self.assertEqual(self.blocks[kind][key], self.source[kind][key], (kind, key))
        for half in ("expert", "shared"):
            self.assertEqual(self.blocks["MoE"][half]["hidden"], self.source["MoE"][half]["hidden"], half)

    def test_bf16_words(self):
        m, e = self.blocks["Mamba2"], self.blocks["MoE"]
        self.assertEqual((m["bc_bits"], m["dt_clamp"], m["decay_cutoff"], m["gate_grid_bits"]), (14, [-40, 32768], 24, 29))
        self.assertEqual(m["norm"]["eps"], "private")
        self.assertEqual((e["gain"], e["shared_gain"]), ("private", "private"))  # spec/TAKEN.md:42, private in place
        self.assertEqual((e["router"], e["weight"], e["input_gains"]), ("sigmoid_lut", "on_output", "separate"))
        for half in ("expert", "shared"):
            self.assertEqual(e[half]["act"], {"is": "relu2", "min_step_bits": 20, "clamp_bits": 15})


class Parameters(unittest.TestCase):
    def test_one_key_at_1k(self):
        self.assertEqual(keys("ultra-bf16.par"), [("", 1024, 112)])

    def test_length_keys(self):
        self.assertEqual(keys("ultra-bf16-8K.par"), [("to1K", 1024, 112), ("to2K", 2048, 56), ("to4K", 4096, 24), ("to8K", 8192, 8)])

    def test_slots_are_whole_cards(self):
        # spec/TAKEN.md:13: slots % 8 up to 8K; on eight cards that is 14, 7, 3 and 1 a card (RFC 0009 §2).
        for name in ("ultra-bf16.par", "ultra-bf16-8K.par"):
            for _, length, slots in keys(name):
                self.assertEqual(slots % 8, 0, (name, length))
        self.assertEqual([s // 8 for _, _, s in keys("ultra-bf16-8K.par")], [14, 7, 3, 1])

    def test_protocol(self):
        for name in ("ultra-bf16.par", "ultra-bf16-8K.par"):
            t = text(name)
            self.assertIn("Commitment(field = prime128_binary128, code = reed_solomon, hash = blake2b, security = 128, proofs = 17000)", t)
            self.assertIn("work = 23", t)
            self.assertIn("batching = whole", t)
            self.assertNotIn("circuit", t.split("protocol", 1)[1])  # left to the planner until planned
            self.assertNotIn("matrices", t.split("protocol", 1)[1])


class Constraints(unittest.TestCase):
    def test_start_token_is_the_sources(self):
        self.assertEqual(re.search(r"start_token = (\d+)", text("ultra-bf16.constraints"))[1], str(SOURCE["start_token"]))

    def test_names_the_model(self):
        self.assertIn("constraints Rules for UltraBf16 {", text("ultra-bf16.constraints"))
        self.assertIn("model UltraBf16 {", text("ultra-bf16.model"))


class Copies(unittest.TestCase):
    def test_ascii_and_credit(self):
        for name in NAMES:
            t = text(name)
            self.assertTrue(all(c == "\n" or " " <= c <= "~" for c in t), name)  # upstream's files: printable ASCII and line feeds
            self.assertIn("Written for NemoFlash (NEMOFLASH.md, RFC 0010)", t, name)
        self.assertIn("OpenMDW-1.1", text("ultra-bf16.model"))

    def test_equal_to_the_queue(self):
        added = {}
        for patch in sorted((ROOT / "fork" / "patches").glob("*.patch")):
            for name, body in re.findall(r"\n\+\+\+ b/examples/(ultra-bf16[\w.-]*)\n@@[^\n]*\n(.*?)(?=\ndiff --git|\n-- \n|\Z)", patch.read_text(), re.S):
                added[name] = "\n".join(line[1:] for line in body.splitlines() if line.startswith("+")) + "\n"
        if not added:
            self.skipTest("RFC 0010's series is not in fork/patches yet")
        self.assertEqual(sorted(added), sorted(NAMES))
        for name in NAMES:
            self.assertEqual(added[name], text(name), name)


if __name__ == "__main__":
    unittest.main()
