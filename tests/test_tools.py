"""Tests for tools/: the parameter model, the HBM estimate and the docs linter.

Run: python3 -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_docs  # noqa: E402
import hbm_estimate  # noqa: E402
import nemotron_params  # noqa: E402


def load(name):
    return json.loads((ROOT / "configs" / f"nemotron-3-{name}.json").read_text())


class ParamModel(unittest.TestCase):
    """The model must reproduce Hugging Face's stored totals exactly (metadata total_parameters)."""

    def test_ultra_matches_hf_total(self):
        r = nemotron_params.count(load("ultra"))
        self.assertEqual(r["stored_params_hf"], 560_524_578_816)  # model.safetensors.index.json metadata
        self.assertEqual(r["backbone_params"], 549_308_968_960)
        self.assertEqual(r["router_bias_fp32"], 49 * 512)  # 48 backbone MoE layers + 1 MTP MoE

    def test_super_matches_hf_total(self):
        r = nemotron_params.count(load("super"))
        self.assertEqual(r["stored_params_hf"], 123_611_012_096)
        self.assertEqual(r["mtp_params"], 2_942_324_736)  # = size of the Super MTPv2 repository

    def test_patterns(self):
        u, s = nemotron_params.count(load("ultra")), nemotron_params.count(load("super"))
        self.assertEqual(u["blocks"], {"M": 48, "E": 48, "*": 12, "-": 0, "total": 108})
        self.assertEqual(s["blocks"], {"M": 40, "E": 40, "*": 8, "-": 0, "total": 88})
        self.assertEqual(u["mtp_pattern"], "*E")

    def test_flashprove_layers(self):
        # Upstream: Super's 88 blocks fill exactly 48 layers of the bf16 hybrid shape
        # (functions/hybrid/FUNCTION.md:3). Two mixers can't share a layer (spec/MIXED.md §1).
        self.assertEqual(nemotron_params.count(load("super"))["flashprove_layers"], 48)
        self.assertEqual(nemotron_params.count(load("ultra"))["flashprove_layers"], 60)
        self.assertEqual(nemotron_params.flashprove_layers("M*EME"), ["M", "*E", "ME"])
        self.assertEqual(nemotron_params.flashprove_layers("EME"), ["E", "ME"])

    def test_limits_super_fits_ultra_does_not(self):
        limits = json.loads((ROOT / "configs" / "flashprove-limits.json").read_text())
        sup = nemotron_params.check_limits(nemotron_params.count(load("super")), limits)
        self.assertTrue(all(v["ok"] for v in sup), [v for v in sup if not v["ok"]])
        ult = nemotron_params.check_limits(nemotron_params.count(load("ultra")), limits)
        over = sorted({(v["key"], v["level"]) for v in ult if not v["ok"]})
        self.assertEqual(over, [
            ("experts_x_max_hidden_latent", "python"),
            ("flashprove_layers", "python"),
            ("mamba_heads", "lean"),
            ("mamba_heads", "python"),
            ("mamba_heads_per_group", "lean"),
            ("mamba_heads_per_group", "python"),
            ("shared_hidden", "lean"),
        ])

    def test_both_config_forms(self):
        cfg = load("super")
        letters = {"M": "mamba", "E": "moe", "*": "attention"}
        alt = {k: v for k, v in cfg.items() if k != "hybrid_override_pattern"}
        alt["layers_block_type"] = [letters[c] for c in cfg["hybrid_override_pattern"]]
        self.assertEqual(nemotron_params.count(alt)["parts"], nemotron_params.count(cfg)["parts"])


class HbmEstimate(unittest.TestCase):
    def test_reproduces_upstream_listed_slots(self):
        # hidden-bf16's listed keys: 104/48/16/8 requests at 1K/2K/4K/8K on 8 H100s
        # (examples/hidden-bf16*.par) = 13/6/2/1 slots per card.
        c = hbm_estimate.CLASS_BOUNDS
        got = [hbm_estimate.most_slots(c, n, hbm_estimate.ROOM_H100) for n in hbm_estimate.LENGTHS]
        self.assertEqual(got, [13, 6, 2, 1])

    def test_ultra_on_h100_has_no_8k_slot(self):
        c = hbm_estimate.frame_from_config(load("ultra"))
        got = [hbm_estimate.most_slots(c, n, hbm_estimate.ROOM_H100) for n in hbm_estimate.LENGTHS]
        self.assertEqual(got, [7, 3, 1, 0])

    def test_ultra_on_h200(self):
        c = hbm_estimate.frame_from_config(load("ultra"))
        room = hbm_estimate.ROOM_H100 * 141 / 80
        got = [hbm_estimate.most_slots(c, n, room) for n in hbm_estimate.LENGTHS]
        self.assertEqual(got, [15, 7, 3, 1])


class DocsLinter(unittest.TestCase):
    def test_repository_is_clean(self):
        errors = []
        rfcs = check_docs.check_rfcs(ROOT, errors)
        check_docs.check_index(ROOT, rfcs, errors)
        check_docs.check_links(ROOT, errors)
        self.assertEqual(errors, [])

    def test_detects_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rfcs").mkdir()
            (root / "rfcs" / "0001-a.md").write_text(
                "---\nrfc: 0001\ntitle: A\nstatus: wip\nauthors: [x]\ncreated: 2026-01-01\nupdated: 2026-01-01\n"
                "depends-on: [0009]\nmilestone: M0\nupstream-pin: x\n---\n\n# RFC 0001: A\n[gone](missing.md)\n")
            (root / "rfcs" / "README.md").write_text("| RFC | Title | Status |\n|---|---|---|\n")
            errors = []
            rfcs = check_docs.check_rfcs(root, errors)
            check_docs.check_index(root, rfcs, errors)
            check_docs.check_links(root, errors)
            text = "\n".join(errors)
            self.assertIn("status 'wip'", text)
            self.assertIn("unknown RFC 0009", text)
            self.assertIn("listed 0 times", text)
            self.assertIn("broken link missing.md", text)


class Cli(unittest.TestCase):
    def test_check_fixture(self):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / "nemotron_params.py"),
                              str(ROOT / "configs" / "nemotron-3-ultra.json"), "--check",
                              str(ROOT / "docs" / "research" / "ultra-params.expected.json")],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)


if __name__ == "__main__":
    unittest.main()
