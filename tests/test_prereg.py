"""Tests for eval/PREREG.md (RFC 0013 §5): its sections, its parameters, and its pool hashes.

Run: python3 -m unittest discover -s tests -v

The pool-hash check passes vacuously while eval/corpora/ holds no pool, and the skipped test
below says so; once a pool file lands, every listed file must match its sha256 and every pool
file must be listed.
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import analyze as A  # noqa: E402

PREREG = ROOT / "eval" / "PREREG.md"
CORPORA = ROOT / "eval" / "corpora"
REQUIRED_SECTIONS = ("Status", "Pools", "Conditions", "Cells and sample sizes", "Seeds", "Analysis code",
                     "Metrics", "Decision rules", "Integrity rules", "Analysis parameters", "Sign-off")
CONDITIONS = ("H", "H-mtp", "A1", "A2", "A3", "A4", "A5a", "A6", "A7", "A8", "A9")
NOT_POOLS = {"SOURCES.md"}


def pool_files():
    return sorted(p for p in CORPORA.rglob("*") if p.is_file() and p.name not in NOT_POOLS
                  and not p.name.endswith(".brief.md"))


def listed(rows):
    return [r for r in rows if not r["file"].upper().startswith(A.TO_FILL)]


class Sections(unittest.TestCase):
    def setUp(self):
        self.text = PREREG.read_text(encoding="utf-8")

    def test_every_section(self):
        heads = {line[3:].strip() for line in self.text.splitlines() if line.startswith("## ")}
        for s in REQUIRED_SECTIONS:
            self.assertIn(s, heads, f"PREREG.md lacks '## {s}'")

    def test_every_condition(self):
        for c in CONDITIONS:
            self.assertIn(f"| {c}", self.text, f"PREREG.md, Conditions, lacks {c}")

    def test_parameters(self):
        raw = A.parse_prereg(self.text)
        for key in A.REQUIRED_KEYS:
            self.assertIn(key, raw)
        pin = json.loads((ROOT / "configs" / "flashprove-limits.json").read_text())["upstream_commit"]
        self.assertEqual(raw["upstream_pin"], pin)
        p = A.params_from(raw, draft=True, overrides={})  # a template parses as a draft
        self.assertEqual(p.group_size, 30)
        self.assertEqual(p.headline, ["A1", "A2", "A3", "A4"])
        for cond, src, k in p.mixes:
            self.assertEqual(cond, "A6")
            self.assertIn(src, ("A3", "A8"))
            self.assertIn(int(k), (3, 8, 15))

    def test_unfilled_is_refused(self):
        raw = A.parse_prereg(self.text)
        if not any(v.upper().startswith(A.TO_FILL) for v in raw.values()):
            self.skipTest("PREREG.md is filled")
        with self.assertRaises(ValueError):
            A.params_from(raw, draft=False, overrides={})


class Pools(unittest.TestCase):
    def setUp(self):
        self.rows = A.prereg_pools(PREREG.read_text(encoding="utf-8"))

    def test_table_parses(self):
        self.assertGreaterEqual(len(self.rows), 19)  # 8 calibration, 8 blind, 3 at 8K (RFC 0013 §3)
        names = [r["pool"] for r in self.rows]
        self.assertEqual(len(names), len(set(names)))

    def test_listed_files_match(self):
        for r in listed(self.rows):
            path = CORPORA / r["file"]
            self.assertTrue(path.is_file(), f"{r['pool']}: {path} is missing")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), r["sha256"], f"{r['pool']}: sha256 differs")

    def test_every_pool_is_listed(self):
        files = {r["file"] for r in listed(self.rows)}
        for path in pool_files():
            self.assertIn(str(path.relative_to(CORPORA)), files, f"{path} is not in PREREG.md, Pools")

    def test_vacuous_while_empty(self):
        if not pool_files() and not listed(self.rows):
            self.skipTest("eval/corpora/ holds no pool yet: the hash check passes vacuously")


if __name__ == "__main__":
    unittest.main()
