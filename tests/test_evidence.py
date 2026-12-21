"""tools/evidence.py: which blocks count as numeric claims, when a tag covers them, and the ratchet."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import evidence  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def numeric(text: str) -> bool:
    return bool(evidence.numbers(text))


class Numbers(unittest.TestCase):
    def test_claims(self):
        for text in ("Ultra has 256 Mamba heads.", "about 2.40e12 weights", "8 GiB for the writer",
                     "549,308,968,960 parameters", "a 141 GB card", "≈ 58,200 replies", "a 10 % cost"):
            self.assertTrue(numeric(text), text)

    def test_names_are_not_claims(self):
        for text in ("See RFC 0005 and RFCs 0006/0007.", "updated 2026-12-21", "v0.20.0 at the pin",
                     "§4.1 says so", "commit c0b901329435f3060a9b98720529ef1d5575ae69", "issue #45",
                     "bounds B4 and B5 on P1", "`heads = 256` in code", "[RFC](../rfcs/0013-x.md)",
                     "functions/hybrid/takes.py:33", "Hoeffding (1963)", "the 3rd pass", "two of 3 steps",
                     "a bound of 2^14", "H200 and sm_90a", "| 4 | 0005 | takes.py |", "(lines 12, 14)"):
            self.assertFalse(numeric(text), text)


class Tags(unittest.TestCase):
    def test_forms(self):
        for t in ("[up]", "[up: takes.py:33]", "[ours, 2026-12-21]", "[est; assumes 8 cards]", "[measured]",
                  "[web]", "[hf]"):
            self.assertTrue(evidence.tagged(f"Ultra has 256 heads {t}."), t)
        for t in ("[upstream]", "[estimate]", "[ours2]", "(ours)"):
            self.assertFalse(evidence.tagged(f"Ultra has 256 heads {t}."), t)


DOC = """---
rfc: 0099
title: x
---
# Title

Ultra has 256 heads [hf]. It has 60 layers.

Sizes, read from the config [hf]:
- 256 heads
- 60 layers

Sizes, with no source:
- 512 experts

| Item | Size |
|---|---|
| heads | 256 |
| layers | 60 |

Both rows are read from the config [hf].

## Unsourced

| Item | Size |
|---|---|
| hidden | 8192 |

```
code 12345 is not prose
```

<!-- a comment with 999 GB -->

## References

- Hoeffding, W. (1963), 30 pages.
"""


class Blocks(unittest.TestCase):
    def setUp(self):
        self.bl = evidence.blocks(DOC)
        self.bad = [b.text for i, b in enumerate(self.bl) if evidence.numbers(b.text) and not evidence.covered(self.bl, i)]

    def test_kinds_and_skips(self):
        texts = " ".join(b.text for b in self.bl)
        self.assertNotIn("rfc: 0099", texts)       # front matter
        self.assertNotIn("12345", texts)           # code
        self.assertNotIn("999 GB", texts)          # comment
        self.assertNotIn("Hoeffding", texts)       # References
        self.assertEqual(sum(b.kind == "item" for b in self.bl), 3)
        self.assertEqual(sum(b.kind == "row" for b in self.bl), 5)

    def test_coverage(self):
        # A tag covers its own paragraph; a tagged lead-in covers its list; a tagged caption or source note covers
        # a table, but not across a heading; an untagged lead-in covers nothing.
        self.assertEqual(self.bad, ["- 512 experts", "| hidden | 8192 |"])

    def test_caption_covers_its_table_and_untagged_lead_in_covers_no_list(self):
        doc = "Read from the config [hf].\n| a | b |\n|---|---|\n| heads | 256 |\n\nWith no source:\n- 60 layers\n"
        bl = evidence.blocks(doc)
        bad = [b.text for i, b in enumerate(bl) if evidence.numbers(b.text) and not evidence.covered(bl, i)]
        self.assertEqual(bad, ["- 60 layers"])

    def test_item_captions_a_nested_table(self):
        doc = "- Power, simulated [ours]:\n\n  | rate | 900 |\n  |---|---|\n  | 0.99 | 0.29 |\n"
        bl = evidence.blocks(doc)
        self.assertEqual([b.kind for b in bl], ["item", "row", "row"])
        self.assertTrue(all(evidence.covered(bl, i) for i in range(len(bl))))

    def test_nested_items_take_their_parent_as_lead_in(self):
        doc = ("Notes:\n- The run passes, with these sizes [ours]:\n  - 108 blocks\n  - 48 Mamba\n"
               "- A later item of 60 layers\n- An untagged parent:\n  - 512 experts\n")
        bl = evidence.blocks(doc)
        bad = [b.text for i, b in enumerate(bl) if evidence.numbers(b.text) and not evidence.covered(bl, i)]
        self.assertEqual(bad, ["- A later item of 60 layers", "- 512 experts"])

    def test_tag_one_sentence_covers_the_paragraph(self):
        self.assertNotIn("Ultra has 256 heads [hf]. It has 60 layers.", self.bad)

    def test_fingerprint_ignores_wrapping(self):
        a = evidence.Block(1, "Ultra has  256\theads", "para", 1, -1)
        b = evidence.Block(9, "Ultra has 256 heads", "para", 2, -1)
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(len(a.fingerprint), 16)


class Ratchet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "docs").mkdir()
        (self.root / "rfcs").mkdir()
        self.doc = self.root / "docs" / "a.md"
        self.doc.write_text("# A\n\nUltra has 256 heads.\n\nIt has 60 layers [hf].\n")
        (self.root / "docs" / "ROADMAP.md").write_text("| #1 | 512 GB | open |\n")
        (self.root / "rfcs" / "0001-x.md").write_text("# RFC 0001\n\nThe card holds 141 GB.\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out):
            code = evidence.main(["--root", str(self.root), *args])
        return code, out.getvalue()

    def test_new_untagged_fails_listed_passes(self):
        code, out = self.run_cli("check")
        self.assertEqual(code, 1)
        self.assertIn("docs/a.md:3: untagged numbers 256 heads", out)
        self.assertIn("rfcs/0001-x.md:3", out)
        self.assertNotIn("ROADMAP", out)           # the tracker is not a claim
        self.assertEqual(self.run_cli("baseline")[0], 0)
        listed = json.loads((self.root / evidence.EVIDENCE_BASELINE).read_text())["files"]
        self.assertEqual(sorted(listed), ["docs/a.md", "rfcs/0001-x.md"])
        code, out = self.run_cli("check")
        self.assertEqual(code, 0, out)
        self.assertTrue(out.strip().endswith("2 listed in docs/evidence-baseline.json, 0 problem(s); ok"), out)

    def test_editing_a_listed_block_needs_a_tag(self):
        self.run_cli("baseline")
        self.doc.write_text("# A\n\nUltra has 256 Mamba heads.\n\nIt has 60 layers [hf].\n")
        code, out = self.run_cli("check")
        self.assertEqual(code, 1)
        self.assertIn("docs/a.md:3: untagged", out)
        self.assertIn("lists 1 block(s) that are gone or now tagged", out)
        self.doc.write_text("# A\n\nUltra has 256 Mamba heads [hf].\n\nIt has 60 layers [hf].\n")
        code, out = self.run_cli("check")
        self.assertEqual(code, 1)                 # still stale: the list must shrink
        self.assertNotIn("docs/a.md:3: untagged", out)
        code, out = self.run_cli("prune")
        self.assertIn("dropped 1, 1 listed", out)
        self.assertEqual(self.run_cli("check")[0], 0)

    def test_show_and_stats(self):
        self.run_cli("baseline")
        (self.root / "docs" / "b.md").write_text("A node has 8 cards.\n")
        code, out = self.run_cli("show")
        self.assertIn("docs/a.md:3: [listed] 256 heads", out)
        self.assertIn("docs/b.md:1: [NEW] 8 cards", out)
        code, out = self.run_cli("stats")
        self.assertIn("total", out)


class Repository(unittest.TestCase):
    def test_this_repository_passes(self):
        errors: list[str] = []
        evidence.check(ROOT, errors)
        self.assertEqual(errors, [], "\n".join(errors[:10]))


if __name__ == "__main__":
    unittest.main()
