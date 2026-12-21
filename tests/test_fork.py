"""tools/fork.py's lint of the patch queue (RFC 0002 §3) and its submodule check (§1), on throwaway git repositories;
and the queue's own files.

The replay onto upstream at the pin needs the network, so CI runs it as a job of its own
(`python3 tools/fork.py check`); these tests need git alone.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import fork  # noqa: E402


def message(rfc, k, n, text="a change"):
    return f"[rfc{rfc} {k}/{n}] {text}\n\nWhy: a reason.\nTouches: a file\nTests: a test\nNemoFlash-RFC: {rfc}\n"


INDEX = "| Series | RFC |\n|---|---|\n| 1 | 0002 | x |\n| 2 | 0004 | x |\n"


class Repo(unittest.TestCase):
    """A throwaway repository whose first commit stands for upstream at the pin."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.git("init", "-q")
        (self.dir / "client").mkdir()
        (self.dir / "client" / "kits.txt").write_text("listed\n")
        (self.dir / "a.py").write_text("x = 1\n")
        self.commit("Upstream")
        self.old = fork.PIN
        fork.PIN = self.git("rev-parse", "HEAD").strip()

    def tearDown(self):
        fork.PIN = self.old
        self.tmp.cleanup()

    def git(self, *args):
        return fork.git(*args, cwd=self.dir)

    def commit(self, text, files=None):
        for name, body in (files or {}).items():
            path = self.dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", text)

    def good(self):
        self.commit(message("0002", 1, 1), {"NEMOFLASH.md": INDEX})
        self.commit(message("0004", 1, 2), {"a.py": "x = 2\n"})
        self.commit(message("0004", 2, 2), {"b.py": "y = 3\n"})


@unittest.skipUnless(shutil.which("git"), "git is missing")
class Lint(Repo):
    def test_good_queue(self):
        self.good()
        self.assertEqual(fork.lint(self.dir), [])

    def assertFinds(self, word):
        errors = fork.lint(self.dir)
        self.assertTrue(any(word in e for e in errors), errors)

    def test_untagged(self):
        self.good()
        self.commit("fix things")
        self.assertFinds("not tagged")

    def test_no_rfc_line(self):
        self.commit(message("0002", 1, 1).replace("NemoFlash-RFC: 0002\n", ""), {"NEMOFLASH.md": INDEX})
        self.assertFinds("NemoFlash-RFC")

    def test_no_why(self):
        self.commit(message("0002", 1, 1).replace("Why: a reason.\n", ""), {"NEMOFLASH.md": INDEX})
        self.assertFinds("'Why:'")

    def test_series_cut_short(self):
        self.commit(message("0002", 1, 1), {"NEMOFLASH.md": INDEX})
        self.commit(message("0004", 1, 2), {"a.py": "x = 2\n"})
        self.assertFinds("ends at 1/2")

    def test_series_out_of_order(self):
        self.commit(message("0002", 1, 1), {"NEMOFLASH.md": INDEX})
        self.commit(message("0004", 2, 2), {"a.py": "x = 2\n"})
        self.assertFinds("starts at 2/2")

    def test_second_series_for_one_rfc(self):
        self.good()
        self.commit(message("0002", 1, 1))
        self.assertFinds("second series")

    def test_index_must_match(self):
        self.commit(message("0002", 1, 1), {"NEMOFLASH.md": INDEX})
        self.assertFinds("NEMOFLASH.md lists")

    def test_listed_file_untouched(self):
        self.good()
        self.commit(message("0005", 1, 1), {"client/kits.txt": "changed\n", "NEMOFLASH.md": INDEX + "| 3 | 0005 | x |\n"})
        self.assertFinds("listed key")

    def test_no_configs_or_weights(self):
        self.good()
        self.commit(message("0005", 1, 1), {"x/config.json": "{}", "w.safetensors": "", "NEMOFLASH.md": INDEX + "| 3 | 0005 | x |\n"})
        errors = fork.lint(self.dir)
        self.assertEqual(sum("no weights" in e for e in errors), 2, errors)

    def test_python_must_compile(self):
        self.good()
        self.commit(message("0005", 1, 1), {"c.py": "def broken(:\n", "NEMOFLASH.md": INDEX + "| 3 | 0005 | x |\n"})
        self.assertFinds("c.py")

    def test_not_on_pin(self):
        self.good()
        fork.PIN = "0" * 40
        with self.assertRaises(fork.Failed):
            fork.lint(self.dir)


@unittest.skipUnless(shutil.which("git"), "git is missing")
class Submodule(Repo):
    """tools/fork.py submodule: the fork mounted at third_party/flashprove (RFC 0002 §1), here a throwaway clone."""

    def run_check(self, folder):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = fork.main(["submodule", "--path", str(folder)])
        return code, out.getvalue().splitlines()

    def test_absent_is_missing_and_nothing_else(self):
        code, lines = self.run_check(self.dir / "third_party" / "flashprove")
        self.assertEqual(code, 3)
        self.assertEqual(len(lines), 1, lines)
        self.assertTrue(lines[0].startswith("MISSING: "), lines)

    def test_default_path_is_third_party(self):
        self.assertEqual(fork.SUBMODULE, ROOT / "third_party" / "flashprove")

    def test_good_fork(self):
        self.good()
        self.assertEqual(fork.submodule(self.dir), [])
        code, lines = self.run_check(self.dir)
        self.assertEqual(code, 0, lines)
        self.assertTrue(lines[-1].endswith("; ok"), lines)

    def test_pin_not_in_history_is_missing(self):
        self.good()
        fork.PIN = "0" * 40
        code, lines = self.run_check(self.dir)
        self.assertEqual((code, len(lines)), (3, 1), lines)
        self.assertIn("is not in", lines[0])

    def test_other_history(self):
        # The pin's commit is there, but HEAD doesn't descend from it: no merge base.
        self.good()
        self.git("checkout", "-q", "--orphan", "other")
        self.commit(message("0002", 1, 1), {"NEMOFLASH.md": INDEX})
        errors = fork.submodule(self.dir)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("merge base with the pin is none", errors[0])
        self.assertEqual(self.run_check(self.dir)[0], 1)

    def test_newer_upstream_merged_in(self):
        # An upstream commit past the pin, in HEAD's history, stands untagged among the queue's commits.
        self.good()
        self.commit("Update to FlashProve")
        self.assertTrue(any("not tagged" in e for e in fork.submodule(self.dir)))

    def test_lint_runs(self):
        self.commit(message("0002", 1, 1), {"NEMOFLASH.md": INDEX})
        self.assertTrue(any("NEMOFLASH.md lists" in e for e in fork.submodule(self.dir)))

    def test_head_against_recorded_commit(self):
        self.good()
        with tempfile.TemporaryDirectory() as top:
            top = Path(top)
            fork.git("init", "-q", cwd=top)
            fork.git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(self.dir), "third_party/flashprove", cwd=top)
            fork.git("commit", "-q", "-m", "mount", cwd=top)
            mounted = top / "third_party" / "flashprove"
            self.assertEqual(fork.gitlink(mounted), self.git("rev-parse", "HEAD").strip())
            self.assertEqual(fork.submodule(mounted), [])
            fork.git("checkout", "-q", "HEAD~1", cwd=mounted)
            errors = fork.submodule(mounted)
            self.assertTrue(any("this repository records" in e for e in errors), errors)
        self.assertIsNone(fork.gitlink(self.dir))


class Queue(unittest.TestCase):
    """The patch files themselves, read as text."""

    def setUp(self):
        self.patches = sorted(fork.PATCHES.glob("*.patch"))

    def test_numbered_and_tagged(self):
        self.assertTrue(self.patches)
        for i, p in enumerate(self.patches, 1):
            text = p.read_text()
            self.assertTrue(p.name.startswith(f"{i:04d}-"), p.name)
            subject = re.search(r"^Subject: \[PATCH \d+/\d+\] (.*)$", text, re.M).group(1)
            self.assertRegex(subject, fork.TAG)
            self.assertIn("From: NemoFlash maintainers <maintainers@nemoflash.invalid>", text)

    def test_ultra_example_is_ours(self):
        # The fork's examples/nemotron-ultra.model is texts/nemotron-ultra.model with upstream's credit line.
        patch = next(p for p in self.patches if "examples-Nemotron-3-Ultra" in p.name).read_text()
        body = patch.split("+++ b/examples/nemotron-ultra.model\n", 1)[1].split("\ndiff --git", 1)[0]
        added = [line[1:] for line in body.splitlines() if line.startswith("+")]
        self.assertEqual("\n".join(added[1:]) + "\n", (ROOT / "texts" / "nemotron-ultra.model").read_text())

    def test_normaliser_is_the_tools(self):
        # known.normalized in the fork and tools/nemotron_source.normalized agree in substance: same words, same refusals.
        patch = next(p for p in self.patches if "known-one-form" in p.name).read_text()
        for line in ('BLOCKS = {"mamba": "M", "linear_attention": "M", "attention": "*", "full_attention": "*", "moe": "E", "mlp": "-"}',
                     'raise Misfit("layers_block_type disagrees with hybrid_override_pattern or num_hidden_layers")',
                     'out |= {"hybrid_override_pattern": pattern, "num_hidden_layers": len(words)}'):
            self.assertIn(line.split("  #")[0], patch)


class Compile(unittest.TestCase):
    """tools/fork.py compile's parsing, on lines from a real run (nvcc 13.4.92, g++ 13.3, 2026-12-21)."""

    LOG = """nvcc -gencode arch=compute_90a,code=sm_90a -std=c++20 -O3 -c functions/hybrid/scan_folds.cu
ptxas info    : 12960 bytes gmem
ptxas info    : Compiling entry function '_ZN6hybrid52_GLOBAL__N__03b858c3_13_scan_folds_cu_21354a5f_122638addReachENS_9ScanShapeENS_9ScanListsEPK2FePS3_' for 'sm_90a'
ptxas info    : Function properties for _ZN6hybrid52_GLOBAL__N__03b858c3_13_scan_folds_cu_21354a5f_122638addReachENS_9ScanShapeENS_9ScanListsEPK2FePS3_
ptxas info    : Used 64 registers, used 0 barriers
ptxas info    : Compile time = 56.870 ms
ptxas info    : Compiling entry function '_Z9addStatesv' for 'sm_90a'
ptxas info    : Used 132 registers, used 1 barriers, 45056 bytes smem
prover/program.cpp:1101:22: warning: unused variable ‘once’ [-Wunused-variable]
functions/hybrid/scan.cu(12): warning #177-D: variable "x" was declared but never referenced
"""

    def test_ptxas(self):
        ks = fork.ptxas_report(self.LOG)
        self.assertEqual([(k["registers"], k["barriers"], k["smem"], k["arch"]) for k in ks],
                         [(64, 0, 0, "sm_90a"), (132, 1, 45056, "sm_90a")])
        self.assertTrue(ks[0]["kernel"].startswith("_ZN6hybrid"))
        self.assertLess(max(k["smem"] for k in ks), fork.SMEM_LIMIT)

    def test_warnings_drop_line_numbers(self):
        self.assertEqual(fork.warnings_of(self.LOG), [
            "prover/program.cpp: unused variable ‘once’ [-Wunused-variable]",
            'functions/hybrid/scan.cu: variable "x" was declared but never referenced'])
        moved = self.LOG.replace("1101:22", "1203:9")
        self.assertEqual(fork.warnings_of(moved), fork.warnings_of(self.LOG))

    def test_short_name(self):
        if not shutil.which("c++filt"):
            self.skipTest("no c++filt")
        self.assertEqual(fork.short("_ZN6hybrid52_GLOBAL__N__03b858c3_13_scan_folds_cu_21354a5f_122638addReachENS_9ScanShapeENS_9ScanListsEPK2FePS3_"),
                         "hybrid::addReach")

    def test_changed_sources(self):
        # The queue changes two kernels and two prover files: the files RFC 0005 and 0009 touch.
        if not (PATCHES := ROOT / "fork" / "patches").is_dir():
            self.skipTest("no queue")
        named = set()
        for patch in PATCHES.glob("*.patch"):
            named |= set(re.findall(r"^diff --git a/(\S+\.(?:cu|cpp)) ", patch.read_text(), re.M))
        self.assertEqual(named, {"functions/hybrid/scan_folds.cu", "functions/hybrid/scan_steps.cu",
                                 "prover/main.cpp", "prover/program.cpp"})

    def test_missing_compiler(self):
        with mock_path(""), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(fork.compile_queue(ROOT, None, ROOT / "out" / "x"), 3)
        self.assertIn("MISSING", out.getvalue())


@contextlib.contextmanager
def mock_path(value):
    import os
    old = os.environ.get("PATH")
    os.environ["PATH"] = value
    try:
        yield
    finally:
        os.environ["PATH"] = old


if __name__ == "__main__":
    unittest.main()
