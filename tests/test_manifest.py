"""tools/manifest.py and schemas/manifest.schema.json (RFC 0016 §3; RFC 0014 rung 1, test_manifest.py).

Validates the fixture, rejects RFC 0016's five malformed manifests, runs a manifest's life
(begin, watch, end) on a small command, and validates every archived manifest under runs/.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import manifest  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "manifests" / "20270115T081500Z-P1-commit-ultra-bf16.json"


def good():
    return json.loads(FIXTURE.read_text())


def quiet(f, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return f(*args)


class Devices(unittest.TestCase):
    def query(self, code, stdout="", stderr=""):
        result = subprocess.CompletedProcess(["nvidia-smi"], code, stdout, stderr)
        with mock.patch.object(manifest.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(manifest.subprocess, "run", return_value=result):
            return manifest.gpus(), manifest.hbm_used()

    def test_cpu_allocation(self):
        for streams in (("No devices were found\n", ""), ("", "No devices were found\n")):
            self.assertEqual(self.query(6, *streams), ([], None))
        with mock.patch.object(manifest.shutil, "which", return_value=None):
            self.assertEqual((manifest.gpus(), manifest.hbm_used()), ([], None))

    def test_driver_failures_are_not_empty_allocations(self):
        for code, text in ((6, "Permission denied"), (9, "Driver unavailable"), (1, "No devices were found")):
            with self.assertRaises(subprocess.CalledProcessError):
                self.query(code, stderr=text)

    def test_gpu_allocation(self):
        results = [subprocess.CompletedProcess([], 0, line, "") for line in (
            "NVIDIA H200, 143771, Enabled, 600.00, GPU-synthetic\n", "200\n")]
        with mock.patch.object(manifest.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(manifest.subprocess, "run", side_effect=results):
            card, = manifest.gpus()
            self.assertEqual((card["name"], card["memory_bytes"], card["ecc"]), ("NVIDIA H200", 143771 * 2**20, True))
            self.assertEqual(manifest.hbm_used(), [200 * 2**20])


class Schema(unittest.TestCase):
    def test_schema_is_the_rfcs(self):
        # The schema file is RFC 0016 §3's block, byte for byte in meaning: the two cannot drift.
        text = (ROOT / "rfcs" / "0016-operations-and-provenance.md").read_text()
        block = re.search(r"```json\n(.*?)```", text[text.index("### 3. Manifest schema"):], re.S).group(1)
        self.assertEqual(json.loads(block), json.loads(manifest.SCHEMA.read_text()))

    def test_fixture_is_valid(self):
        self.assertEqual(manifest.validate(good()), [])

    def test_five_malformed(self):
        cases = {
            "missing field": lambda m: m.pop("exit_code"),
            "bad hash": lambda m: m["inputs"][0].update(sha256="not-a-sha256"),
            "swap is not 0": lambda m: m["hardware"].update(swap_bytes=2**30),
            "secret path in the command": lambda m: m["command"].append("out/sites/ultra/SITE/private/keys"),
            "unknown step": lambda m: m.update(step="deploy"),
        }
        for name, spoil in cases.items():
            with self.subTest(name):
                m = good()
                spoil(m)
                self.assertNotEqual(manifest.validate(m), [])

    def test_more_refusals(self):
        cases = {
            "bad run id": lambda m: m.update(run_id="run-1"),
            "short fork commit": lambda m: m.update(fork_commit="0123abc"),
            "unknown field": lambda m: m.update(password="x"),
            "bool is no integer": lambda m: m.update(exit_code=True),
            "not a date": lambda m: m.update(started_at="yesterday"),
            "env not allow-listed": lambda m: m["env"].update(HF_TOKEN="x"),
            "private folder as input": lambda m: m["inputs"].append({"name": "site/private/prf", "kind": "other"}),
            "finished without exit code": lambda m: m.update(exit_code=None),
            "empty command": lambda m: m.update(command=[]),
        }
        for name, spoil in cases.items():
            with self.subTest(name):
                m = good()
                spoil(m)
                self.assertNotEqual(manifest.validate(m), [])

    def test_validator_refuses_unknown_keywords(self):
        self.assertTrue(manifest.check_schema(1, {"type": "integer", "maximum": 3}, {}))

    def test_archived_manifests(self):
        files = sorted((ROOT / "runs").glob("*.json")) if (ROOT / "runs").exists() else []
        for f in files:
            with self.subTest(f.name):
                m = json.loads(f.read_text())
                self.assertEqual(manifest.validate(m), [])
                self.assertEqual(f.stem, m["run_id"])

    def test_cli_validate(self):
        self.assertEqual(quiet(manifest.main, ["validate", str(FIXTURE)]), 0)


def no_swap(test):
    """The machine that runs the tests may have swap, which the schema refuses on a real run."""
    real = manifest._meminfo
    patch = mock.patch.object(manifest, "_meminfo", lambda key: 0 if key == "SwapTotal" else real(key))
    patch.start()
    test.addCleanup(patch.stop)


class Life(unittest.TestCase):
    """begin, watch and end on a run that takes a moment, in a scratch out/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = manifest.OUT
        manifest.OUT = Path(self.tmp.name)
        self.fork = "0123456789abcdef0123456789abcdef01234567"
        no_swap(self)

    def tearDown(self):
        manifest.OUT = self.old
        self.tmp.cleanup()

    def begin(self, run_id, *extra):
        return quiet(manifest.main, ["begin", run_id, "--step", "test", "--fork-commit", self.fork, *extra, "--", "true"])

    def log(self, run_id, text):
        (manifest.OUT / "logs").mkdir(exist_ok=True)
        (manifest.OUT / "logs" / f"{run_id}.log").write_text(text)

    def test_life(self):
        run_id = "20261220T120000Z-P2-test-unit"
        self.assertEqual(self.begin(run_id, "--heavy"), 0)
        m = manifest.read(run_id)
        self.assertEqual((m["status"], m["exit_code"], m["hardware"]["machine"]), ("running", None, "P2"))
        self.assertEqual(m["upstream_pin"], "c0b901329435f3060a9b98720529ef1d5575ae69")
        self.assertEqual(m["model"]["revision"], "77df655d5e9f8362164ed14dd8b48f8bce657498")
        self.assertNotIn(__import__("socket").gethostname(), json.dumps(m))

        p = subprocess.Popen([sys.executable, "-c", "import time; x = bytearray(2**24); time.sleep(0.5)"])
        manifest.main(["watch", run_id, "--pid", str(p.pid), "--every", "0.05"])
        p.wait()
        self.assertGreater(manifest.read(run_id)["peak_rss_bytes"], 2**24)

        self.log(run_id, "building\nstill going\n")
        self.assertEqual(quiet(manifest.main, ["end", run_id]), 3)  # no exit code yet: not finished
        self.log(run_id, "step one\n\nAS EXPECTED (toys allowed)\n\nexit code 0\n")
        self.assertEqual(quiet(manifest.main, ["end", run_id]), 0)
        m = manifest.read(run_id)
        self.assertEqual((m["status"], m["exit_code"], m["last_line"]), ("done", 0, "AS EXPECTED (toys allowed)"))
        self.assertEqual(manifest.validate(m), [])

    def test_failed_run(self):
        run_id = "20261220T120001Z-P3-test-unit"
        self.begin(run_id)
        self.log(run_id, "NO: the proof of batch 3 is refused\nexit code 1\n")
        quiet(manifest.main, ["end", run_id])
        m = manifest.read(run_id)
        self.assertEqual((m["status"], m["exit_code"]), ("failed", 1))
        self.assertEqual(m["last_line"], "NO: the proof of batch 3 is refused")

    def test_one_heavy_run_a_machine(self):
        self.assertEqual(self.begin("20261220T120002Z-P1-test-a", "--heavy"), 0)
        self.assertEqual(self.begin("20261220T120003Z-P1-test-b", "--heavy"), 1)
        self.assertEqual(self.begin("20261220T120004Z-P2-test-c", "--heavy"), 0)  # another machine
        self.assertEqual(self.begin("20261220T120005Z-P1-test-d"), 0)  # a light run

    def test_a_resumed_heavy_run_counts_too(self):
        self.assertEqual(self.begin("20261220T120010Z-P1-test-a", "--heavy", "--resumes", "20261220T120002Z-P1-test-a"), 0)
        self.assertEqual(manifest.running_heavy("P1"), ["20261220T120010Z-P1-test-a"])
        self.assertEqual(self.begin("20261220T120011Z-P1-test-b", "--heavy"), 1)

    def test_a_private_last_line_is_withheld(self):
        run_id = "20261220T120012Z-P1-test-a"
        self.assertEqual(self.begin(run_id), 0)
        self.log(run_id, "refused: out/sites/ultra-bf16/private/HALTED\nexit code 1\n")
        self.assertEqual(quiet(manifest.main, ["end", run_id]), 0)
        m = manifest.read(run_id)
        self.assertEqual((m["status"], m["last_line"]), ("failed", "withheld: the last line names a private folder"))

    def test_machine_must_match_the_id(self):
        self.assertEqual(self.begin("20261220T120008Z-P1-test-a", "--machine", "P2"), 1)
        self.assertEqual(self.begin("20261220T120009Z-P1-test-a", "--machine", "P1"), 0)

    def test_no_overwrite(self):
        self.assertEqual(self.begin("20261220T120006Z-P1-test-a"), 0)
        self.assertEqual(self.begin("20261220T120006Z-P1-test-a"), 1)

    def test_secret_command_refused(self):
        code = quiet(manifest.main, ["begin", "20261220T120007Z-P1-test-a", "--step", "test", "--fork-commit", self.fork,
                                     "--", "cat", "SITE/private/x"])
        self.assertEqual(code, 1)
        self.assertFalse(manifest.path_of("20261220T120007Z-P1-test-a").exists())
        for path in "out/sites/ultra-bf16/private/x", "/fast/site/a/b/private", "'SITE/private/HALTED'", "SITE/private:":
            with self.subTest(path=path):
                self.assertTrue(manifest.secrets({"command": ["cat", path]}))
        self.assertEqual(manifest.secrets({"command": ["cat", "out/sites/ultra-bf16/public/x"]}), [])

    def test_a_closed_pipe_does_not_cost_the_record(self):
        run_id = "20261220T120013Z-P1-test-a"
        self.assertEqual(self.begin(run_id), 0)
        self.log(run_id, "ok\nexit code 0\n")
        with mock.patch("builtins.print", side_effect=BrokenPipeError), self.assertRaises(BrokenPipeError):
            manifest.main(["end", run_id])
        self.assertEqual(manifest.read(run_id)["status"], "done")

    def test_tail(self):
        log = manifest.OUT / "x.log"
        log.write_text("a\nexit code 2\nb\nlast [with brackets]\n\nexit code 7\n")
        self.assertEqual(manifest.tail(log), (7, "last [with brackets]"))

    def test_tail_wants_the_exit_line_last(self):
        log = manifest.OUT / "early.log"
        log.write_text("half way\nexit code 0\nstill going\n")
        self.assertEqual(manifest.tail(log), (None, "still going"))

    def test_setup_and_prove_need_both_marks(self):
        for step in ("setup", "prove"):
            for i, marks in enumerate(([], ["--heavy"], ["--secret-log"])):
                run_id = f"20261220T13000{i}Z-P2-{step}"
                self.assertEqual(quiet(manifest.main, ["begin", run_id, "--step", step, "--fork-commit", self.fork,
                                                       *marks, "--", "true"]), 1)
                self.assertFalse(manifest.path_of(run_id).exists())

    def test_abandon_frees_the_machine(self):
        self.assertEqual(self.begin("20261220T120000Z-P2-test-a", "--heavy"), 0)
        self.assertEqual(self.begin("20261220T120001Z-P2-test-b", "--heavy"), 1)
        self.assertEqual(quiet(manifest.main, ["abandon", "20261220T120000Z-P2-test-a"]), 0)
        m = manifest.read("20261220T120000Z-P2-test-a")
        self.assertEqual((m["status"], manifest.validate(m)), ("abandoned", []))
        self.assertEqual(self.begin("20261220T120001Z-P2-test-b", "--heavy"), 0)
        manifest.write(manifest.read("20261220T120001Z-P2-test-b") | {"peak_rss_bytes": 1})
        self.assertEqual(quiet(manifest.main, ["abandon", "20261220T120001Z-P2-test-b"]), 1)

    def test_cost(self):
        d = manifest.OUT / "archive"
        d.mkdir()
        (d / "a.json").write_text(json.dumps(good()))
        m = good() | {"run_id": "20270116T000000Z-P1-prove-x", "step": "prove", "gpu_hours": 8.0}
        (d / "b.json").write_text(json.dumps(m))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            manifest.main(["cost", str(d)])
        self.assertIn("| P1 | prove | 1 | 8.0 |", out.getvalue())
        self.assertIn("| all | all | 2 | 8.8 |", out.getvalue())

    def test_new_id(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            manifest.main(["id", "--machine", "P1", "--step", "commit", "--target", "ultra-bf16"])
        run_id = out.getvalue().strip()
        self.assertRegex(run_id, json.loads(manifest.SCHEMA.read_text())["properties"]["run_id"]["pattern"])
        self.assertTrue(run_id.endswith("-P1-commit-ultra-bf16"))


if __name__ == "__main__":
    unittest.main()
