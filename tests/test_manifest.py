"""tools/manifest.py and schemas/manifest.schema.json (RFC 0016 §3; RFC 0014 rung 1, test_manifest.py).

Validates the fixture, rejects RFC 0016's five malformed manifests, runs a manifest's life
(begin, watch, end) on a small command, and validates every archived manifest under runs/.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from datetime import datetime, timedelta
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

    def test_invalid_cost_inputs(self):
        for field in ("gpu_hours", "cpu_core_hours", "wall_seconds"):
            with self.subTest(field=field):
                self.assertTrue(manifest.validate(good() | {field: -0.01}))
        for jobs in ("0", "-1", "two"):
            with self.subTest(jobs=jobs):
                self.assertTrue(manifest.validate(good() | {"env": {"JOBS": jobs}}))
        m = good()
        m["hardware"].update(allocated_cpus=193, cpu_count_source="SLURM_CPUS_ON_NODE")
        self.assertTrue(manifest.validate(m))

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

    def log(self, run_id, text, code=None):
        (manifest.OUT / "logs").mkdir(exist_ok=True)
        (manifest.OUT / "logs" / f"{run_id}.log").write_text(text)
        if code is not None:
            manifest.path_of(run_id).with_name(".exit").write_text(f"{run_id} {code}\n")

    def fake_process(self):
        clock = mock.patch.object(manifest, "uptime", return_value=100)
        clock.start()
        self.addCleanup(clock.stop)
        return {"pid": 42, "start": 100 * os.sysconf("SC_CLK_TCK")}

    def test_slurm_gpu_inventory_must_match(self):
        run = "20261220T120042Z-P1-test-cards"
        hw = good()["hardware"]
        for env in ({"SLURM_GPUS_ON_NODE": "2"}, {"SLURM_STEP_GPUS": "2,3"}, {"SLURM_JOB_GPUS": "0,1"}):
            for count in (0, 1, 3):
                with self.subTest(env=env, count=count), mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(manifest, "hardware", return_value=hw | {"gpus": hw["gpus"] * count}):
                    self.assertEqual(self.begin(run), 1)
                    self.assertFalse(manifest.path_of(run).parent.exists())
        with mock.patch.dict(os.environ, SLURM_GPUS_ON_NODE="1", SLURM_JOB_GPUS="0,1"), \
                mock.patch.object(manifest, "hardware", return_value=hw):
            self.assertEqual(self.begin(run), 0)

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
        self.log(run_id, "step one\n\nAS EXPECTED (toys allowed)\n\nexit code 0\n", 0)
        self.assertEqual(quiet(manifest.main, ["end", run_id]), 0)
        m = manifest.read(run_id)
        self.assertEqual((m["status"], m["exit_code"], m["last_line"]), ("done", 0, "AS EXPECTED (toys allowed)"))
        self.assertEqual(manifest.validate(m), [])

    def test_failed_run(self):
        run_id = "20261220T120001Z-P3-test-unit"
        self.begin(run_id)
        self.log(run_id, "NO: the proof of batch 3 is refused\nexit code 1\n", 1)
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
        self.log(run_id, "refused: out/sites/ultra-bf16/private/HALTED\nexit code 1\n", 1)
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
        self.log(run_id, "ok\nexit code 0\n", 0)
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

    def test_interruption_preserves_evidence_and_permits_an_explicit_resume(self):
        run = "20261220T120015Z-P2-test-stopped"
        new = "20261220T120016Z-P2-test-resume"
        self.assertEqual(self.begin(run, "--heavy", "--secret-log"), 0)
        self.log(run, "partial output from SITE/private/keys\nexit code 1")  # truncated marker
        log = manifest.OUT / "logs" / f"{run}.log"
        original = log.read_bytes()
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.25)"]) as p:
            self.assertEqual(manifest.main(["watch", run, "--pid", str(p.pid), "--every", "0.02"]), 0)
        peak = manifest.read(run)["peak_rss_bytes"]
        self.assertIsNotNone(peak)
        self.assertEqual(quiet(manifest.main, ["end", run]), 3)
        self.assertEqual(quiet(manifest.main, ["abandon", run]), 1)
        self.assertEqual(quiet(manifest.main, ["halt", run]), 1)
        self.assertEqual(self.begin(new, "--heavy"), 1)
        halt = ["halt", run, "--confirmed-stopped"]
        self.assertEqual(quiet(manifest.main, halt), 0)
        m = manifest.read(run)
        self.assertEqual(manifest.validate(m), [])
        self.assertEqual((m["status"], m["peak_rss_bytes"]), ("halted", peak))
        for field in ("exit_code", "wall_seconds", "last_line", "gpu_hours", "cpu_core_hours"):
            self.assertIsNone(m[field])
        self.assertNotIn("SITE/private", json.dumps(m))
        self.assertEqual(log.read_bytes(), original)
        self.assertEqual(m["log_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(quiet(manifest.main, halt), 1)
        self.assertEqual(quiet(manifest.main, ["end", run]), 1)
        self.assertEqual(self.begin(new, "--heavy", "--resumes", run), 0)
        self.assertEqual(manifest.running_heavy("P2"), [new])
        self.assertEqual(manifest.read(new)["resumes"], run)
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(manifest.main(["cost", str(manifest.OUT / "runs")]), 0)
        self.assertIn(f"unknown cost of halted run {run}", err.getvalue())
        self.assertIn("Unknown costs", out.getvalue())
        self.assertIn("| all | all | all | 2 | 0.0 | 0.0 | 2 | 0 |", out.getvalue())

    def test_simultaneous_heavy_admission(self):
        def reserve(n):
            return manifest.main(["begin", f"20261220T12002{n}Z-P1-test-heavy", "--step", "test",
                                  "--fork-commit", self.fork, "--heavy", "--", "true"])

        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()), \
                ThreadPoolExecutor(max_workers=2) as workers:
            self.assertEqual(sorted(workers.map(reserve, (1, 2))), [0, 1])
        self.assertEqual(len(manifest.running_heavy("P1")), 1)

    def test_hbm_gap_keeps_sampling_without_certifying_a_complete_capture(self):
        run = "20261220T120023Z-P2-test-hbm"
        with mock.patch.object(manifest, "gpus", return_value=good()["hardware"]["gpus"][:1]):
            self.assertEqual(self.begin(run), 0)
        p = manifest.process(os.getpid())
        with mock.patch.object(manifest, "process", side_effect=[p, p, p, None]), \
                mock.patch.object(manifest, "tree_rss", side_effect=[999, 100]), \
                mock.patch.object(manifest, "hbm_used", side_effect=[subprocess.TimeoutExpired("gpu", 1), [123]]):
            self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", str(os.getpid()), "--every", "0"]), 1)
        m = manifest.read(run)
        self.assertEqual((m["peak_rss_bytes"], m["peak_hbm_bytes"]), (999, [123]))
        self.assertIn("HBM sampling incomplete", m["notes"])

    def test_dead_sampler_leaves_partial_peaks_marked(self):
        run = "20261220T120038Z-P1-test-gap"
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run), 0)
        target = self.fake_process()
        with mock.patch.object(manifest, "process", return_value=target), \
                mock.patch.object(manifest, "tree_rss", side_effect=[100, OSError("sampler stopped")]), \
                mock.patch.object(manifest, "hbm_used", return_value=[123]):
            self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", "42", "--every", "0"]), 1)
        self.log(run, "done\nexit code 0\n", 0)
        with mock.patch.object(manifest, "process", return_value=None):
            self.assertEqual(quiet(manifest.main, ["end", run]), 0)
        m = manifest.read(run)
        self.assertEqual((m["peak_rss_bytes"], m["peak_hbm_bytes"]), (100, [123]))
        self.assertTrue(m.get("sampling_incomplete"))

    def test_failed_gap_write_keeps_incomplete_mark(self):
        run = "20261220T120039Z-P1-test-gap"
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run), 0)
        write = manifest.write

        def fail_on_gap(m):
            if manifest.HBM_GAP in m.get("notes", ""):
                raise OSError("cannot write gap")
            write(m)

        with mock.patch.object(manifest, "process", return_value=self.fake_process()), \
                mock.patch.object(manifest, "tree_rss", return_value=100), \
                mock.patch.object(manifest, "hbm_used", side_effect=[[123], OSError("query failed")]), \
                mock.patch.object(manifest, "write", fail_on_gap):
            self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", "42", "--every", "0"]), 1)
        self.assertTrue(manifest.read(run).get("sampling_incomplete"))

    def test_cpu_sampler_skips_broken_driver(self):
        run = "20261220T120040Z-P1-test-cpu"
        hw = good()["hardware"] | {"gpus": []}
        with mock.patch.object(manifest, "hardware", return_value=hw):
            self.assertEqual(self.begin(run), 0)
        target = self.fake_process()
        with mock.patch.object(manifest, "process", side_effect=[target, target, None]), \
                mock.patch.object(manifest, "tree_rss", return_value=100), \
                mock.patch.object(manifest, "hbm_used", side_effect=OSError("broken driver")) as query:
            self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", "42", "--every", "0"]), 0)
        query.assert_not_called()
        m = manifest.read(run)
        self.assertEqual(m["peak_rss_bytes"], 100)
        self.assertFalse(m.get("sampling_incomplete"))
        self.assertNotIn(manifest.HBM_GAP, m.get("notes", ""))

    def test_unreadable_rss_only_marks_live_processes(self):
        target = self.fake_process()
        for alive in (False, True):
            run = f"20261220T12004{int(alive)}Z-P1-test-rss"
            with mock.patch.object(manifest, "hardware", return_value=good()["hardware"] | {"gpus": []}):
                self.assertEqual(self.begin(run), 0)
            with self.subTest(alive=alive), mock.patch.object(manifest, "Path") as proc, \
                    mock.patch.object(manifest, "process", side_effect=[target, target, target if alive else None, None]):
                proc.return_value.read_text.side_effect = PermissionError("cannot read status")
                self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", "42", "--every", "0"]), int(alive))
                self.assertEqual(manifest.read(run).get("sampling_incomplete", False), alive)

    def test_an_ending_process_is_no_gap(self):
        with mock.patch.object(manifest, "Path") as proc, mock.patch.object(manifest, "process", return_value={"start": 1}):
            proc.return_value.iterdir.return_value = []
            proc.return_value.read_text.return_value = "Name:\tprove\nState:\tR (running)\n"
            self.assertEqual(manifest.tree_rss(42), 0)

    def test_late_sampler_uses_process_age(self):
        target = self.fake_process()
        for i, (age, every, late) in enumerate(((10, 2, False), (11, 2, True), (15, 20, False), (21, 20, True))):
            run = f"20261220T12005{i}Z-P1-test-age"
            with mock.patch.object(manifest, "hardware", return_value=good()["hardware"] | {"gpus": []}):
                self.assertEqual(self.begin(run), 0)
            manifest.uptime.return_value = 100 + age
            with self.subTest(age=age), mock.patch.object(manifest, "process", side_effect=[target, target, None]), \
                    mock.patch.object(manifest, "tree_rss", return_value=100), mock.patch.object(manifest.time, "sleep"):
                self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", "42", "--every", str(every)]), int(late))
            self.assertEqual(manifest.read(run).get("sampling_incomplete", False), late)

    def test_end_waits_for_a_late_gap(self):
        run = "20261220T120026Z-P2-test-late"
        with mock.patch.object(manifest, "gpus", return_value=good()["hardware"]["gpus"][:1]):
            self.assertEqual(self.begin(run), 0)
        self.log(run, "exit code 0\n", 0)
        p = manifest.process(os.getpid())
        asked, answer, alive = threading.Event(), threading.Event(), [p]

        def query():
            asked.set()
            answer.wait(10)
            raise subprocess.TimeoutExpired("gpu", 1)

        with mock.patch.object(manifest, "process", side_effect=lambda pid: alive[0]), \
                mock.patch.object(manifest, "hbm_used", side_effect=query), ThreadPoolExecutor(max_workers=2) as workers, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sampler = workers.submit(manifest.main, ["watch", run, "--pid", str(os.getpid()), "--every", "0"])
            self.assertTrue(asked.wait(10))
            alive[0] = None  # the process ends while the sampler still waits for nvidia-smi
            end = workers.submit(manifest.main, ["end", run])
            with self.assertRaises(TimeoutError):
                end.result(timeout=0.3)
            answer.set()
            self.assertEqual((sampler.result(10), end.result(10)), (1, 0))
        m = manifest.read(run)
        self.assertEqual(m["status"], "done")
        self.assertIn(manifest.HBM_GAP, m["notes"])

    def test_end_refuses_when_the_process_ends_between_two_looks(self):
        run = "20261220T120027Z-P2-test-between"
        self.assertEqual(self.begin(run), 0)
        self.log(run, "exit code 0\n", 0)
        for cmd in (["end", run], ["halt", run, "--confirmed-stopped"]):
            with mock.patch.object(manifest, "sampling", return_value=True), \
                    mock.patch.object(manifest, "watching", side_effect=[True, False]):
                self.assertNotEqual(quiet(manifest.main, cmd), 0)
            self.assertEqual(manifest.read(run)["status"], "running")
        self.assertEqual(quiet(manifest.main, ["end", run]), 0)

    def test_a_starting_sampler_does_not_hold_end_for_the_whole_run(self):
        run = "20261220T120028Z-P2-test-starting"
        self.assertEqual(self.begin(run), 0)
        looks = iter([False, True, True])  # the sampler writes the process down after it has taken its lock
        with mock.patch.object(manifest, "sampling", return_value=True), \
                mock.patch.object(manifest, "watching", side_effect=lambda run_id: next(looks)):
            self.assertEqual(quiet(manifest.main, ["end", run]), 3)

    def test_live_process_blocks_early_release_even_if_sampling_failed(self):
        run = "20261220T120017Z-P2-test-live"
        self.assertEqual(self.begin(run, "--heavy"), 0)
        with mock.patch.object(manifest, "tree_rss", side_effect=OSError("interrupted sampler")):
            self.assertEqual(quiet(manifest.main, ["watch", run, "--pid", str(os.getpid())]), 1)
        self.assertIsNone(manifest.read(run)["peak_rss_bytes"])
        self.assertEqual(quiet(manifest.main, ["abandon", run]), 1)
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped"]), 1)
        self.log(run, "exit code 0\n", 0)
        self.assertEqual(quiet(manifest.main, ["end", run]), 3)
        self.assertEqual(manifest.running_heavy("P2"), [run])

    def test_missing_log_and_capture_ownership(self):
        run = "20261220T120018Z-P1-test-unknown"
        self.assertEqual(self.begin(run, "--heavy"), 0)
        halt = ["halt", run, "--confirmed-stopped"]
        with manifest.owner(run):
            for args in (["abandon", run], ["end", run], halt):
                self.assertEqual(quiet(manifest.main, args), 1)
        self.assertEqual(quiet(manifest.main, ["end", run]), 3)
        self.assertEqual(quiet(manifest.main, [*halt, "--log", str(manifest.OUT / "missing")]), 1)
        self.assertEqual(quiet(manifest.main, halt), 1)
        self.assertEqual(quiet(manifest.main, [*halt, "--no-log"]), 0)
        self.assertIsNone(manifest.read(run)["log_sha256"])

    def test_custom_interrupted_log(self):
        run = "20261220T120024Z-P1-test-other"
        log = manifest.OUT / "alternate.log"
        self.assertEqual(self.begin(run, "--log", str(log)), 0)
        log.write_bytes(b"partial output")
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped", "--log", str(log)]), 0)
        self.assertEqual(manifest.read(run)["log_sha256"], hashlib.sha256(log.read_bytes()).hexdigest())

    def test_legacy_custom_log_can_only_halt(self):
        run = "20261220T120043Z-P1-test-legacy"
        manifest.write(good() | {"run_id": run, "status": "running", "started_at": manifest.now(), "exit_code": None})
        log = manifest.OUT / "old-custom.log"
        log.write_text("inner step\nexit code 0\n")
        self.assertNotEqual(quiet(manifest.main, ["end", run, "--log", str(log)]), 0)
        self.assertEqual(quiet(manifest.main, ["halt", run, "--log", str(log)]), 1)
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped", "--log", str(log)]), 0)
        m = manifest.read(run)
        self.assertEqual((m["status"], m["log_sha256"]), ("halted", hashlib.sha256(log.read_bytes()).hexdigest()))
        for key in ("exit_code", "wall_seconds", "gpu_hours", "cpu_core_hours"):
            self.assertIsNone(m[key])

    def test_inner_exit_line_cannot_finish_a_run(self):
        run = "20261220T120033Z-P1-test-inner"
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run, "--heavy"), 0)
        self.log(run, "inner step\nexit code 0\n")
        for marker in (None, "another-run 0\n", f"{run} 0", f"{run} 1\n"):
            with self.subTest(marker=marker):
                if marker:
                    manifest.path_of(run).with_name(".exit").write_text(marker)
                self.assertEqual(quiet(manifest.main, ["end", run]), 3)
                self.assertEqual(manifest.running_heavy("P1"), [run])
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped"]), 0)
        self.assertIsNone(manifest.read(run)["exit_code"])

    def test_only_the_new_log_bound_at_begin_can_finish(self):
        run = "20261220T120034Z-P1-test-custom"
        other = manifest.OUT / "other.log"
        custom = manifest.OUT / "custom.log"
        other.write_text("unrelated\nexit code 0\n")
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run, "--log", str(other)), 1)
            self.assertEqual(self.begin(run, "--log", str(custom)), 0)
            self.assertEqual(self.begin("20261220T120041Z-P1-test-other", "--log", str(custom)), 1)
        manifest.path_of(run).with_name(".exit").write_text(f"{run} 0\n")
        other.touch()
        self.assertEqual(quiet(manifest.main, ["end", run, "--log", str(other)]), 1)
        custom.write_text("ours\nexit code 0\n")
        self.assertEqual(quiet(manifest.main, ["abandon", run]), 1)
        self.assertEqual(quiet(manifest.main, ["end", run, "--log", str(custom)]), 0)
        self.assertEqual(manifest.read(run)["last_line"], "ours")
        self.assertNotIn(str(custom), json.dumps(manifest.read(run)))

    def test_no_default_log_does_not_allow_another_runs_log(self):
        run = "20261220T120035Z-P1-test-default"
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run), 0)
        other = manifest.OUT / "other.log"
        other.write_text("unrelated\nexit code 0\n")
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped", "--log", str(other)]), 1)
        manifest.path_of(run).with_name(".exit").write_text(f"{run} 0\n")
        self.assertEqual(quiet(manifest.main, ["end", run, "--log", str(other)]), 1)
        self.assertEqual(manifest.read(run)["status"], "running")

    def test_future_log_cannot_charge_hours(self):
        run = "20261220T120036Z-P1-test-future"
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run), 0)
        self.log(run, "done\nexit code 0\n", 0)
        end = (datetime.now() + timedelta(hours=5)).timestamp()
        os.utime(manifest.OUT / "logs" / f"{run}.log", (end, end))
        self.assertEqual(quiet(manifest.main, ["end", run]), 1)
        self.assertEqual(manifest.read(run)["status"], "running")
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped"]), 0)

    def test_bad_legacy_jobs_cannot_charge_hours(self):
        run = "20261220T120037Z-P1-test-jobs"
        with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
            self.assertEqual(self.begin(run), 0)
        self.log(run, "done\nexit code 0\n", 0)
        m = manifest.read(run)
        for jobs in ("0", "-1", "two"):
            with self.subTest(jobs=jobs):
                manifest.write(m | {"env": {"JOBS": jobs}})
                self.assertEqual(quiet(manifest.main, ["end", run]), 1)
                self.assertEqual(manifest.read(run)["status"], "running")

    def test_complete_log_must_use_end(self):
        run = "20261220T120019Z-P2-test-complete"
        self.assertEqual(self.begin(run, "--heavy"), 0)
        self.log(run, "actual failure\nexit code 1\n", 1)
        self.assertEqual(quiet(manifest.main, ["abandon", run]), 1)
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped"]), 1)
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped", "--no-log"]), 1)
        other = manifest.OUT / "partial"
        other.write_text("unrelated log")
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped", "--log", str(other)]), 1)
        other.write_text("unrelated log\nexit code 0\n")
        self.assertEqual(quiet(manifest.main, ["end", run, "--log", str(other)]), 1)
        self.assertEqual(manifest.read(run)["status"], "running")
        self.assertEqual(quiet(manifest.main, ["end", run]), 0)
        self.assertEqual(manifest.read(run)["status"], "failed")

    def test_begin_refuses_an_older_log(self):
        run = "20261220T120029Z-P2-test-older"
        self.log(run, "old result\nexit code 0\n")
        self.assertEqual(self.begin(run), 1)
        self.assertFalse(manifest.path_of(run).exists())

    def test_a_log_from_the_kernels_last_tick_counts(self):
        run = "20261220T120030Z-P2-test-tick"
        self.assertEqual(self.begin(run), 0)
        self.log(run, "exit code 0\n", 0)
        begun = datetime.fromisoformat(manifest.read(run)["started_at"].replace("Z", "+00:00")).timestamp()
        os.utime(manifest.OUT / "logs" / f"{run}.log", (begun - 0.004,) * 2)
        self.assertEqual(quiet(manifest.main, ["end", run]), 0)
        m = manifest.read(run)
        self.assertEqual((m["wall_seconds"], m["ended_at"]), (0, m["started_at"]))

    def test_a_stuck_sampler_is_refused_in_time(self):
        run = "20261220T120031Z-P2-test-stuck"
        self.assertEqual(self.begin(run), 0)
        self.log(run, "exit code 0\n", 0)
        with mock.patch.object(manifest, "PATIENCE", 0.2), mock.patch.object(manifest, "sampling", return_value=True):
            self.assertEqual(quiet(manifest.main, ["end", run]), 3)
        self.assertEqual(manifest.read(run)["status"], "running")

    def test_the_documented_start_does_nothing_after_a_refusal(self):
        rfc = (ROOT / "rfcs/0016-operations-and-provenance.md").read_text()
        run = "20261220T120032Z-P1-test-twice"
        self.log(run, "OLD\nexit code 0\n")
        for text in (rfc, manifest.__doc__):
            start = text[text.index("mkdir -p"):].split("\n\n")[0].split("```")[0]
            start = (start.replace("python3 tools/", f"{sys.executable} {ROOT}/tools/").replace("<step>", "test")
                     .replace("<sha>", self.fork).replace("[--heavy] [--secret-log]", "")
                     .replace("<command>", "echo NEW; true && echo MORE"))
            out = subprocess.run(["sh", "-c", start], env=dict(os.environ, ID=run, NEMOFLASH_OUT=str(manifest.OUT)),
                                 capture_output=True, text=True)
            self.assertIn('-- sh -c "$CMD"', start)
            self.assertNotEqual(out.returncode, 0)
            self.assertNotIn("started", out.stdout)
            self.assertIn("exists", out.stderr)
            self.assertEqual((manifest.OUT / "logs" / f"{run}.log").read_text(), "OLD\nexit code 0\n")
            self.assertFalse(manifest.path_of(run).exists())

    def test_documented_wrappers_record_the_outer_code(self):
        rfc = (ROOT / "rfcs/0016-operations-and-provenance.md").read_text()
        for i, text in enumerate((rfc, manifest.__doc__)):
            run = f"20261220T12005{i}Z-P1-test-wrapper"
            with mock.patch.object(manifest, "hardware", return_value=good()["hardware"]):
                self.assertEqual(self.begin(run), 0)
            wrapper = text[text.index("nohup sh -c"):].split("2>&1 &")[0] + "2>&1"
            log = manifest.OUT / "logs" / f"{run}.log"
            log.parent.mkdir(exist_ok=True)
            subprocess.run(["sh", "-c", wrapper], check=True,
                           env=dict(os.environ, NEMOFLASH_OUT=str(manifest.OUT), LOG=str(log), ID=run,
                                    CMD="true && echo exit code 0; exit 17"))
            self.assertEqual(manifest.path_of(run).with_name(".exit").read_text(), f"{run} 17\n")
            self.assertEqual(quiet(manifest.main, ["end", run]), 0)
            m = manifest.read(run)
            self.assertEqual((m["status"], m["exit_code"], m["last_line"]), ("failed", 17, "exit code 0"))

    def test_log_predating_run_cannot_complete_it_or_block_recovery(self):
        run = "20261220T120025Z-P2-test-stale"
        self.assertEqual(self.begin(run, "--heavy"), 0)
        self.log(run, "stale result\nexit code 0\n", 0)
        begun = datetime.fromisoformat(manifest.read(run)["started_at"].replace("Z", "+00:00")).timestamp()
        for before in (begun - 0.1, 1):
            os.utime(manifest.OUT / "logs" / f"{run}.log", (before, before))
            self.assertEqual(quiet(manifest.main, ["end", run]), 1)
        self.assertEqual(quiet(manifest.main, ["halt", run, "--confirmed-stopped"]), 0)
        self.assertEqual(manifest.read(run)["status"], "halted")
        self.assertIn("log predates run", manifest.read(run)["notes"])

    def test_charge_the_allocation_at_begin(self):
        run = "20261220T120020Z-P2-test-allocation"
        env = dict(SLURM_CPUS_ON_NODE="64", SLURM_CPUS_PER_TASK="8", JOBS="12")
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(os, "cpu_count", return_value=192):
            self.assertEqual(self.begin(run), 0)
        self.log(run, "real status\nexit code 0\n", 0)
        start = datetime.fromisoformat(manifest.read(run)["started_at"].replace("Z", "+00:00"))
        end = (start + timedelta(seconds=28)).timestamp()
        os.utime(manifest.OUT / "logs" / f"{run}.log", (end, end))
        with mock.patch.dict(os.environ, {"SLURM_CPUS_ON_NODE": "192"}), \
                mock.patch.object(manifest, "datetime", wraps=datetime) as clock:
            clock.now.return_value = start + timedelta(hours=5)
            self.assertEqual(quiet(manifest.main, ["end", run]), 0)
        m = manifest.read(run)
        hw = m["hardware"]
        self.assertEqual((hw["cores"], hw["allocated_cpus"], hw["cpu_count_source"]), (192, 64, "SLURM_CPUS_ON_NODE"))
        self.assertEqual((m["wall_seconds"], m["cpu_core_hours"]), (28.0, 0.498))
        self.assertEqual(m["ended_at"], manifest.stamp(start + timedelta(seconds=28)))
        hw.pop("cpu_count_source")
        self.assertTrue(manifest.validate(m))

    def test_cpu_count_sources(self):
        for key in ("SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE", "SLURM_CPUS_PER_TASK"):
            with mock.patch.dict(os.environ, {key: "32"}, clear=True):
                self.assertEqual(manifest.cpu_allocation(), (32, key))
        with mock.patch.dict(os.environ, {"JOBS": "128"}, clear=True), \
                mock.patch.object(os, "sched_getaffinity", return_value=set(range(23))):
            self.assertEqual(manifest.cpu_allocation(), (23, "affinity"))
        for raw in ("64(x2)", "-1", "", "two", "0"):
            with mock.patch.dict(os.environ, {"SLURM_CPUS_ON_NODE": raw}, clear=True):
                self.assertEqual(self.begin("20261220T120021Z-P2-test-invalid"), 1)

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
        self.assertTrue(out.getvalue().strip().endswith("| 0 | 2 |"))

    def test_cost_refuses_negative_time_or_hours(self):
        for field in ("wall_seconds", "gpu_hours", "cpu_core_hours"):
            (manifest.OUT / "record.json").write_text(json.dumps(good() | {field: -1}))
            with self.subTest(field=field), contextlib.redirect_stdout(io.StringIO()) as table, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(manifest.main(["cost", str(manifest.OUT)]), 1)
                self.assertEqual(table.getvalue(), "")
                self.assertIn(field, err.getvalue())

    def test_cost_counts_the_same_archived_run_once(self):
        run = good()
        live = manifest.path_of(run["run_id"])
        live.parent.mkdir(parents=True)
        live.write_text(json.dumps(run))
        archive = manifest.OUT / "archived"
        archive.mkdir()
        saved = archive / (run["run_id"] + ".json")
        # A redacted path does not change the accounting.
        saved.write_text(json.dumps(run | {"cwd": "/redacted"}))
        cmd = ["cost", str(manifest.OUT / "runs"), str(archive)]
        with contextlib.redirect_stdout(io.StringIO()) as table:
            self.assertEqual(manifest.main(cmd), 0)
        self.assertIn("| all | all | all | 1 | 0.8 |", table.getvalue())

        for change in ({"gpu_hours": 42}, {"wall_seconds": 1.0}, {"hardware": run["hardware"] | {"allocated_cpus": 1}}):
            saved.write_text(json.dumps(run | change))
            with self.subTest(change=change), contextlib.redirect_stdout(io.StringIO()) as table, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(manifest.main(cmd), 1)
            self.assertEqual(table.getvalue(), "")
            self.assertIn(run["run_id"], err.getvalue())

    def test_new_id(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            manifest.main(["id", "--machine", "P1", "--step", "commit", "--target", "ultra-bf16"])
        run_id = out.getvalue().strip()
        self.assertRegex(run_id, json.loads(manifest.SCHEMA.read_text())["properties"]["run_id"]["pattern"])
        self.assertTrue(run_id.endswith("-P1-commit-ultra-bf16"))


if __name__ == "__main__":
    unittest.main()
