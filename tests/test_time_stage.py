"""Use tiny local processes to exercise the actual timing and manifest path."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import one_request as audit
import time_stage


class Stage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.d = self.base / "operator"
        self.d.mkdir()
        self.stage = "control"
        self.cmd = [sys.executable, "-c", "import sys; sys.stderr.write('first\\n'); print('last', end='')"]
        self.ident = "20261221T090000Z-P1-control-synthetic"
        self.live = self.base / "runs" / self.ident / "MANIFEST.json"
        self.live.parent.mkdir(parents=True)
        # Expose python3 for the setup fixture, but no host nvidia-smi.
        (self.base / "python3").symlink_to(sys.executable)
        path = mock.patch.dict(os.environ, PATH=str(self.base))
        path.start()
        self.addCleanup(path.stop)

    def begin(self, step="other"):
        m = audit.read(next((ROOT / "tests/fixtures/manifests").glob("*-P1-commit-ultra-bf16.json")))
        m["hardware"]["gpus"] = []
        m.update(run_id=self.ident, step=step, cwd=str(self.base), started_at=audit.manifest.now(),
                 command=self.cmd, status="running", last_line=None, exit_code=None, inputs=[],
                 env=audit.manifest.environment(), wall_seconds=None, ended_at=None, log_sha256=None,
                 peak_rss_bytes=None, peak_hbm_bytes=None)
        self.live.write_text(json.dumps(m))
        log = (self.base if step in ("setup", "prove") else self.d) / f"{self.stage}.log"
        self.live.with_name(".log-path").write_text(str(log))

    def capture(self, code, *options):
        cli = [sys.executable, str(ROOT / "tools/time_stage.py"), str(self.d), self.stage, self.ident,
               *options, "--", *self.cmd]
        result = subprocess.run(cli, cwd=self.base, capture_output=True, text=True,
                                env=dict(os.environ, NEMOFLASH_OUT=str(self.base)), timeout=20)
        self.assertEqual(code, result.returncode, result.stdout + result.stderr)
        return result

    def test_command_log_and_sidecar(self):
        self.begin()
        self.capture(0)
        m = audit.read(self.live)
        self.assertEqual(m, audit.read(self.d / "control.json"))
        self.assertEqual(audit.log(self.d, "control", m), ["first", "last"])
        start, end = audit.process_interval(self.d / "control.timing.json", m, audit.timestamp(m, "started_at"),
                                            audit.timestamp(m, "ended_at"))
        self.assertGreater(end, start)
        self.assertEqual(m["exit_code"], 0)
        self.assertEqual(self.live.with_name(".exit").read_text(), f"{self.ident} 0\n")
        self.assertLessEqual((end - start) / 1e9, m["wall_seconds"] + 0.05)

    def test_missing_executable_abandons_reservation(self):
        self.cmd = [str(self.base / "missing")]
        self.begin()
        self.capture(3)
        m = audit.read(self.live)
        self.assertEqual((m["status"], m["exit_code"], audit.manifest.validate(m)), ("abandoned", None, []))
        self.assertIsNotNone(m["ended_at"])
        self.assertFalse(self.live.with_name(".exit").exists())

    def test_capture_requires_the_bound_log_before_launch(self):
        self.begin()
        self.live.with_name(".log-path").write_text(str(self.d / "other.log"))
        self.capture(3)
        self.assertFalse(any(self.d.iterdir()))
        self.assertEqual(audit.read(self.live)["status"], "running")

    def test_cpu_command_survives_a_sampler_tick(self):
        # Hold the child open until the sampler has actually observed it.
        self.cmd = [sys.executable, "-c", """import json, sys, time
for _ in range(500):
    with open(sys.argv[1]) as f:
        if json.load(f)["peak_rss_bytes"] is not None:
            break
    time.sleep(0.01)
else:
    sys.exit(1)
""", str(self.live)]
        self.begin()
        self.capture(0)
        m = audit.read(self.live)
        self.assertGreater(m["peak_rss_bytes"], 0)
        self.assertIsNone(m["peak_hbm_bytes"])

    def test_a_failed_sampler_leaves_no_done_run(self):
        self.begin()
        real = subprocess.Popen

        class Sampler:
            def __init__(self, *a, **k): pass
            def wait(self): return 1

        def popen(command, **options):
            return Sampler() if "watch" in command else real(command, **options)

        old = os.getcwd()
        os.chdir(self.base)
        self.addCleanup(os.chdir, old)
        with mock.patch.object(time_stage.manifest, "OUT", self.base), \
             mock.patch.object(time_stage.subprocess, "Popen", popen), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "incomplete capture"):
            time_stage.capture(self.d, self.stage, self.ident, self.cmd)
        m = audit.read(self.live)
        self.assertEqual((m["status"], m["exit_code"], audit.manifest.validate(m)), ("halted", 0, []))
        self.assertIn("the sampler ended with 1", m["notes"])
        self.assertTrue(m["sampling_incomplete"])
        self.assertEqual(audit.read(self.d / "control.json"), m)
        self.assertEqual(audit.read(self.d / "control.timing.json")["exit_code"], 0)

    def test_changed_environment_is_refused(self):
        self.begin()
        with mock.patch.dict(os.environ, PLANNERS=os.environ.get("PLANNERS", "") + "1"):
            self.assertIn("environment differs", self.capture(3).stderr)
        self.assertFalse(any(self.d.iterdir()))

    def test_cpu_count_and_source_must_match_begin(self):
        self.begin()
        m = audit.read(self.live)
        for count, source in ((32, "SLURM_CPUS_ON_NODE"), (64, "affinity")):
            m["hardware"].update(allocated_cpus=count, cpu_count_source=source)
            self.live.write_text(json.dumps(m))
            with mock.patch.dict(os.environ, SLURM_CPUS_ON_NODE="64"):
                self.assertIn("CPU allocation differs", self.capture(3).stderr)
            self.assertFalse(any(self.d.iterdir()))

    def test_heavy_stages_need_both_marks(self):
        for stage in ("setup", "prove"):
            self.stage = stage
            self.begin(stage)
            m = audit.read(self.live)
            for missing in ("heavy", "secret_log"):
                self.live.write_text(json.dumps(m | {missing: False}))
                result = self.capture(3, "--private-log", str(self.base / "private.log"))
                self.assertIn("--heavy and --secret-log", result.stderr)
        self.assertFalse((self.base / "private.log").exists())

    def test_writer_output_is_bound(self):
        output = self.d / "control-replies"
        self.cmd = [sys.executable, "-c", "import sys; open(sys.argv[1], 'w').write('reply')", str(output)]
        self.begin()
        self.capture(0)
        self.assertEqual(audit.read(self.live)["outputs"],
                         [dict(name=str(output), kind="other", sha256=audit.sha(output))])

    def test_missing_writer_output_halts_the_run(self):
        self.cmd.append(str(self.d / "control-replies"))
        self.begin()
        self.assertIn("the writer left no replies", self.capture(3).stderr)
        self.assertEqual(audit.read(self.live)["status"], "halted")

    def test_a_manifest_without_outputs_still_binds_the_replies(self):
        output = self.d / "control-replies"
        self.cmd = [sys.executable, "-c", "import sys; open(sys.argv[1], 'w').write('reply')", str(output)]
        self.begin()
        m = audit.read(self.live)
        del m["outputs"]
        self.live.write_text(json.dumps(m))
        self.capture(0)
        self.assertEqual(audit.read(self.live)["outputs"][0]["sha256"], audit.sha(output))

    def test_interruption_after_exit_before_evidence_cannot_be_closed_as_done(self):
        self.begin()
        old = os.getcwd()
        os.chdir(self.base)
        self.addCleanup(os.chdir, old)
        with mock.patch.object(time_stage.manifest, "OUT", self.base), \
                mock.patch.dict(os.environ, NEMOFLASH_OUT=str(self.base)), \
                mock.patch.object(time_stage, "save", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            time_stage.capture(self.d, self.stage, self.ident, self.cmd)
        self.assertFalse((self.d / "control.timing.json").exists())
        with mock.patch.object(audit.manifest, "OUT", self.base), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.manifest.main(["abandon", self.ident]), 1)
            self.assertEqual(audit.manifest.main(["end", self.ident, "--log", str(self.d / "control.log")]), 1)
        m = audit.read(self.live)
        self.assertEqual((m["status"], m["exit_code"], audit.manifest.validate(m)), ("halted", 0, []))
        self.assertIn("incomplete capture", m["notes"])

    def test_a_halted_run_cannot_be_ended_as_done(self):
        self.begin()
        m = audit.read(self.live) | dict(status="halted")
        self.live.write_text(json.dumps(m))
        log = self.base / "control.log"
        log.write_text("fine\nexit code 0\n")
        result = subprocess.run([sys.executable, str(ROOT / "tools/manifest.py"), "end", self.ident, "--log", str(log)],
                                capture_output=True, text=True, env=dict(os.environ, NEMOFLASH_OUT=str(self.base)))
        self.assertEqual(result.returncode, 1)
        self.assertIn("already ended as halted", result.stderr)
        self.assertEqual(audit.read(self.live), m)

    def test_failure_retains_the_exit_code_and_last_line(self):
        self.cmd[-1] = "print('NO (synthetic)'); raise SystemExit(2)"
        self.begin()
        self.capture(2)
        m = audit.read(self.live)
        self.assertEqual((m["status"], m["last_line"], m["exit_code"]), ("failed", "NO (synthetic)", 2))
        self.assertEqual(audit.read(self.d / "control.timing.json")["exit_code"], 2)

    def test_refuse_different_invocation_and_reusing_an_existing_log(self):
        self.begin()
        self.cmd.append("other")
        self.capture(3)
        self.assertFalse(any(self.d.iterdir()))
        self.cmd.pop()
        log = self.d / "control.log"
        log.write_text("existing control")
        self.capture(3)
        self.assertEqual(log.read_text(), "existing control")
        self.assertEqual(audit.read(self.live)["status"], "running")

    def test_existing_verify_stderr_leaves_log_unopened(self):
        self.stage = "verify"
        trusted = self.base / "trusted"
        self.cmd = audit.verifier_command(self.d, trusted)
        self.begin("verify")
        stderr = self.d / "verify.stderr"
        stderr.write_text("earlier check")
        old = os.getcwd()
        os.chdir(self.base)
        self.addCleanup(os.chdir, old)
        with mock.patch.object(audit.manifest, "OUT", self.base), \
                mock.patch.object(audit, "inventory", return_value=("stamp", {})):
            with self.assertRaisesRegex(ValueError, "stage already recorded"):
                time_stage.capture(self.d, self.stage, self.ident, self.cmd, trusted=trusted)
            self.assertEqual(stderr.read_text(), "earlier check")
            self.assertFalse((self.d / "verify.log").exists())
            self.assertEqual(audit.manifest.main(["abandon", self.ident]), 0)

    def test_operator_path_alias_is_refused_before_capture(self):
        self.begin()
        alias = self.base / "alias"
        alias.symlink_to(self.d, target_is_directory=True)
        self.d = alias
        self.assertIn("canonical absolute", self.capture(3).stderr)
        self.assertFalse((alias / "control.log").exists())

    def test_converted_stage_needs_an_explicit_opt_in(self):
        self.begin()
        self.capture(3, "--rescaled-ultra")
        m = audit.read(self.live)
        m["model"]["weights"] = "converted"
        self.live.write_text(json.dumps(m))
        self.capture(3)
        self.assertFalse((self.d / "control.log").exists())
        self.capture(0, "--rescaled-ultra")
        self.assertEqual(audit.read(self.d / "control.json")["model"], audit.expected_model(True))

    def test_rescaled_setup_rejects_the_original_pin_even_if_renamed(self):
        self.stage = "setup"
        pin = self.base / "derived.sha256"
        pin.write_bytes(audit.manifest.PIN.read_bytes())
        self.cmd = ["python3", "run/setup.py", str(self.base / "checkpoint"), "/keys", "/site", "--pinned", str(pin)]
        self.begin("setup")
        m = audit.read(self.live)
        m["model"]["weights"] = "converted"
        self.live.write_text(json.dumps(m))
        private = self.base / "setup.log"
        result = self.capture(3, "--private-log", str(private), "--rescaled-ultra")
        self.assertIn("wrong RFC 0018 derived manifest", result.stderr)
        self.assertFalse(private.exists())
        self.assertEqual(audit.read(self.live)["inputs"], [])

    def test_ultra_files_capture_requires_the_same_choice(self):
        flag, rescaled = "--ultra-files", "--rescaled-ultra"
        self.begin()
        self.capture(3, rescaled, flag)
        self.stage = "setup"
        pin = self.base / "derived.sha256"
        pin.write_bytes(audit.manifest.PIN.read_bytes())
        private = self.base / "setup.log"
        cmd = ["python3", "run/setup.py", str(self.base / "checkpoint"), "/keys", "/site", "--pinned", str(pin),
               "--mark", "/marks", "--log", "/log"]
        for suffix, options, code in (([], [rescaled, flag], 3), ([flag], [rescaled], 3), ([flag], [flag], 3),
                                      ([flag], [rescaled, flag, flag], 3), ([flag, flag], [rescaled, flag], 3),
                                      ([flag + "=1"], [rescaled, flag], 3), ([flag], [rescaled, flag + "=1"], 2),
                                      ([flag], [rescaled, "--ultra-f"], 2), ([flag], [rescaled, flag], 3)):
            self.cmd = cmd + suffix
            self.begin("setup")
            m = audit.read(self.live)
            m["model"]["weights"] = "converted"
            self.live.write_text(json.dumps(m))
            result = self.capture(code, "--private-log", str(private), *options)
            self.assertEqual("wrong RFC 0018 derived manifest" in result.stderr,
                             suffix == [flag] and options == [rescaled, flag])
            self.assertFalse(private.exists())
            self.assertEqual(audit.read(self.live)["inputs"], [])

    def test_rescaled_setup_requires_a_new_site(self):
        self.stage = "setup"
        private = self.base / "setup.log"
        site = self.base / "existing-site"
        self.cmd = ["python3", "run/setup.py", str(self.base / "checkpoint"), "/keys", str(site),
                    "--pinned", str(self.base / "derived.sha256")]
        self.begin("setup")
        plain = audit.read(self.live)
        plain["model"]["weights"] = "converted"
        site.symlink_to("missing")
        for broken_link in (True, False):
            if not broken_link:
                site.unlink()
                site.mkdir()
            for extra, options in (([], []), (["--ultra-files", "--log", "/log", "--mark", "/marks"], ["--ultra-files"])):
                command = self.cmd + extra
                self.live.write_text(json.dumps(plain | {"command": command}))
                with mock.patch.object(self, "cmd", command):
                    result = self.capture(3, "--private-log", str(private), "--rescaled-ultra", *options)
                self.assertIn("expected a fresh site for this setup", result.stderr)
                self.assertFalse(private.exists())
                self.assertEqual(audit.read(self.live)["inputs"], [])
        command = [*self.cmd[:4], str(self.base / "missing/../existing-site"), *self.cmd[5:]]
        self.live.write_text(json.dumps(plain | {"command": command}))
        with mock.patch.object(self, "cmd", command):
            result = self.capture(3, "--private-log", str(private), "--rescaled-ultra")
        self.assertIn("expected a fresh site for this setup", result.stderr)

    def test_setup_records_the_actual_pin_and_keeps_log_separate(self):
        self.stage = "setup"
        script = self.base / "run/setup.py"
        script.parent.mkdir()
        script.write_text("print('synthetic setup only')\n")
        pin = self.base / audit.manifest.PIN.name
        self.cmd = ["python3", "run/setup.py", "/checkpoint", "/keys", "/site", "--pinned", str(pin)]
        self.begin("setup")
        pin.write_text("wrong bytes")
        private = self.base / "setup.log"
        self.capture(3, "--private-log", str(private))
        self.assertFalse(private.exists())
        pin.write_bytes(audit.manifest.PIN.read_bytes())
        self.capture(3, "--private-log", str(self.d / "setup.log"))
        private.write_text("an earlier try")
        self.capture(3, "--private-log", str(private))
        self.assertEqual(audit.read(self.live)["inputs"], [])
        private.unlink()
        self.capture(0, "--private-log", str(private))
        self.assertEqual(audit.read(self.live)["inputs"],
                         [dict(name=str(pin), kind="other", sha256=audit.sha(audit.manifest.PIN))])
        self.assertFalse((self.d / "setup.log").exists())
        self.assertTrue(private.is_file())


if __name__ == "__main__":
    unittest.main()
