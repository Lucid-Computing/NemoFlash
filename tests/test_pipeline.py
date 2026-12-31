"""tools/pipeline.py (RFC 0016 §2, §4, §5; tracker issue #19).

The table is consistent; status comes from manifests alone; heavy steps need --confirm; a step's
needs gate it; a light step runs end to end under the manifest contract in a temporary folder;
flip writes a copy with one byte changed; ops/RUNBOOKS.md is the table's output. No upstream code runs.
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import manifest  # noqa: E402
import pipeline  # noqa: E402


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = pipeline.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def fake(run_id, status="done", exit_code=0, started="2027-01-15T08:15:00Z"):
    return {"schema_version": 1, "run_id": run_id, "status": status, "exit_code": exit_code, "started_at": started}


class Table(unittest.TestCase):
    def test_consistent(self):
        self.assertEqual(pipeline.check_table(), [])

    def test_m3_order_is_rfc0016s(self):
        # RFC 0016 §4: R0 -> R1 -> R2 -> R3 -> R4 (0-3) -> R5 -> R4 (5-6) -> R6 -> R8 -> the flip.
        order = [s.runbook for s in pipeline.steps("m3")]
        first = {rb: order.index(rb) for rb in ("R0", "R1", "R2", "R3", "R5", "R6", "R8")}
        self.assertEqual(sorted(first, key=first.get), ["R0", "R1", "R2", "R3", "R5", "R6", "R8"])
        names = [s.name for s in pipeline.steps("m3")]
        self.assertLess(names.index("r4-keep"), names.index("r5-setup"))
        self.assertLess(names.index("r5-setup"), names.index("r4-keep-records"))
        self.assertEqual(names[-1], "flip-check")

    def test_full_size_steps_are_heavy(self):
        # AGENTS.md rule 5: route 5, a commit, a planning run and a Lean keep start only when named.
        for target in pipeline.STEPS:
            for s in pipeline.steps(target):
                if s.step in ("plan", "lean-keep", "klq", "klr", "setup", "convert", "serve", "lean-build") or s.name == "route5-super":
                    self.assertTrue(s.heavy, pipeline.ident(s))

    def test_site_and_secret_steps_have_secret_logs(self):
        for s in pipeline.steps("m3"):
            if s.runbook in ("R5", "R6"):
                self.assertTrue(s.secret_log, pipeline.ident(s))

    def test_render_marks_missing_words(self):
        command, missing = pipeline.render("python3 run/kit.py plan {pk} --spec {spec}", {"pk": "out/pk/u"})
        self.assertEqual(command, "python3 run/kit.py plan out/pk/u --spec <spec>")
        self.assertEqual(missing, ["spec"])

    def test_runbooks_file_is_the_tables(self):
        self.assertEqual((ROOT / "ops" / "RUNBOOKS.md").read_text(), pipeline.runbooks(),
                         "ops/RUNBOOKS.md is stale: python3 tools/pipeline.py runbooks > ops/RUNBOOKS.md")


class Status(unittest.TestCase):
    def test_from_manifests(self):
        ms = [fake("20270115T081500Z-P1-r0-check"), fake("20270115T081500Z-P2-r0-check"),
              fake("20270115T090000Z-P1-r1-build", "failed", 2)]
        st = {pipeline.ident(s): x for s, x in pipeline.statuses("m3", ms)}
        self.assertEqual(st["P1:r0-check"], "done")
        self.assertEqual(st["P1:r1-build"], "failed")
        self.assertEqual(st["P1:pin-check"], "ready")      # needs P1:r0-check only
        self.assertEqual(st["P1:r2-convert"], "blocked")   # needs the build
        self.assertEqual(st["P2:r4-lean-build"], "ready")

    def test_latest_manifest_wins(self):
        ms = [fake("20270115T081500Z-P1-r0-check", "failed", 1, "2027-01-15T08:15:00Z"),
              fake("20270115T091500Z-P1-r0-check", "done", 0, "2027-01-15T09:15:00Z")]
        st = {pipeline.ident(s): x for s, x in pipeline.statuses("m3", ms)}
        self.assertEqual(st["P1:r0-check"], "done")

    def test_resume_uses_instant_not_timestamp_spelling(self):
        halted = fake("20270115T081500Z-P1-r0-check", "halted", None)
        resumed = fake("20270115T081501Z-P1-r0-check", started="2027-01-15T08:15:00.500Z")
        step = pipeline.find("m3", "P1:r0-check")
        self.assertEqual(pipeline.state(step, [halted, resumed]), "done")
        halted["started_at"] = "2027-01-15T09:15:00+01:00"
        self.assertEqual(pipeline.state(step, [resumed, halted]), "done")

    def test_done_needs_exit_zero(self):
        st = {pipeline.ident(s): x for s, x in pipeline.statuses("m3", [fake("20270115T081500Z-P1-r0-check", "done", 3)])}
        self.assertEqual(st["P1:r0-check"], "failed")


class Run(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.saved = pipeline.OUT, manifest.OUT
        pipeline.OUT = manifest.OUT = self.out
        self.light = pipeline.Step("echo", "test", "P3", "test", False, (), "echo {word}", "-", "ok", "-", "-", "M0", 19)
        self.heavy = pipeline.Step("big", "test", "P3", "test", True, ("P3:echo",), "echo big", "-", "big", "-", "-", "M0", 19)
        pipeline.STEPS["selftest"] = [self.light, self.heavy]
        # The machine that runs the tests may have swap, which the schema refuses on a real run.
        real = manifest._meminfo
        patch = mock.patch.object(manifest, "_meminfo", lambda key: 0 if key == "SwapTotal" else real(key))
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        pipeline.OUT, manifest.OUT = self.saved
        pipeline.STEPS.pop("selftest", None)
        self.tmp.cleanup()

    def site(self):
        p = self.out / "site.json"
        p.write_text(json.dumps({"word": "ok"}))
        return str(p)

    def test_light_step_end_to_end(self):
        # The parser's choices were fixed at import; call cmd_run directly with a namespace.
        a = type("A", (), dict(target="selftest", step="P3:echo", site=self.site(), fork_commit="a" * 40,
                               confirm=None, resumes=None, cwd=None, wait=True))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = pipeline.cmd_run(a)
        self.assertEqual(rc, 0)
        (m,) = [json.loads(p.read_text()) for p in (self.out / "runs").glob("*/MANIFEST.json")]
        self.assertEqual((m["status"], m["exit_code"], m["last_line"], m["milestone"]), ("done", 0, "ok", "M0"))
        self.assertEqual(manifest.validate(m), [])
        st = {pipeline.ident(s): x for s, x in pipeline.statuses("selftest", pipeline.manifests())}
        self.assertEqual(st, {"P3:echo": "done", "P3:big": "ready"})

    def test_working_directory_checked_before_begin_and_recorded(self):
        a = type("A", (), dict(target="selftest", step="P3:echo", site=self.site(), fork_commit="a" * 40,
                               confirm=None, resumes=None, cwd=str(self.out / "missing"), wait=True))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for path in (self.out / "missing", self.out / "site.json"):
                a.cwd = str(path)
                self.assertEqual(pipeline.cmd_run(a), 3)
                self.assertFalse((self.out / "runs").exists())
            a.cwd = str(self.out)
            self.assertEqual(pipeline.cmd_run(a), 0)
        m, = pipeline.manifests()
        self.assertEqual(m["cwd"], str(self.out.resolve()))

    def test_exit_without_trailing_newline(self):
        pipeline.STEPS["selftest"][0] = pipeline.Step("echo", "test", "P3", "test", False, (),
                                                     "printf partial; exit 17", "-", "-", "-", "-", "M0", 19)
        a = type("A", (), dict(target="selftest", step="P3:echo", site=None, fork_commit="b" * 40,
                               confirm=None, resumes=None, cwd=None, wait=True))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.cmd_run(a), 17)
        m, = [json.loads(p.read_text()) for p in (self.out / "runs").glob("*/MANIFEST.json")]
        self.assertEqual((m["status"], m["exit_code"], m["last_line"]), ("failed", 17, "partial"))

    def test_heavy_needs_confirm_and_needs(self):
        a = type("A", (), dict(target="selftest", step="P3:big", site=self.site(), fork_commit="a" * 40,
                               confirm=None, resumes=None, cwd=None, wait=True))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(pipeline.cmd_run(a), 1)        # blocked: P3:echo not done
        (self.out / "runs" / "x").mkdir(parents=True)
        (self.out / "runs" / "x" / "MANIFEST.json").write_text(json.dumps(fake("20270115T081500Z-P3-echo")))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(pipeline.cmd_run(a), 1)        # heavy without --confirm
        self.assertIn("--confirm P3:big", err.getvalue())
        self.assertEqual(list((self.out / "runs").glob("*-P3-big")), [])

    def test_refused_begin_leaves_no_run_folder(self):
        with mock.patch.object(manifest, "hardware", return_value={}):
            self.assertEqual(run("run", "echo", "--target", "selftest", "--site", self.site(),
                                 "--fork-commit", "invalid")[0], 1)
        self.assertEqual(list((self.out / "runs").glob("*-P3-echo")), [])

    def test_wait_checks_wrapper_and_sampler_before_end(self):
        hw = dict(machine="P3", cpu="test", cores=2, host_ram_bytes=1000, gpus=[])
        real = subprocess.Popen

        def launch(argv, **kwargs):
            if "watch" in argv:
                return mock.Mock(pid=42, wait=lambda: sampler)
            p = real(argv, **kwargs)
            wait = p.wait
            p.wait = lambda: wait() or wrapper
            return p

        with mock.patch.object(manifest, "hardware", return_value=hw), mock.patch.object(subprocess, "Popen", launch):
            for wrapper, sampler in ((9, 0), (0, 7)):
                with self.subTest(wrapper=wrapper, sampler=sampler):
                    pipeline.OUT = manifest.OUT = self.out / str(wrapper)
                    rc, _, err = run("run", "echo", "--target", "selftest", "--site", self.site(),
                                     "--fork-commit", "a" * 40, "--wait")
                    self.assertEqual(rc, wrapper or sampler, err)
                    m, = pipeline.manifests()
                    if wrapper:
                        self.assertNotEqual(m["status"], "done")
                    else:
                        self.assertTrue(m.get("sampling_incomplete"))
                        self.assertEqual(m["exit_code"], 0)
                        self.assertEqual([state for _, state in pipeline.statuses("selftest", [m])], ["done", "ready"])
                        self.assertIn("sampler", err)
                        self.assertIn("done", err)
                        self.assertIn("dependent steps", err)

    def test_missing_site_word_is_refused(self):
        a = type("A", (), dict(target="selftest", step="P3:echo", site=None, fork_commit="a" * 40,
                               confirm=None, resumes=None, cwd=None, wait=True))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(pipeline.cmd_run(a), 3)


class Flip(unittest.TestCase):
    def test_copy_with_one_byte_changed(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "proof", Path(d) / "proof.flipped"
            src.write_bytes(bytes(range(16)))
            self.assertEqual(run("flip", str(src), str(dst), "--offset", "3")[0], 0)
            a, b = src.read_bytes(), dst.read_bytes()
            self.assertEqual([i for i in range(16) if a[i] != b[i]], [3])
            self.assertEqual(run("flip", str(src), str(dst))[0], 1)            # never overwrites
            self.assertEqual(run("flip", str(src), str(src))[0], 1)

    def test_cli_plan_prints_every_step(self):
        rc, out, _ = run("plan", "--target", "m3")
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("    run "), len(pipeline.steps("m3")))


if __name__ == "__main__":
    unittest.main()
