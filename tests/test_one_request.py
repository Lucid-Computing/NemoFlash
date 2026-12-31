"""Synthetic parser fixtures only. No weights, verifier, keys or proof generation."""
import base64
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import one_request as one


def write(path, value):
    path.write_text(json.dumps(value) + "\n")


class OneRequest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        d, t = self.d, self.t = [Path(tmp.name).resolve() / x for x in ("demo", "client")]
        f = self.folder = d / "proved/verifier"
        for folder in (f / "keep", t / "verifier", t / "text"):
            folder.mkdir(parents=True)
        self.pins = {k: str(i) * 64 for i, k in enumerate(("vk", "model", "safeguards", "text"))}
        write(t / "commitments.json", self.pins)
        self.facts = dict(rows=1024, cards=8, spans=1, slots=112, start=10, extra=23, most=1001,
                          vocabulary=131072, ahead=0, judge=0, bits=["probe_0", "piece"], spec=["4" * 64, "5" * 64])
        write(t / "verifier/facts", self.facts)
        for name in ("constraints", "par", "spec", "proof.thin"):
            (t / "verifier" / name).write_bytes(b"SYNTHETIC")
        (t / "verifier/model").write_text(one.MODEL.read_text().replace("UltraBf16", "SyntheticParserFixture"))
        (t / "text/tokenizer.json").write_text('{"synthetic":true}')
        write(t / "text/chat.json", dict(first=[11, "Q"], reply=[12], blanks=False, start=10, stops=[13], masked=[],
                                         closed=[11, 12, 14], shown=[], rows=131072, most=1001))
        words = ["Qsynthetic-input", "synthetic-output"]
        (t / "text/bytes").write_bytes(b"".join(base64.b64encode(x.encode()) + b" %d\n" % i
                                                for i, x in enumerate(words)))
        (d / "prompt").write_text("synthetic-input\n")
        self.ask = dict(prompt=[10, 11, 0, 12], temperature=0, seed="a" * 64, limit=1, stops=[13])
        write(d / "asked", self.ask)
        for name in ("control-replies", "replies", "requests"):
            write(d / name, self.ask | dict(reply=[1]))
        self.receipt = dict(one.read(d / "requests"), number=39, bits=0, score=[0, 0, 0],
                            receipt="a" * (370 + 7 * 64), opening="b" * (232 + 7 * 64))
        del self.receipt["limit"]
        write(f / "receipts", self.receipt)
        (f / "proof").write_bytes(b"SYNTHETIC - NO PROOF")
        for name in ("weights.proof", "weights.names", "safeguard.proof", "safeguard.names", "weights.id"):
            (f / "keep" / name).write_bytes(b"STUB")
        self.record("setup", ["./fp", "commit", "/keys", "/checkpoint", "/site", "--pinned", one.manifest.PIN], 100)
        self.writer(1)
        self.record("take", ["./fp", "request", "take", t / "text", t / "commitments.json",
                             d / "asked", d / "replies", d / "requests"], 1)
        self.record("prove", ["./fp", "prove", "/site", d / "replies", d / "proved"], 10,
                    f"SYNTHETIC\nproved: {d / 'proved'}")

    def writer(self, count, control_seconds=6):
        for name, output, wall, up, loop in (("control", "control-replies", control_seconds, 3.1, 0.4),
                                             ("run", "replies", 5, 2.5, 0.3)):
            self.record(name, ["./fp", "run", "/site", self.d / "asked", self.d / output], wall,
                        f"SYNTHETIC\nup after {up} s more\nstep 0: 0.0 s, 0 tokens, 1 texts left\n"
                        f"step {count}: {loop} s, {count} tokens, 0 texts left\n"
                        f"Replies in {self.d / output}: 1\nbits of request 1: none set")

    def eight_slots(self):
        self.facts["slots"], self.receipt["number"] = 8, 7
        write(self.t / "verifier/facts", self.facts)
        write(self.folder / "receipts", self.receipt)

    def record(self, name, command, seconds, lines="SYNTHETIC", code=0):
        m = one.read(next((ROOT / "tests/fixtures/manifests").glob("*-P1-commit-ultra-bf16.json")))
        m["hardware"]["gpus"] *= 8
        raw = f"{lines}\nexit code {code}\n".encode()
        (self.d / f"{name}.log").write_bytes(raw)
        order = ["setup", "control", "run", "take", "prove", "verify"]
        if name == "setup":
            m["inputs"] = [{"name": str(one.manifest.PIN), "kind": "other", "sha256": one.sha(one.manifest.PIN)}]
        start = datetime(2027, 1, 15, 8, 15, tzinfo=timezone.utc) + timedelta(minutes=2 * order.index(name))
        m.update(run_id=f"{start:%Y%m%dT%H%M%SZ}-P1-{name}-synthetic",
                 step="other" if name in ("control", "run", "take") else name,
                 started_at=start.isoformat(), ended_at=(start + timedelta(seconds=seconds)).isoformat(),
                 command=list(map(str, command)), wall_seconds=seconds, exit_code=code,
                 status="failed" if code else "done", last_line=lines.splitlines()[-1],
                 log_sha256=hashlib.sha256(raw).hexdigest())
        write(self.d / f"{name}.json", m)

    def timing(self, stage, duration_ns):
        m = one.read(self.d / f"{stage}.json")
        t = {k: m[k] for k in ("run_id", "command", "exit_code", "log_sha256")}
        start = datetime.fromisoformat(m["started_at"]) + timedelta(milliseconds=250)
        ticks = (start.hour * 3600 + start.minute * 60) * 10**9
        t.update(start_ns=ticks, end_ns=ticks + duration_ns, started_at=start.isoformat(),
                 ended_at=(start + timedelta(microseconds=duration_ns / 1000)).isoformat())
        write(self.d / f"{stage}.timing.json", t)
        return t

    def transcript(self, code=0, replace=None):
        d, t, pins = self.d, self.t, self.pins
        word = "exact" if not code else "not passed: you asked for an exact reply"
        decision, on = ("NOT PASSED", "each yes") if code else ("PASSED", "all proofs")
        lines = [
            one.inventory(d, t)[0],
            f"verifier key {pins['vk']}; its spec says what is proved (fp spec)", f"spec {self.facts['spec'][0]}",
            *(f"{k} {pins[k]}" for k in ("model", "safeguards", "text")),
            "its maker notes: SYNTHETIC PARSER FIXTURE ONLY", "revealed bits: probe_0, piece",
            f"line 1: yes, {word}; bits: none set", f"  batch {'b' * 64}, request 39", '  "synthetic-output"',
            f"the group: read one by one (1 {word})",
            "0 replies lack bits that are due. Set bits, which bar no pass: 1 none set",
            f"{decision} (an unlisted verifier key, the safeguard on trust, state space drops old tokens, "
            f"and floors and clamps go untold, with Lean, with the proved verifier on {on}, one by one)",
        ]
        raw = "\n".join(lines)
        if replace:
            self.assertIn(replace[0], raw)
            raw = raw.replace(*replace)
        self.record("verify", ["python3", "check.py", t / "verifier", t / "commitments.json", self.folder,
                               "--requests", d / "requests", "--text", t / "text", "--exact", "--show",
                               "--kept", "--lean", "needed"], 3, raw, code)

    def cli(self, expected, action="report", show=False, rescaled=False, extra=()):
        out, err = io.StringIO(), io.StringIO()
        args = [action, str(self.d), "--trusted", str(self.t)]
        if show:
            args.append("--show-text")
        if rescaled:
            args.append("--rescaled-ultra")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = one.main([*args, *extra])
        self.assertEqual(code, expected, err.getvalue())
        if not show or expected == 3:
            for value in ("synthetic-input", "synthetic-output"):
                self.assertNotIn(value, out.getvalue() + err.getvalue())
        for value in (self.ask["seed"], self.pins["model"]):
            self.assertNotIn(value, out.getvalue() + err.getvalue())
        if expected == 3:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
        else:
            return json.loads(out.getvalue()) if action == "report" else out.getvalue().strip()

    def test_accounting(self):
        for stage, seconds in dict(control=5, run=4, prove=8, setup=95, take=0.5).items():
            self.timing(stage, int(seconds * 1e9))
        self.transcript()
        self.timing("verify", 2_000_000_001)
        self.assertEqual(self.cli(0, "inputs"), (self.d / "verify.log").read_text().splitlines()[0])
        r = self.cli(0)
        self.assertEqual(r["receipt_score"], {"G": 0, "K": 0, "E": 0})
        self.assertEqual(r["client"]["reading"], "exact")
        self.assertFalse(r["client"]["verified_by_analyzer"])
        self.assertTrue(r["visible_reply"])
        self.assertEqual(r["safeguards"], "stand-in")
        self.assertEqual(r["slot"], 39)
        self.assertEqual(r["padding"], dict(slots=112, filler_slots=111, rows_per_slot=1024,
                                            question_rows=23, unused_request_rows=996))
        sizes = r["bytes"]
        self.assertEqual(sizes["batch_proof"], len(b"SYNTHETIC - NO PROOF"))
        self.assertEqual(sizes["commit_proofs"], 8)
        self.assertEqual(sizes["other_keep_files"], 12)
        self.assertEqual(sizes["verifier_folder_total"], sum(p.stat().st_size for p in self.folder.rglob("*") if p.is_file()))
        self.assertEqual(r["operation_wall_seconds"], dict(control=6, run=5, take=1, prove=10, verify=3, setup=100))
        self.assertEqual(r["process_wall_seconds"], dict(control=5, run=4, take=0.5, prove=8, verify=2.000000001, setup=95))
        self.assertEqual(r["writers"]["control"], dict(up_seconds_rounded=3.1, loop_seconds_rounded=0.4, tokens=1))
        self.assertEqual(r["writers"]["run"], dict(up_seconds_rounded=2.5, loop_seconds_rounded=0.3, tokens=1))
        self.assertEqual(r["process_comparison"], dict(run_plus_prove_seconds=12, added_seconds=7,
                                                      added_fraction=1.4, run_plus_prove_over_control=2.4))
        self.assertIn("Cache and order", r["timing_scope"])
        self.assertIn("child exit", r["timing_scope"])
        self.assertIn("Operation walls in new records leave out the sampler's shutdown. Older records can include it.",
                      r["timing_scope"])
        self.assertEqual(r["inputs_sha256"], self.cli(0, "inputs").split()[-1])
        self.assertEqual(r["verify_log_sha256"], one.sha(self.d / "verify.log"))
        self.assertIsNone(r["inner_prover_seconds"])

    def test_control_can_be_slower(self):
        self.writer(1, control_seconds=18)
        self.timing("control", 16_000_000_001)
        self.timing("run", 4_000_000_000)
        self.timing("prove", 9_000_000_000)
        self.transcript()
        comparison = self.cli(0)["process_comparison"]
        self.assertEqual(comparison["added_seconds"], -3.000000001)
        self.assertEqual(comparison["run_plus_prove_over_control"], 13_000_000_000 / 16_000_000_001)

    def test_partial_or_missing_process_times_give_no_overhead(self):
        for stage in (None, "control", "run"):
            if stage:
                self.timing(stage, 4_000_000_000)
            self.transcript()
            r = self.cli(0)
            self.assertIsNone(r["process_comparison"])
            self.assertNotIn("added_fraction", r)
            self.assertEqual(r["operation_wall_seconds"]["prove"], 10)
            self.assertEqual(r["writers"]["run"]["loop_seconds_rounded"], 0.3)
        self.timing("prove", 9_000_000_000)
        self.cli(3)  # added after the input snapshot

    def test_timing_bound_to_command_log_exit_and_manifest_interval(self):
        self.transcript()
        t = self.timing("verify", 2_000_000_000)
        self.cli(0)
        for field, value in (("command", ["different"]), ("run_id", "other"), ("log_sha256", "9" * 64),
                             ("exit_code", 2), ("exit_code", False), ("start_ns", True), ("start_ns", -1),
                             ("end_ns", t["start_ns"]), ("end_ns", t["end_ns"] + 100_000_000),
                             ("started_at", "2027-01-15T08:24:59+00:00"), ("ended_at", t["started_at"]),
                             ("ended_at", "2027-01-15T08:25:02"), ("duration", 0)):
            with self.subTest(field=field, value=value):
                write(self.d / "verify.timing.json", t | {field: value})
                self.cli(3)
        self.timing("verify", 2_900_000_000)  # inside the final second but beyond the rounded wall
        self.cli(3)

    def test_manifest_end_is_truncated_and_wall_rounded(self):
        self.transcript()
        path = self.d / "verify.json"
        m = one.read(path)
        write(path, m | dict(wall_seconds=3.5))
        t = self.timing("verify", 3_260_000_000)  # ends 3.51 s after begin
        self.assertEqual(self.cli(0)["process_wall_seconds"]["verify"], 3.26)
        for field in ("started_at", "ended_at"):
            t[field] = (datetime.fromisoformat(t[field]) - timedelta(seconds=1)).isoformat()
        write(self.d / "verify.timing.json", t)
        self.cli(3)  # same duration, starts before begin

    def test_process_must_contain_writer_and_follow_control(self):
        control = self.timing("control", 5_000_000_000)
        self.timing("run", 2_000_000_000)
        self.transcript()
        self.cli(3)
        t = self.timing("run", 4_000_000_000)
        self.transcript()
        self.cli(0)
        write(self.d / "run.timing.json", t | dict(start_ns=control["start_ns"], end_ns=control["end_ns"] - 10**9))
        self.transcript()
        self.cli(3)

    def test_require_two_fresh_writer_outputs_and_manifests(self):
        self.transcript()
        for name in ("control.json", "run.json", "control.log", "run.log", "control-replies", "take.json"):
            with self.subTest(name=name):
                path = self.d / name
                path.rename(self.d / "absent")
                self.cli(3)
                (self.d / "absent").rename(path)
        path = self.d / "control-replies"
        path.rename(self.d / "original")
        path.hardlink_to(self.d / "replies")
        self.transcript()
        self.cli(3)

    def test_pair_provenance(self):
        d = self.d
        read = lambda stage: one.read(d / f"{stage}.json")
        control, run = read("control"), read("run")
        for stage, fields in (
            ("control", dict(command=run["command"])),
            ("control", dict(command=["./fp", "run", "/elsewhere", *control["command"][3:]])),
            ("control", dict(command=[*control["command"][:-2], str(d / "other"), str(d / "control-replies")])),
            ("take", dict(command=[*read("take")["command"][:-2], str(d / "control-replies"), str(d / "requests")])),
            ("prove", dict(command=["./fp", "prove", "/site", str(d / "control-replies"), str(d / "proved")])),
            ("control", dict(hardware=control["hardware"] | dict(hostname_hash="c" * 64))),
            ("take", dict(hardware=read("take")["hardware"] | dict(hostname_hash="d" * 64))),
            ("control", dict(resumes=run["run_id"])),
            ("control", dict(run_id=run["run_id"])),
            ("control", dict(started_at=run["started_at"], ended_at=run["ended_at"], wall_seconds=5)),
        ):
            with self.subTest(stage=stage, field=next(iter(fields))):
                original = read(stage)
                write(d / f"{stage}.json", original | fields)
                self.transcript()
                self.cli(3)
                write(d / f"{stage}.json", original)

    def test_heavy_marks_and_bound_writer_outputs(self):
        self.transcript()
        self.assertIs(self.cli(0)["writer_outputs_bound"], False)
        for stage in ("setup", "prove"):
            path = self.d / f"{stage}.json"
            m = one.read(path)
            for missing in ("heavy", "secret_log"):
                write(path, m | {missing: False})
                with self.assertRaisesRegex(one.Invalid, "--heavy and --secret-log"):
                    one.runs(self.d, self.t)
            write(path, m)
        for stage, output in one.WRITERS.items():
            path = self.d / f"{stage}.json"
            row = dict(name=str(self.d / output), kind="other", sha256=one.sha(self.d / output))
            m = one.read(path)
            for wrong in (dict(sha256="0" * 64), dict(name=f"{self.d}/./{output}", sha256="0" * 64), None):
                other = row | wrong if wrong else {k: v for k, v in row.items() if k != "sha256"}
                write(path, m | dict(outputs=[other]))
                with self.assertRaisesRegex(one.Invalid, "is not what the"):
                    one.runs(self.d, self.t)
            write(path, m | dict(outputs=[row]))
        self.transcript()  # its first line binds the manifests too
        self.assertIs(self.cli(0)["writer_outputs_bound"], True)

    def test_model_text_as_the_kit_writes_it(self):
        path = self.t / "verifier/model"  # a kept key's own text has the activation inline and no name for it
        named = path.read_text()
        self.assertIn("  square = relu2(", named)
        line = next(x for x in named.splitlines() if x.startswith("  square = "))
        path.write_text(named.replace(line + "\n", "").replace("act = square", "act = " + line.partition(" = ")[2]))
        self.assertNotIn("square", path.read_text())
        self.transcript()
        self.cli(0)

    def test_model_with_another_field_is_refused(self):
        self.transcript()
        path = self.t / "verifier/model"
        text = path.read_text()
        self.assertIn("vocab", text)
        fields = one.layer_list(text)
        with mock.patch.object(one, "layer_list", side_effect=lambda t: ({**fields[0], "used_tokens": 65536}, fields[1])
                               if t == text else fields):
            self.cli(3)

    def test_rescaled_identity_across_all_six_stages(self):
        # Parser fixtures only. The client sees the provider's recorded paths,
        # without needing a copy of the derived checkpoint.
        self.transcript()
        self.assertNotIn("rescaled_ultra", self.cli(0))
        self.cli(3, rescaled=True)
        stages = ("setup", "control", "run", "take", "prove", "verify")
        for stage in stages:
            path = self.d / f"{stage}.json"
            if stage == "verify":
                self.transcript()
            m = one.read(path)
            m["model"]["weights"] = "converted"
            if stage == "setup":
                m["command"] = ["./fp", "commit", "/keys", "/derived/checkpoint", "/site",
                                "--pinned", "/derived/derived.sha256"]
                m["inputs"].append(dict(name=m["command"][-1], kind="other", sha256=one.DERIVED_SHA256))
            write(path, m)
        self.cli(3)
        self.assertEqual(self.cli(0, rescaled=True)["rescaled_ultra"],
                         dict(derivation="RFC 0018", source_manifest_sha256=one.SOURCE_SHA256,
                              derived_manifest_sha256=one.DERIVED_SHA256))
        path = self.d / "setup.json"
        row = one.read(path)
        write(path, row | {"resumes": row["run_id"]})
        with self.assertRaisesRegex(one.Invalid, "fresh command captures"):
            one.runs(self.d, self.t, rescaled=True)
        write(path, row)
        for stage in stages:
            path = self.d / f"{stage}.json"
            row = one.read(path)
            write(path, row | {"model": one.manifest.pinned_model()})
            with self.assertRaisesRegex(one.Invalid, f"wrong {stage} manifest"):
                one.runs(self.d, self.t, rescaled=True)
            write(path, row)

    def test_rescaled_setup_requires_the_derived_checkpoint_and_both_pins(self):
        pin = Path("/derived/derived.sha256")
        self.assertEqual(one.sha(one.manifest.PIN), one.SOURCE_SHA256)
        for prefix in (["./fp", "commit", "/keys", "/derived/checkpoint"],
                       ["python3", "run/setup.py", "/derived/checkpoint", "/keys"]):
            cmd = [*prefix, "/site", "--pinned", str(pin)]
            self.assertEqual(one.pinned_setup(cmd, "/site", rescaled=True), (False, pin))
            with self.assertRaises(one.Invalid):
                one.pinned_setup(cmd, "/site")
            for wrong in (cmd[:-1] + ["/other/derived.sha256"], cmd + ["--converted", "/weights"],
                          cmd[:-1] + [str(one.manifest.PIN)]):
                with self.assertRaises(one.Invalid):
                    one.pinned_setup(wrong, "/site", rescaled=True)
        source = dict(name="/operator/" + one.manifest.PIN.name, kind="other", sha256=one.SOURCE_SHA256)
        derived = dict(name=str(pin), kind="other", sha256=one.DERIVED_SHA256)
        one.check_setup_inputs([source, derived], pin, True)
        for a, b in ((source, derived), (derived, source)):
            for wrong in ([a], [a, b, b], [a, b | {"sha256": a["sha256"]}],
                          [a, b | {"kind": "other-model"}], [a, b | {"name": Path(b["name"]).name}]):
                with self.assertRaises(one.Invalid):
                    one.check_setup_inputs(wrong, pin, True)

    def test_ultra_files_direct_only(self):
        pin = "/derived/derived.sha256"
        direct = ["python3", "run/setup.py", "/derived/checkpoint", "/keys", "/site"]
        flag = "--ultra-files"
        valid = [*direct, "--pinned", pin, flag, "--mark", "/marks", "--log", "/log"]
        self.assertEqual(one.pinned_setup(valid, "/site", rescaled=True, ultra_files=True), (False, Path(pin)))
        for command in (valid + [flag], valid + ["--mark", "/other"], valid + ["--pinned", pin],
                        valid + ["--guard", "/guard"], valid + ["--safeguards", "/guard"],
                        valid + ["--served", "/writer"], valid + ["--ahead"],
                        valid[:-2], valid[:-4] + valid[-2:], valid[:-1] + ["relative"],
                        valid[:-3] + ["relative", "--log", "/log"],
                        direct + ["--pinned=" + pin, flag], direct + ["--pinned", flag, pin],
                        direct + ["--pinned", pin, flag + "=1"], direct + ["--pinned", pin, "--ultra-f"],
                        direct + ["--pinned", pin], direct + ["--pinned", "/other/derived.sha256", *valid[7:]],
                        ["./fp", "commit", "/keys", "/derived/checkpoint", "/site", *valid[5:]]):
            with self.subTest(command=command), self.assertRaises(one.Invalid):
                one.pinned_setup(command, "/site", rescaled=True, ultra_files=True)
        for rescaled, ultra_files in ((True, False), (False, True), (False, False)):
            with self.assertRaises(one.Invalid):
                one.pinned_setup(valid, "/site", rescaled=rescaled, ultra_files=ultra_files)

    def test_ultra_files_report_requires_the_same_choice(self):
        opt = ("--ultra-files",)
        for stage in ("setup", "control", "run", "take", "prove", "verify"):
            if stage == "verify":
                self.transcript()
            path = self.d / f"{stage}.json"
            m = one.read(path)
            m["model"]["weights"] = "converted"
            if stage == "setup":
                m["command"] = ["python3", "run/setup.py", "/derived/checkpoint", "/keys", "/site",
                                "--pinned", "/derived/derived.sha256"]
                m["inputs"].append(dict(name=m["command"][-1], kind="other", sha256=one.DERIVED_SHA256))
            write(path, m)
        stock = self.cli(0, rescaled=True)
        self.assertNotIn("ultra_files", stock)
        self.cli(3, rescaled=True, extra=opt)
        setup = self.d / "setup.json"
        m = one.read(setup)
        m["command"].extend([*opt, "--log", "/log", "--mark", "/marks"])
        write(setup, m)
        self.transcript()
        verify = self.d / "verify.json"
        write(verify, one.read(verify) | {"model": one.expected_model(True)})
        self.cli(3, rescaled=True)
        self.cli(3, extra=opt)
        self.cli(3, rescaled=True, extra=opt * 2)
        self.cli(3, rescaled=True, extra=(*opt, "--rescaled-ultra"))
        self.cli(3, action="inputs", rescaled=True, extra=opt)
        self.cli(3, rescaled=True, extra=opt)  # 112 slots, and RFC 0019's program has eight
        self.eight_slots()
        self.transcript(replace=("request 39", "request 7"))
        write(verify, one.read(verify) | {"model": one.expected_model(True)})
        result = self.cli(0, rescaled=True, extra=opt)
        self.assertIs(result["ultra_files"], True)
        self.assertEqual(result["rescaled_ultra"], stock["rescaled_ultra"])
        self.assertEqual(result["client"], stock["client"])
        write(setup, m | {"resumes": m["run_id"]})
        with self.assertRaisesRegex(one.Invalid, "fresh command captures"):
            one.runs(self.d, self.t, rescaled=True, ultra_files=True)
        write(setup, m)
        for bad in ("--ultra-f", "--ultra-files=yes"):
            with self.assertRaises(SystemExit) as exc:
                self.cli(2, rescaled=True, extra=(bad,))
            self.assertEqual(exc.exception.code, 2)

    def test_only_pinned_fresh_setup_modes(self):
        setup = self.d / "setup.json"
        m = one.read(setup)
        direct = ["python3", "run/setup.py", "/checkpoint", "/keys", "/site"]
        pin = str(one.manifest.PIN)
        for prefix in (m["command"][:5], direct):
            valid = [*prefix, "--pinned", pin, "--log", "/log", "--mark", "/mark"]
            write(setup, m | dict(command=valid))
            self.transcript()
            self.cli(0)
            for flag in ("--converted", "--beside", "--same-copy", "--conv", "--served", "--published",
                         "--ahead", "--bare", "--cards", "--drawn", "--pinned", "--unknown"):
                for args in ([flag], [flag, "/other"], [flag + "=/other"]):
                    with self.subTest(prefix=prefix[0], args=args):
                        write(setup, m | dict(command=valid + args))
                        self.transcript()
                        self.cli(3)
        write(setup, m | dict(command=direct + ["--pinned=" + pin, "--safeguards=/guard"]))
        self.transcript()
        self.assertEqual(self.cli(0)["safeguards"], "operator directory, contents unverified")
        for args in (["--log", "--converted=/other"], ["--guard", "/a", "--safeguards", "/b"],
                     ["--log=/log"]):
            write(setup, m | dict(command=m["command"] + args))
            self.transcript()
            self.cli(3)

    def test_setup_filename_does_not_establish_the_pin(self):
        setup = self.d / "setup.json"
        m = one.read(setup)
        pin, = m["inputs"]
        for inputs in ([], [pin, pin], [pin | {"sha256": "0" * 64}], [pin | {"name": "/other/" + one.manifest.PIN.name}]):
            write(setup, m | {"inputs": inputs})
            self.transcript()
            self.cli(3)

    def test_exact_wrapper_footer(self):
        path = self.d / "run.log"
        m = one.read(self.d / "run.json")
        for footer in ("\nexit code 0\n", "\n\nexit code 0\n", "\n\n\nexit code 0\n", "\n \nexit code 0\n",
                       "\nexit code 0", "\nexit code 1\n", "\nexit code 0\n\n"):
            path.write_text("first\n" + m["last_line"] + footer)
            m["log_sha256"] = one.sha(path)
            with self.subTest(footer=footer):
                if footer in ("\nexit code 0\n", "\n\nexit code 0\n"):
                    self.assertEqual(one.log(self.d, "run", m), ["first", m["last_line"]])
                else:
                    with self.assertRaises(ValueError):
                        one.log(self.d, "run", m)

    def test_both_writer_logs_must_match(self):
        for stage in ("control", "run"):
            m = one.read(self.d / f"{stage}.json")
            lines = (self.d / f"{stage}.log").read_text().removesuffix("\nexit code 0\n")
            for old, new in (("Replies in ", "Replies saved in "), (": 1\nbits", ": 2\nbits"),
                             ("step 0:", "initial:"), ("step 1:", "finished:"),
                             ("up after", "up for"), ("1 tokens", "2 tokens"),
                             ("bits of request 1: none set", "bits of request 1: probe_0"),
                             ("SYNTHETIC", "vLLM wrote, not the proved function.")):
                with self.subTest(stage=stage, changed=old):
                    self.assertIn(old, lines)
                    self.record(stage, m["command"], m["wall_seconds"], lines.replace(old, new))
                    self.transcript()
                    self.cli(3)
            self.writer(1)

    def test_set_bit_must_match_both_writers_receipt_and_client(self):
        write(self.folder / "receipts", self.receipt | dict(bits=1))
        for stage in ("control", "run"):
            m = one.read(self.d / f"{stage}.json")
            lines = (self.d / f"{stage}.log").read_text().removesuffix("\nexit code 0\n")
            self.record(stage, m["command"], m["wall_seconds"], lines.replace("none set", "probe_0"))
        self.transcript()
        self.cli(3)
        self.transcript(replace=("none set", "probe_0"))
        self.cli(0)

    def test_key_dimensions_come_from_facts(self):
        write(self.t / "verifier/facts", self.facts | dict(slots=120, extra=28, most=996))
        chat = self.t / "text/chat.json"
        write(chat, one.read(chat) | dict(most=996))
        self.transcript()
        self.assertEqual(self.cli(0)["padding"], dict(slots=120, filler_slots=119, rows_per_slot=1024,
                                                     question_rows=28, unused_request_rows=991))

    def test_local_text_opt_in(self):
        (self.d / "prompt").write_text("  synthetic-input  \n")
        self.transcript()
        self.cli(0)
        r = self.cli(0, show=True)
        self.assertEqual((r["prompt"], r["reply"]), ("  synthetic-input  ", "synthetic-output"))

    def test_prompt_uses_file_line_boundaries(self):
        text = "synthetic\u2028input"
        (self.d / "prompt").write_text(text + "\n")
        words = self.t / "text/bytes"
        words.write_bytes(words.read_bytes().replace(base64.b64encode(b"Qsynthetic-input"),
                                                    base64.b64encode(("Q" + text).encode())))
        self.transcript()
        self.assertEqual(self.cli(0, show=True)["prompt"], text)

    def test_verified_score_and_failed_exact_decision_are_separate(self):
        write(self.folder / "receipts", self.receipt | dict(score=[516, 0, 0]))
        self.transcript(2)
        r = self.cli(2)
        self.assertEqual(r["client"]["line_state"], "yes")
        self.assertEqual(r["receipt_score"]["G"], 516)
        self.assertEqual(r["client"]["decision"], "NOT PASSED")
        self.transcript(2, ("the group: read one by one", "the group: other"))
        self.cli(3)
        self.transcript(0)
        self.cli(3)

    def test_cut_reply_even_with_zero_gap(self):
        for name in ("asked", "requests", "control-replies", "replies"):
            path = self.d / name
            write(path, one.read(path) | dict(limit=2))
        self.writer(2)
        self.transcript(2)
        r = self.cli(2)
        self.assertEqual((r["writers"]["run"]["tokens"], r["reply_tokens"]), (2, 1))
        self.transcript(0)
        self.cli(3)

    def test_first_closed_token_is_kept_but_never_passes(self):
        shown = ('"synthetic-output"', '"\ufffd14\ufffd"')
        for limit in (1, 3):
            with self.subTest(limit=limit):
                ask = self.ask | dict(limit=limit)
                write(self.d / "asked", ask)
                for name in ("requests", "control-replies", "replies"):
                    write(self.d / name, ask | dict(reply=[14]))
                write(self.folder / "receipts", self.receipt | dict(reply=[14]))
                self.writer(1)
                self.transcript(2, shown)
                r = self.cli(2, show=True)
                self.assertEqual((r["ending"], r["reply"], r["visible_reply"]), ("closed", "\ufffd14\ufffd", False))
                self.assertEqual(r["client"]["decision"], "NOT PASSED")
                self.assertEqual([x["tokens"] for x in r["writers"].values()], [1, 1])
                self.transcript(0, shown)
                self.cli(3)
                self.writer(2)
                self.transcript(2, shown)
                self.cli(3)

    def test_invalid_control_positions(self):
        ask = self.ask | dict(limit=2)
        write(self.d / "asked", ask)
        self.writer(2)
        for reply in ([1, 14], [14, 1], [13, 1]):
            for name in ("requests", "control-replies", "replies"):
                write(self.d / name, ask | dict(reply=reply))
            write(self.folder / "receipts", self.receipt | dict(reply=reply))
            with self.assertRaisesRegex(one.Invalid, "invalid control token"):
                one.request(self.d, self.t)

    def test_exact_stop_alone_has_no_visible_reply(self):
        for name in ("requests", "control-replies", "replies"):
            write(self.d / name, self.ask | dict(reply=[13]))
        write(self.folder / "receipts", self.receipt | dict(reply=[13], score=[0, 0, 1]))
        self.transcript(replace=('"synthetic-output"', '""'))
        self.assertFalse(self.cli(0)["visible_reply"])

    def test_stale_snapshot_same_length(self):
        self.transcript()
        (self.folder / "proof").write_bytes(b"SYNTHETIC - NO MATCH")
        self.cli(3)

    def test_key_snapshot_includes_programs(self):
        stub = self.t / "verifier/proof.thin"
        stub.write_bytes(b"SYNTHETIC FILE")
        self.transcript()
        stub.write_bytes(b"CHANGED")
        self.cli(3)

    def test_reject_incomplete_or_unqualified_transcript(self):
        yes = "line 1: yes, exact; bits: none set"
        for change in ((yes + "\n", ""), (yes, "fixture " + yes), (yes, yes + "\n" + yes),
                       ("revealed bits: ", "missing "), ("verifier key ", "fake verifier key "),
                       ("an unlisted verifier key, ", ""), ("with Lean, ", ""),
                       ("with Lean", "without Lean"), ("with Lean", "toys allowed, with Lean"),
                       ("with Lean", "with Lean, its programs written from readable/"),
                       ("with Lean", "with Lean, Lean's file written from readable/"),
                       ("state space drops old tokens, and floors and clamps go untold, ", ""),
                       ("and floors and clamps go untold, ", ""), ("state space drops old tokens, ", ""),
                       ("one by one)", "tokens, seed and limit as given, one by one)"),
                       ("key, the", "key: not shown sound until Lean keeps it, the"),
                       ("yes, exact", "no, exact"), ("request 39", "request 0"), ("1 exact", "30 exact"),
                       ("PASSED (", "NOT PASSED ("), ("synthetic-output", "other"),
                       ("PASSED (", "NO VERDICT\nPASSED ("), ("with Lean", "unknown qualifier, with Lean"),
                       (self.pins["vk"], "5" * 64), ("with the proved verifier", "with another verifier")):
            with self.subTest(change=change):
                self.transcript(replace=change)
                self.cli(3)

    def test_require_kept_and_lean_needed_on_actual_command(self):
        for flag in ("--kept", "--lean", "needed", "--show", "--exact"):
            with self.subTest(flag=flag):
                self.transcript()
                path = self.d / "verify.json"
                m = one.read(path)
                m["command"].remove(flag)
                write(path, m)
                self.cli(3)

    def test_changed_log_or_manifest(self):
        self.transcript()
        with (self.d / "verify.log").open("a") as log:
            log.write("\n")
        self.cli(3)
        for field, value in (("exit_code", 6), ("command", ["check.py"]), ("wall_seconds", 0), ("fork_dirty", True)):
            self.transcript()
            path = self.d / "verify.json"
            write(path, one.read(path) | {field: value})
            self.cli(3)

    def test_reject_mismatch_even_before_snapshot(self):
        d = self.d
        for path, content in (
            (d / "prompt", "different"), (d / "asked", json.dumps(self.ask | dict(temperature=False))),
            (d / "requests", (d / "requests").read_text() * 2),
            (d / "replies", json.dumps(self.ask | dict(reply=[0]))),
            (d / "control-replies", json.dumps(self.ask | dict(reply=[0]))),
            (d / "control-replies", json.dumps(self.ask | dict(reply=[1], prompt=[10, 0]))),
            (d / "control-replies", json.dumps(self.ask | dict(reply=[1], seed="f" * 64))),
            (d / "control-replies", json.dumps(self.ask | dict(reply=[1], temperature=256))),
            (self.folder / "receipts", json.dumps(self.receipt | dict(seed="b" * 64))),
            (self.folder / "receipts", json.dumps(self.receipt | dict(bits=1))),
            (self.folder / "receipts", json.dumps(self.receipt | dict(receipt="ab"))),
            (self.folder / "receipts", json.dumps(self.receipt | dict(score=[True, 0, 0]))),
            (self.t / "verifier/facts", json.dumps(self.facts | dict(spans=2))),
            (self.t / "verifier/facts", json.dumps(self.facts | dict(spans=True))),
            (self.t / "verifier/facts", json.dumps(self.facts | dict(slots=111))),
            (self.t / "verifier/facts", json.dumps(self.facts | dict(rows=2048, most=2025))),
            (self.t / "verifier/model", one.MODEL.read_text().replace("top_k = 22", "top_k = 12")),
            (d / "prove.json", json.dumps(one.read(d / "prove.json") | dict(command=["./fp", "prove", "--given"]))),
            (d / "setup.json", (d / "setup.json").read_text().replace("/site", "/another")),
            (d / "run.json", json.dumps(one.read(d / "run.json") | dict(wall_seconds=99))),
        ):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.write_text(content)
                self.transcript()
                self.cli(3)
                path.write_bytes(original)

    def test_separate_trusted_inputs_and_whole_slots(self):
        with self.assertRaises(one.Invalid):
            one.inventory(self.d, self.folder)
        (self.folder / "layout").write_text("unexpected")
        self.cli(3, "inputs")


if __name__ == "__main__":
    unittest.main()
