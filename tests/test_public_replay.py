"""Synthetic kit records. No Ultra data, network, GPU, compiler or numerical replay."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import public_replay as replay


def example(suite="original", one="q0129"):
    spec = replay.SUITES[suite]
    original = suite == "original"
    m = 30 if original else 28
    query = dict(id=one, prompt="Output one letter.", tokens=list(range(m)))
    selected = replay.sha(replay.wire(query) + b"\n") if original else spec.roster
    request = dict(prompt=query["prompt"], tokens=query["tokens"], profile=replay.PROFILE, layers=108,
                   pin_sha256=replay.PIN_SHA, revision=replay.REVISION, temperature=0, batch=1,
                   padding_positions=0, max_new_tokens=1, auxiliary_mtp=False, enable_thinking=False)
    if not original:
        request.update(case_id=one, transfer_roster_sha256=selected)
    reply = dict(token=123, text="A")
    row = dict(id=one, accepted=True, pilot=False, proof_sha256="b" * 64, proof_bytes=1000,
               request=request, request_sha256=replay.sha(replay.wire(request)), layers_checked=108,
               checked_input_sha256=replay.sha(replay.wire(query)), cases_sha256=selected,
               generated_tokens=1, reply=reply, score=dict(token=123, top5=[123, 10, 11, 12, 13], probability=0.9),
               segments=[dict(begin=x, end=x + 36) for x in (0, 36, 72)],
               mamba_steps=48 * 256 * m, picks=48 * 22 * m, independent_sums_sha256="c" * 64,
               exact_sums=m * 11249664 + 131072, products=m * 53905195008 + 2**30,
               verification_s=1.5, verification_cpu_s=4.5, independent_regeneration=dict(wall_s=0.2, cpu_s=0.4),
               **replay.PUBLIC)
    summary = dict(accepted=True, pilot=False, n=1, independent_heads=1, distinct_proofs=1,
                   generated_tokens=1, proof_bytes=1000, cases_sha256=selected,
                   release=dict(files=232, pin=replay.PIN_SHA, bytes=1121078233729, load_s=3.0),
                   **replay.PUBLIC)
    receipt = dict(archive_sha256=spec.archive, reader_sha256=spec.reader, roster_sha256=spec.roster,
                   generated_tokens=1, pilot=False, wrapper_wall_s=5.0, **replay.PUBLIC)
    if original:
        receipt.update(operator_pin_sha256=replay.PIN_SHA, one=one, proof_verdict=True, archive_records=512,
                       verified_cases=1, selected_sha256=selected, proof_bytes=1000, live_control_count=0,
                       task_answers_evaluated=False, verified_claim=reply.copy(), prompt=query["prompt"])
        summary.update(controls=dict(rejected={str(i): "refused" for i in range(8)}))
    else:
        summary.update(selection=one, full_proof_verdict=True, live_rejections=0, pin_sha256=replay.PIN_SHA,
                       revision=replay.REVISION, profile=replay.PROFILE)
        receipt.update(kit_sha256=spec.program, pin_sha256=replay.PIN_SHA, selection=one, records=1,
                       whole_set_verified=False, full_proof_verdict=True, controls_rejected=8,
                       verified=[dict(id=one, proof_sha256=row["proof_sha256"], prompt=query["prompt"],
                                      positions=m, token=123, issued_text="A")])
    return dict(suite=suite, one=one, receipt=receipt, summary=summary, rows=[row])


def full_grid(suite, script, answers):
    """Create exactly 512 synthetic records plus an independently stored answer key."""
    original = suite == "original"
    spec = replay.SUITES[suite]
    rows, claims, key = [], [], []
    for i, name in enumerate(replay.ids(suite, None)):
        case = example(suite, name)
        row = case["rows"][0]
        row["proof_sha256"] = f"{i:064x}"
        rows.append(row)
        if not original:
            claims.append(dict(case["receipt"]["verified"][0], proof_sha256=row["proof_sha256"]))
        key.append(dict(id=name, prompt=row["request"]["prompt"], tokens=row["request"]["tokens"],
                        answer="A" if i < 300 else "B", answer_token=123 if i < 300 else 124,
                        alternatives=["A"] if i < 400 else []))
    batch = b"".join(replay.wire({k: q[k] for k in ("id", "prompt", "tokens")}) + b"\n" for q in key)
    roster = replay.sha(batch)
    for row in rows:
        row["cases_sha256"] = roster
        if not original:
            row["request"]["transfer_roster_sha256"] = roster
            row["request_sha256"] = replay.sha(replay.wire(row["request"]))
    answers.write_bytes(replay.wire(key) if original else b"".join(replay.wire(q) + b"\n" for q in key))
    program = replay.sha(script.read_bytes())
    spec = spec._replace(program=program, answers=replay.sha(answers.read_bytes()), roster=roster)
    summary = dict(case["summary"], n=512, distinct_proofs=512, independent_heads=512,
                   cases_sha256=roster, generated_tokens=512, proof_bytes=512000)
    receipt = dict(case["receipt"], generated_tokens=512, roster_sha256=roster)
    if original:
        receipt.update(one=None, verified_cases=512, proof_bytes=512000, selected_sha256=roster)
    else:
        summary["selection"] = None
        receipt.update(selection="all", records=512, whole_set_verified=True,
                       kit_sha256=program, verified=claims)
    return spec, rows, summary, receipt


class PublicReplay(unittest.TestCase):
    def test_operator_manifest(self):
        self.assertEqual(replay.sha(replay.PIN.read_bytes()), replay.PIN_SHA)

    def test_selection(self):
        seen = set()
        for suite, spec in replay.SUITES.items():
            names = replay.ids(suite, None)
            self.assertEqual(len(names), 512)
            for i, name in enumerate(names, spec.first):
                self.assertEqual(replay.ids(suite, name), [f"q{i:04d}"])
                self.assertNotIn(name, seen)
                seen.add(name)
            for bad in ("q0000", "Q0001", "q1", "q1025", "q0001\n", "q０００１", "all", ""):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    replay.ids(suite, bad)

    def test_one_is_never_the_whole_suite(self):
        for suite, spec in replay.SUITES.items():
            case = example(suite, f"q{spec.first:04d}")
            report = replay.summarize(**case)
            self.assertEqual(report["verified_tokens"], 1)
            self.assertIsNone(report["task_grade"])
            self.assertFalse(report["flashprove"])
            self.assertIsNone(report["flashprove_score"])
            self.assertIsNone(report["flashprove_client_verdict"])
            self.assertEqual((report["verification_s"], report["verification_cpu_s"]), (1.5, 4.5))
            case["one"] = None
            with self.assertRaises(ValueError):
                replay.summarize(**case)

    def test_verified_miss_and_grading_rules(self):
        case = example()
        q = dict(id="q0129", prompt="Output one letter.", tokens=list(range(30)),
                 answer="B", answer_token=124, alternatives=["B"])
        case["key"] = {q["id"]: q}
        result = replay.summarize(**case)
        self.assertTrue(result["public_replay_verified"])
        self.assertEqual(result["task_grade"]["exact_text"], 0)
        q["alternatives"].append("A")
        grade = replay.summarize(**case)["task_grade"]
        self.assertEqual((grade["exact_text"], grade["exact_token"], grade["exact_or_alternative"]), (0, 0, 1))
        q.update(answer="A", answer_token=123)
        self.assertEqual(replay.summarize(**case)["task_grade"]["exact_text"], 1)
        q["tokens"][-1] += 1
        with self.assertRaises(ValueError):
            replay.summarize(**case)

    def test_refuse_mutations(self):
        for suite, spec in replay.SUITES.items():
            case = example(suite, f"q{spec.first:04d}")
            bad = {
                "receipt": dict(archive_sha256="e" * 64, reader_sha256="", roster_sha256="", generated_tokens=True),
                "summary": dict(accepted=1, n=512, distinct_proofs=0, independent_heads=0, proof_bytes=1),
                "row": dict(accepted=1, layers_checked=107, cases_sha256="", generated_tokens=0, mamba_steps=0,
                            products=0, segments=[], independent_regeneration={}, independent_sums_sha256="",
                            verification_s=0, verification_cpu_s=float("inf"), request_sha256=""),
            }
            if suite == "original":
                bad["receipt"].update(proof_verdict=None, verified_cases=512, one=None, selected_sha256="",
                                      live_control_count=27, verified_claim=dict(token=124, text="B"))
                bad["summary"]["controls"] = {"rejected": {}}
            else:
                bad["receipt"].update(full_proof_verdict=1, selection="all", whole_set_verified=True,
                                      verified=[], controls_rejected=0)
            for area, fields in bad.items():
                for name, value in dict(fields, pilot=True, flashprove=True, flashprove_score=1).items():
                    altered = copy.deepcopy(case)
                    target = altered["rows"][0] if area == "row" else altered[area]
                    target[name] = value
                    with self.subTest(suite=suite, area=area, name=name), self.assertRaises(ValueError):
                        replay.summarize(**altered)

    def test_malformed_controls_and_times(self):
        case = example()
        for area, name, value in (("summary", "controls", {"rejected": "accepted"}),
                                  ("summary", "release", dict(case["summary"]["release"], load_s=0)),
                                  ("receipt", "wrapper_wall_s", -1.0), ("receipt", "wrapper_wall_s", float("nan"))):
            altered = copy.deepcopy(case)
            altered[area][name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                replay.summarize(**altered)

    def test_missing_repeated_or_malformed(self):
        for change in ([], [example()["rows"][0]] * 2):
            with self.assertRaises(ValueError):
                replay.summarize(**dict(example(), rows=change))
        for token in (-1, 131072, True, 123.0, "123", None):
            c = example()
            c["rows"][0]["reply"]["token"] = token
            with self.subTest(token=token), self.assertRaises(ValueError):
                replay.summarize(**c)

    def test_inspection_requires_null_verdict(self):
        r = example()["receipt"]
        r.update(weights_read=False, frames_inspected=512, selected_cases=1, proof_verdict=None)
        replay.check_scope("original", "q0129", r, True)
        for k, v in (("pilot", True), ("proof_verdict", True), ("weights_read", True), ("selected_cases", 512)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                replay.check_scope("original", "q0129", dict(r, **{k: v}), True)

    def test_kit_identities_are_immutable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample"
            path.write_bytes(b"synthetic")
            with self.assertRaises(ValueError):
                replay.answer_key("original", path)
            link = path.with_suffix(".link")
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                replay.read(link, 1024, replay.sha(path.read_bytes()))
            with self.assertRaises(ValueError):
                replay.read(path, 1024, replay.SUITES["original"].program)

    def test_report_follows_new_receipt_and_output_digests(self):
        for suite, spec in replay.SUITES.items():
            case = example(suite, f"q{spec.first:04d}")
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                check = out / "check"
                check.mkdir()
                table = replay.wire(case["rows"][0]) + b"\n"
                summary = dict(case["summary"], results_sha256=replay.sha(table))
                digest = "summary_sha256" if suite == "original" else "reader_summary_sha256"
                receipt = dict(case["receipt"], **{digest: replay.sha(replay.wire(summary))})
                files = {out / "receipt.json": json.dumps(receipt, indent=2).encode(),
                         check / "summary.json": replay.wire(summary), check / "results.jsonl": table}
                for path, data in files.items():
                    path.write_bytes(data)
                self.assertEqual(replay.read_checked(suite, out, receipt), (summary, case["rows"]))
                for path, data in files.items():
                    path.write_bytes(b"{}\n")
                    with self.subTest(path=path.name), self.assertRaises(ValueError):
                        replay.read_checked(suite, out, receipt)
                    path.write_bytes(data)

    def test_fresh_output_and_child_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "kit"
            path.write_bytes(b"synthetic verifier")
            suite = replay.SUITES["original"]._replace(program=replay.sha(path.read_bytes()))
            args = SimpleNamespace(suite="original", one="q0129", archive=path, verifier=path, inspect=False,
                                   answers=None, workers=16, checkpoint=Path(temp), out=Path(temp) / "out")
            linux = SimpleNamespace(platform="linux", executable="python3", version_info=(3, 11),
                                    flags=SimpleNamespace(isolated=True))
            with patch.dict(replay.SUITES, original=suite), patch.object(replay, "sys", linux), \
                    patch.object(replay.os, "geteuid", return_value=1000), \
                    patch.object(subprocess, "check_output") as child:
                child.side_effect = subprocess.CalledProcessError(1, ["check"])
                with self.assertRaises(subprocess.CalledProcessError):
                    replay.run(args)
                command = child.call_args.args[0]
                self.assertIn("--verify", command)
                self.assertEqual(command[command.index("--one") + 1], "q0129")
                self.assertEqual(command[command.index("--sha256") + 1], suite.archive)
                args.out.mkdir()
                with self.assertRaisesRegex(ValueError, "fresh output"):
                    replay.run(args)
                self.assertEqual(child.call_count, 1)

    def test_all_questions_through_cli(self):
        # Exercise both external protocols and key formats. Only the numerical
        # subprocess is replaced, and its output is generated inside this test.
        for suite in replay.SUITES:
            original = suite == "original"
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                script, answers, out = root / "reader.py", root / "key", root / "out"
                script.write_bytes(b"synthetic verifier")
                spec, rows, summary, receipt = full_grid(suite, script, answers)

                def child(cmd):
                    self.assertNotIn(str(answers), cmd)
                    self.assertNotIn("--one", cmd)
                    self.assertIn("--verify" if original else "--all", cmd)
                    folder = out / "check"
                    folder.mkdir(parents=True)
                    data = b"".join(replay.wire(r) + b"\n" for r in rows)
                    (folder / "results.jsonl").write_bytes(data)
                    total = replay.wire(dict(summary, results_sha256=replay.sha(data)))
                    (folder / "summary.json").write_bytes(total)
                    receipt["summary_sha256" if original else "reader_summary_sha256"] = replay.sha(total)
                    (out / "receipt.json").write_bytes(replay.wire(receipt))
                    return replay.wire(receipt)

                argv = [suite, "--all", "--archive", str(script), "--verifier", str(script), "--out", str(out),
                        "--checkpoint", str(root), "--answers", str(answers)]
                linux = SimpleNamespace(platform="linux", executable="python3", version_info=(3, 11),
                                        flags=SimpleNamespace(isolated=True), stderr=io.StringIO())
                output = io.StringIO()
                with patch.dict(replay.SUITES, {suite: spec}), patch.object(replay, "sys", linux), \
                        patch.object(replay.os, "geteuid", return_value=1000), contextlib.redirect_stdout(output), \
                        patch.object(subprocess, "check_output", side_effect=child) as reader:
                    self.assertEqual(replay.main(argv[:-1] + [str(script)]), 1)
                    self.assertEqual(output.getvalue(), "")
                    reader.assert_not_called()
                    self.assertEqual(replay.main(argv), 0, linux.stderr.getvalue())
                    reader.assert_called_once()
                result = json.loads(output.getvalue())
                self.assertIs(result["public_replay_verified"], True)
                self.assertEqual((result["selection"], result["verified_tokens"]), ("all", 512))
                self.assertEqual(result["task_grade"], dict(questions=512, exact_text=300, exact_token=300,
                                 exact_or_alternative=400 if original else None, key_sha256=spec.answers))

    def test_usage_errors_do_not_start_a_check(self):
        args = ["original", "--archive", "a", "--verifier", "v"]
        for opts in ([], ["--all", "--one", "q0001"], ["--one", "q0001", "--workers", "0"],
                     ["--all", "--inspect", "--answers", "a"], ["--all", "--inspect", "--out", "a"],
                     ["--all", "--checkpoint", "c", "--out", "d", "--workers", "33"],
                     ["--all", "--inspect", "--pilot"], ["--all", "--inspect", "--sha256", "0" * 64]):
            with self.subTest(opts=opts), patch.object(subprocess, "check_output") as run:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    replay.main(args + opts)
                self.assertEqual(exc.exception.code, 2)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
