"""RFC 0015. Check the report without FlashProve, vLLM or GPUs."""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from overhead import cards, prefill, report, same, traffic


def start():
    lines = ["REQUESTS 120 in 15 batches of 8, 120120 tokens", "PROGRAM " + report.PROGRAMS[8]]
    lines += [f"batch {i}: 8 requests, 8008 tokens in 8192 positions" for i in range(15)]
    lines += ["The clients' verifier ISN'T ASKED here, only the unproved tool.", "began 1.0", "loaded in 12.1 s"]
    for i, ms in enumerate([90000] + [20000] * 9 + [50000] * 6):
        if i == 1:
            lines.append("all is pinned after 102.1 s")
        lines.append(f"batch {i}: {ms}.000 ms, 18435474 bytes (7.6 ms after the last line; "
                     "the cards' threads lost their CPUs for 0.0 ms)")
    lines += [f"/x/proofs/{i} is released: YES: 18435474 bytes, 4 checks, 8 requests, 0.3 s" for i in range(15)]
    lines += ["/x/start0/15: a trial gave the expected proof", "ended 700.0 0", "whole command 700 s"]
    return "\n".join(lines)


def row(steps, *rates, safe=False):
    rates = [rates[0] * (1 + (steps + safe) / 1e6), *rates[1:]]  # no two warm-ups take equally long
    rounds = [dict(prompts=128, tokens=131072, seconds=131072 / rate, rate=rate, warmup=i == 0)
              for i, rate in enumerate(rates)]
    return dict(steps=steps, safe=safe, rounds=rounds)


class Overhead(unittest.TestCase):
    def test_timing_workers_do_not_inherit_the_traffic_trace_or_plain_mode(self):
        trace = dict(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="COLL", NCCL_DEBUG_FILE="/example/trace")
        previous = trace | prefill.PLAIN | {"CUDA_VISIBLE_DEVICES": "0,1", "NCCL_NVLS_ENABLE": "1"}
        with mock.patch.dict(os.environ, previous), mock.patch.object(prefill.subprocess, "run") as worker:
            worker.return_value = mock.Mock(returncode=0, stdout="ROW []\n")
            for plain in (True, False):
                with contextlib.redirect_stdout(io.StringIO()):
                    prefill.attempt("checkpoint", "requests", 8192, plain)
                env = worker.call_args.kwargs["env"]
                self.assertFalse(trace.keys() & env.keys())
                self.assertEqual({k: env[k] for k in prefill.PLAIN if k in env}, prefill.PLAIN if plain else {})
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
                self.assertEqual(env["NCCL_NVLS_ENABLE"], "0")
                self.assertTrue(previous.items() <= os.environ.items())

    def test_stored_runs(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            report.main([])
        lines = out.getvalue().splitlines()
        self.assertIn("17,725 tokens a second", lines[0])
        self.assertIn("3 of 11 attempts ran out of memory", lines[0])
        self.assertIn("8,192 tokens and plain", lines[0])
        for line, slots, seconds, rate, per_card, factor, longer, mb in (
            (lines[1], 8, "22.1 s (21.9 to 22.3)", 363, 45, 48.9, 22.1, 18.4),
            (lines[2], 112, "207.2 s (206.6 to 207.8)", 541, 68, 32.8, 207.1, 28.7),
        ):
            self.assertIn(f"{slots} requests per proof took {seconds}", line)
            self.assertIn(f"{rate} tokens a second, {per_card} per card", line)
            self.assertIn(f"costs {factor} times", line)
            self.assertIn(f"averaged {longer} s. Largest proof {mb} MB", line)
        self.assertIn("21,314 tokens a second (1.20 times)", lines[-1])
        self.assertIn("Run notes for 27 December 2026", lines)
        self.assertIn("published PRF key", out.getvalue())
        self.assertIn("verifier key was unlisted", out.getvalue())
        self.assertIn("Neither build was on FlashProve's lists.", out.getvalue())
        verdict = next(line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith("PASSED ("))
        self.assertIn(verdict, lines)

    def test_changed_stored_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "overhead"
            shutil.copytree(report.DATA, directory)
            with mock.patch.object(report, "DATA", directory):
                for name in report.STORED:
                    path = directory / name
                    original = path.read_bytes()
                    path.write_bytes(original + b"\n")
                    with self.subTest(name=name), self.assertRaisesRegex(SystemExit, "isn't the stored file"):
                        report.main([])
                    path.write_bytes(original)

    def test_a_round_counts_once(self):
        a, b = [list(map(json.loads, (report.DATA / name).read_text().splitlines()))
                for name in ("prefill-2-1227T0124.jsonl", "prefill-1227T1615.jsonl")]
        good = next(r for r in b if "rounds" in r)
        for source in (a[-1]["rounds"][1], good["rounds"][2]):
            old, good["rounds"][1] = good["rounds"][1], source
            with self.assertRaisesRegex(SystemExit, "appears twice"):
                report.reading(map(json.dumps, a), map(json.dumps, b))
            good["rounds"][1] = old

    def test_only_card_memory_is_an_outcome(self):
        card, wrap = "torch.OutOfMemoryError: CUDA out of memory. Tried", "\nRuntimeError: Engine core initialization failed. See"
        for text, fits in (
            (card, False), (card + "\nRuntimeError: Worker failed with error 'CUDA out of memory. Tried" + wrap, False),
            ("(EngineCore pid=1) ValueError: No available memory for the cache blocks." + wrap, False),
            ("MemoryError", True), ("MemoryError\n" + card, True), ("Killed: out of memory", True), (wrap, True),
            (card + "\nFileNotFoundError: [Errno 2] No such file" + wrap, True), (card + "\nROW []", True),
            (card + "\nFatal Python error: Aborted", True), (card + "\nworker 3 died from SIGKILL", True),
            (card + "\nRuntimeError: Engine core initialization failed. Failed core proc(s): {'EngineCore': -9}", True),
            (card + "\nKeyboardInterrupt", True), (card + "\nincomplete vLLM output", True),
        ):
            with self.subTest(text=text), mock.patch.object(prefill.subprocess, "run") as worker:
                worker.return_value = mock.Mock(returncode=1, stdout=text)
                with contextlib.redirect_stdout(io.StringIO()):
                    if fits:
                        with self.assertRaisesRegex(SystemExit, "vLLM exited 1"):
                            prefill.attempt("checkpoint", "requests", 8192, False)
                    else:
                        self.assertEqual(prefill.attempt("checkpoint", "requests", 8192, False)["failed"], "memory")

    def test_a_killed_worker_is_no_outcome(self):
        with mock.patch.object(prefill.subprocess, "run") as worker, contextlib.redirect_stdout(io.StringIO()):
            worker.return_value = mock.Mock(returncode=-2, stdout="torch.OutOfMemoryError: CUDA out of memory. Tried")
            with self.assertRaisesRegex(SystemExit, "vLLM exited -2"):
                prefill.attempt("checkpoint", "requests", 8192, False)

    def test_an_empty_traffic_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            empty = Path(tmp, "empty.json")
            empty.write_text("")
            with self.assertRaises(ValueError):  # the command turns it into NO RESULT
                report.main([str(report.DATA / "prefill-2-1227T0124.jsonl"), str(empty), f"8={report.DATA}/m8-1227T1508.log"])

    def test_eight_different_free_cards(self):
        def smi(used=0):
            return "\n".join(f"{i}, GPU-{i}{i}, NVIDIA H200, {used if i == 3 else 0}" for i in range(8))

        names = [str(i) for i in range(8)]
        for visible, used, fine in ((names, 0, True), ([f"GPU-{i}{i}" for i in range(8)], 0, True), (names, 5000, False),
                                    (names[:7] + ["-1"], 0, False), (names[:7] + [""], 0, False), (names[:7] + ["6"], 0, False),
                                    (names[:7] + ["GPU-66"], 0, False), (names[:7], 0, False), (names + ["7"], 0, False)):
            with self.subTest(visible=visible, used=used), mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(visible)), \
                    mock.patch.object(cards.subprocess, "check_output", return_value=smi(used)), \
                    mock.patch.object(cards.Path, "read_text", return_value="MemAvailable: 999999999 kB\n"):
                if fine:
                    cards.check(200)
                else:
                    with self.assertRaisesRegex(SystemExit, "eight free H200s"):
                        cards.check(200)

    def test_all_cards_count_when_none_are_named(self):
        smi = "\n".join(f"{i}, GPU-{i}{i}, NVIDIA H200, 0" for i in range(8))
        with mock.patch.dict(os.environ), mock.patch.object(cards.subprocess, "check_output", return_value=smi), \
                mock.patch.object(cards.Path, "read_text", return_value="MemAvailable: 999999999 kB\n"):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            cards.check(200)

    def test_other_inputs_do_not_inherit_the_run_notes(self):
        args = [str(report.DATA / "prefill-2-1227T0124.jsonl"), f"8={report.DATA}/m8-1227T1508.log"]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            report.main(args)
        text = out.getvalue()
        self.assertIn("8 requests per proof took 22.1 s", text)
        self.assertIn("run notes apply only to the stored runs", text)
        self.assertNotIn("published PRF key", text)
        self.assertNotIn("client check with Lean", text)
        self.assertNotIn("PASSED (", text)

    def test_paired_prefill_files_must_each_be_complete(self):
        names = ["prefill-2-1227T0124.jsonl", "prefill-1227T1615.jsonl"]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "overhead"
            shutil.copytree(report.DATA, directory)
            a, b = [directory / name for name in names]
            first, more = [p.read_text().splitlines(keepends=True) for p in (a, b)]
            pair = [f"{a},{b}", f"8={directory}/m8-1227T1508.log"]
            with mock.patch.object(report, "DATA", directory):
                for part, path, lines in (("first", a, first), ("more", b, more)):
                    for keep in range(len(lines)):
                        path.write_text("".join(lines[:keep]))
                        for args in ([], pair):
                            with self.subTest(part=part, keep=keep, args=args), contextlib.redirect_stdout(io.StringIO()) as out:
                                with self.assertRaisesRegex(SystemExit, "NO RESULT"):
                                    report.main(args)
                                self.assertEqual(out.getvalue(), "")
                    path.write_text("".join(lines))
                for left, right in ((more, first), (first, [" \n"]), (first, first),
                                    (first[:-1], first[-1:] + more), (first + more, []),
                                    (first[1:] + more[-1:], more[:-1] + first[:1])):
                    a.write_text("".join(left))
                    b.write_text("".join(right))
                    with self.assertRaisesRegex(SystemExit, "NO RESULT"):
                        report.main([])
                a.write_text("".join(first))
                b.write_text("".join(more))
                for files in (f"{a},", f",{b}", f"{a},{b},{b}"):
                    with self.assertRaisesRegex(SystemExit, "NO RESULT"):
                        report.main([files, pair[1]])
                both = directory / "all.jsonl"
                both.write_text("".join(first + more))
                for files in (str(a), f"{a},{b}", str(both)):
                    with contextlib.redirect_stdout(io.StringIO()) as out:
                        report.main([files, pair[1]])
                    self.assertIn("1 of 5" if files == str(a) else "3 of 11", out.getvalue())
                    self.assertNotIn("PASSED (", out.getvalue())
                with self.assertRaisesRegex(SystemExit, "repeated prover batch size"):
                    report.main([*pair, pair[1]])

    def test_vllm_outcomes_and_types(self):
        a, b = [list(map(json.loads, (report.DATA / name).read_text().splitlines()))
                for name in ("prefill-2-1227T0124.jsonl", "prefill-1227T1615.jsonl")]
        def load(first, more):
            return report.reading(map(json.dumps, first), map(json.dumps, more))
        more = [dict(steps=x["steps"], safe=x["safe"], failed="memory") for x in b]
        with self.assertRaisesRegex(SystemExit, "NO RESULT"):
            load(a, more)
        self.assertEqual(load(a, [more[0], *b[1:]])["memory"], 4)
        for bad in [None, 42, {}, a[0] | {"safe": 0}, a[0] | {"rounds": None}, a[0] | {"failed": "memory"}]:
            with self.subTest(row=bad), self.assertRaisesRegex(SystemExit, "NO RESULT"):
                load([bad, *a[1:]], b)
        for field, value in (("seconds", True), ("tokens", 131072.0), ("prompts", "128"), ("rate", float("inf"))):
            broken = json.loads(json.dumps(a))
            broken[0]["rounds"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, "NO RESULT"):
                load(broken, b)
        with self.assertRaisesRegex(SystemExit, "NO RESULT"):
            report.reading(['{"steps":'])

    def test_shared_commitments(self):
        def part(path, stack):
            data = json.loads(path.read_text())
            return data["header"], data[stack]

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "8"), Path(tmp, "112")
            for plan in (a, b):
                (plan / "0").mkdir(parents=True)
                header = dict(config=dict(slots=int(plan.name)), frame="shared")
                (plan / "setup.jsonl").write_text(json.dumps(dict(header=header, weights="w", safeguard="s")))
                (plan / "proof.jsonl").write_text(json.dumps(dict(model="m", safeguard="s")))
                for name in ("setup.jsonl", "guard.setup.jsonl"):
                    (plan / "0" / name).write_text(json.dumps(header) + '\n{"row": 1}\n')
            same.check(a, b, part)
            for name, old in (("setup.jsonl", '"w"'), ("setup.jsonl", '"s"'), ("setup.jsonl", '"shared"'),
                              ("proof.jsonl", '"m"'), ("proof.jsonl", '"s"'), ("0/setup.jsonl", '"shared"'),
                              ("0/guard.setup.jsonl", '"row"')):
                path = b / name
                original = path.read_text()
                path.write_text(original.replace(old, '"changed"'))
                with self.subTest(name=name, old=old), self.assertRaises(SystemExit):
                    same.check(a, b, part)
                path.write_text(original)

    def test_batches_one_to_nine_count(self):
        r = report.proving(start(), 8)
        self.assertEqual(r["seconds"], 20.0)
        self.assertAlmostEqual(r["rate"], 8 * 1001 / 20)
        self.assertAlmostEqual(r["longer"], (9 * 20 + 4 * 50) / 13)

    def test_no_number_from_a_wrong_or_broken_run(self):
        log = start()
        with self.assertRaises(SystemExit):
            report.proving(log, 112)
        middle = "/x/start0/15: a trial"
        for extra in ("a trial gave ANOTHER proof", "/x/3 is WITHHELD: no", "HELD BACK", "REFUSED", "FAULT", "HALTED",
                      "pinning crawls"):
            with self.subTest(marker=extra), self.assertRaisesRegex(SystemExit, re.search("[A-Z]{4,}[A-Z ]*|pinning crawls", extra)[0].strip()):
                report.proving(log.replace(middle, extra + "\n" + middle), 8)
        for extra in ("a trial gave ANOTHER proof", "/x/3 is WITHHELD: no", "HELD BACK", "REFUSED", "FAULT",
                      "HALTED", "pinning crawls", "loaded in 9 s", "began 2\nended 3.1 -9", "batch 5: 1.000 ms",
                      "/x/proofs/3 is released: YES: 1 bytes, 4 checks, 7 requests, 0.3 s", log.splitlines()[21]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                report.proving(log + "\n" + extra, 8)
        for before, after in (
            ("PROGRAM 1", "PROGRAM 2"), ("120120 tokens", "120121 tokens"), ("/x/proofs/14 is released: YES", ""),
            ("proofs/14 is", "proofs/13 is"), ("all is pinned", ""), ("ended 700.0 0", "ended 700.0 4"),
            ("/x/proofs/3 is", "/y/proofs/3 is"), ("whole command", ""), ("batch 5: 20000.000", "batch 5: 0.000"),
            ("in 8192 pos", "in 9000 pos"), ("batch 5: 20000.000 ms", ""), ("a trial gave the expected proof", ""),
            ("batch 3: 8 requests", "batch 3: 7 requests"), ("4 checks, 8 requests", "4 checks, 7 requests"),
            ("YES: 18435474 bytes", "YES: 1 bytes"), ("batch 15: 50000.000 ms", ""),
            ("7.6 ms after the last line", "7.6 ms after"), ("ISN'T ASKED", "is asked"), ("4 checks", "0 checks"),
            ("batch 15: 50000.000 ms, 18435474", "batch 15: 50000.000 ms, 1"), ("batch 5: 20000", "batch 5: 920000"),
            ("batch 5: 20000.000", "batch 5: 1.000"), ("8 requests, 0.3 s", "8 requests, 5000.0 s"),
            ("began 1.0", "/x/proofs/14 is released: YES: 18435474 bytes, 4 checks, 8 requests, 0.3 s\nbegan 1.0"),
            (middle, "/x/start1/3: a trial gave the expected proof\n" + middle),
            ("whole command 700 s", "whole command 0 s"), ("whole command 700 s", "whole command 700 s\nexit code 1"),
        ):
            self.assertIn(before, log)
            with self.subTest(before=before), self.assertRaises(SystemExit):
                report.proving(log.replace(before, after, 1), 8)
        for before, after in (("loaded in 12.1", "loaded in -12.1"), ("pinned after 102.1", "pinned after 5.0"),
                              ("pinned after 102.1", "pinned after 75.0"),
                              ("pinned after 102.1", "pinned after 700.0"), ("8 requests, 0.3 s", "8 requests, ")):
            with self.subTest(before=before, after=after), self.assertRaises(SystemExit):
                report.proving(log.replace(before, after, 1), 8)
        early = [line for line in log.splitlines() if " is released: " in line or ": a trial " in line]
        rest = [line for line in log.splitlines() if line not in early]
        with self.assertRaisesRegex(SystemExit, "closing trial"):
            report.proving("\n".join(early + rest), 8)
        with self.assertRaisesRegex(SystemExit, "outside the run"):
            report.proving("\n".join(early[:-1] + rest[:-2] + early[-1:] + rest[-2:]), 8)
        with self.assertRaisesRegex(SystemExit, "outside the run"):
            report.proving(log.replace("/x/proofs/14 is released: YES: 18435474 bytes, 4 checks, 8 requests, 0.3 s",
                                       "/x/proofs/14 is released: YES: 18435474 bytes, 4 checks, 8 requests, 400.0 s"), 8)
        pin = "all is pinned after 102.1 s\n"
        with self.assertRaisesRegex(SystemExit, "pinned"):
            report.proving(log.replace(pin, "").replace("batch 2: 20000", pin + "batch 2: 20000"), 8)

    def test_paths_may_hold_any_word(self):
        late = start().replace("pinned after 102.1", "pinned after 104.5")  # pinning may take longer than batch 0
        self.assertEqual(report.proving(late, 8)["seconds"], 20.0)
        for folder in ("/run 1/proofs", "/DEFAULT/proofs", "/x/REFUSED", "/run DEFAULT test/proofs"):
            with self.subTest(folder=folder):
                self.assertEqual(report.proving(start().replace("/x/proofs", folder), 8)["seconds"], 20.0)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "with,comma and=equals"
            shutil.copytree(report.DATA, directory)
            (directory / ".DS_Store").write_bytes(b"")
            with mock.patch.object(report, "DATA", directory), contextlib.redirect_stdout(io.StringIO()) as out:
                report.main([])
            self.assertIn("costs 32.8 times", out.getvalue())

    def test_best_reading_without_warmup(self):
        def read(rows):
            return report.reading(map(json.dumps, rows))

        full = dict(steps=16384, safe=False, failed="memory")
        first = [row(2048, 9e9, 100, 110, 120), row(4096, 1, 200, 210, 220), row(8192, 1, 300, 310, 320),
                 full, row(8192, 1, 400, 410, 420, safe=True)]
        base = read(first)
        self.assertEqual(base, dict(rate=410, steps=8192, plain=410, how="plain", attempts=5, memory=1))
        more = [row(x, 2, x / 10 - 1, x / 10, x / 10 + 1, safe=True) for x in (8192, 6144, 10240, 12288, 4096)]
        more.append(full | dict(safe=True))
        best = read(first + more)
        self.assertEqual((best["rate"], best["steps"]), (1228.8, 12288))
        self.assertIn("costs 1.0 times", list(report.table(base, [report.proving(start(), 8)]))[1])
        doubled = row(4096, 1, 2, 3, 4)
        doubled["rounds"][2]["rate"] *= 2
        bad = [first[:4], first + more[:1] + more[2:], [first[0], doubled, *first[2:]], first + [first[-1]],
               first[:4] + [first[4] | dict(rounds=first[4]["rounds"][:2])],
               first[:3] + [full | dict(failed="exit 1")] + first[4:], first + [more[1]] + more[1:]]
        for i, rows in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(SystemExit):
                read(rows)
        for key, value in (("tokens", 10), ("warmup", True), ("seconds", -2), ("rate", float("nan"))):
            replacement = row(2048, 1, 2, 3, 4)
            replacement["rounds"][1][key] = value
            with self.subTest(key=key), self.assertRaises(SystemExit):
                read([replacement, *first[1:]])

    def test_traffic_estimate(self):
        base = dict(steps=8192, plain=410)
        tokens = 3 * 128 * 1024
        trace = dict(steps=8192, tokens=tokens, seconds=tokens / 820, each=1 / 820, calls=[["AllReduce", 1, 2, tokens / 1640]])
        plain, free = report.without(base, trace)
        self.assertEqual(plain, 410)
        self.assertAlmostEqual(free, 820)
        one = dict(tokens=tokens // 3, each=3 / 820)  # a round alone, with totals that agree
        for change in (dict(steps=2048), one, dict(calls=[]), dict(seconds=3), dict(each=0),
                       dict(calls=trace["calls"] * 2), dict(calls=[["AllReduce", 1, True, 0.1]])):
            why = "incomplete traffic trace" if change is one or change == dict(calls=[]) else "NO ESTIMATE"
            with self.subTest(change=change), self.assertRaisesRegex(SystemExit, why):
                report.without(base, trace | change)
        for total in ("seconds", "each"):
            with self.subTest(missing=total), self.assertRaises(KeyError):  # main() turns it into NO RESULT
                report.without(base, {k: v for k, v in trace.items() if k != total})

    def test_replays_are_not_traced(self):
        seen = []

        def repeat(kinds):
            seen.append({k: os.environ.get(k) for k in prefill.TRACE})
            return {kind: 1e-6 for kind in kinds}

        def run(cmd, env, **_):
            seen.append({k: env.get(k) for k in prefill.TRACE})
            return mock.Mock(returncode=0, stdout='ROW {"tokens": 393216, "calls": [["AllReduce", 1048576, 1]]}')

        first = report.DATA / "prefill-2-1227T0124.jsonl"
        fake = {"cards": mock.Mock(), "prefill": prefill}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fake), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, dict.fromkeys(prefill.TRACE, "old")), mock.patch.object(traffic, "repeat", repeat), \
                mock.patch.object(traffic.subprocess, "run", run):
            traffic.main(f"{first},{report.DATA}/prefill-1227T1615.jsonl", "model", "requests", Path(tmp, "out"))
        self.assertEqual([list(s.values())[:2] for s in seen], [[None, None], ["INFO", "COLL"], [None, None]])

    def test_every_round_is_in_every_trace(self):
        line = ("NCCL INFO AllReduce: opCount 1a sendbuff 0x1 recvbuff 0x2 acc (nil) count 4096 datatype 9 "
                "op 0 root 0 comm 0x3 [nranks=8] stream 0x4 task 0 globalrank 0\n")
        for traced, fine in (([1] * 4, True), ([1, 1, 0, 0], False), ([2, 2, 2, 1], False)):
            with self.subTest(traced=traced), tempfile.TemporaryDirectory() as notes:
                def rounds(*_):
                    for i in range(4):
                        for rank in range(8):
                            with Path(notes, f"trace.{rank}").open("a") as f:
                                f.write(line * traced[i])
                        yield dict(tokens=131072)

                with mock.patch.dict(sys.modules, prefill=mock.Mock(rounds=rounds)), mock.patch.object(traffic.time, "sleep"):
                    if fine:
                        self.assertEqual(traffic.read("model", "requests", "8192", notes),
                                         dict(tokens=393216, calls=[["AllReduce", 8192, 3]]))
                    else:
                        with self.assertRaisesRegex(SystemExit, "round"):
                            traffic.read("model", "requests", "8192", notes)

    def test_calls_are_counted_by_size(self):
        line = ("NCCL INFO {}: opCount {} sendbuff 0x1 recvbuff 0x2 acc (nil) count {} datatype 9 "
                "op 0 root 0 comm 0x3 [nranks={}] stream 0x4 task 0 globalrank 0")
        found = traffic.calls("\n".join(["other", line.format("AllReduce", "1a", 4096, 8),
                                        line.format("AllReduce", "1b", 4096, 8), line.format("AllGather", "2", 10, 8)]))
        self.assertEqual(found, {("AllReduce", 8192): 2, ("AllGather", 20): 1})
        for bad in (line.format("Send", 1, 5, 8), line.format("AllReduce", 1, 5, 4),
                    "NCCL INFO AllReduce: opCount 1 something else"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                traffic.calls(bad)


if __name__ == "__main__":
    unittest.main()
