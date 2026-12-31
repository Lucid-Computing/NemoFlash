"""tools/perf.py and schemas/perf.schema.json (RFC 0015 §1-§3, §7; issue #59).

Logs here are synthetic, written in the prover's batch-line format (upstream prover/main.cpp:624-625).
Manifests are made from the RFC 0016 fixture. Nothing here is a measurement.

Run: python3 -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import perf  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "manifests" / "20270115T081500Z-P1-commit-ultra-bf16.json"
PIN = "ab" * 32


def line(n, ms, size=24_700_000):
    return (f"batch {n}: {ms:.3f} ms, {size} bytes (12.3 ms after the last line; "
            f"the cards' threads lost their CPUs for 0.0 ms)")


def log(seconds, batches=15, size=24_700_000, noise=True):
    out = ["loaded in 812.4 s, 3.21 GB are left"] if noise else []
    for n in range(batches):
        out.append(line(n, (seconds[n] if isinstance(seconds, list) else seconds) * 1e3, size))
        if noise and n == 3:
            out.append("the fullest heap held 900 of 1000 MB on a card, and 10 of 20 MB on the host")
    return "\n".join(out + ["exit code 0"]) + "\n"


def quiet(f, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = f(*args)
    return code, out.getvalue(), err.getvalue()


class Parse(unittest.TestCase):
    def test_line_and_noise(self):
        b = perf.parse(log(20.0))
        self.assertEqual([x["batch"] for x in b], list(range(15)))
        self.assertEqual(b[1], {"batch": 1, "ms": 20000.0, "bytes": 24_700_000, "after_ms": 12.3, "stolen_ms": 0.0})

    def test_regex_is_the_printf(self):
        # prover/main.cpp:624: "batch %d: %.3f ms, %zu bytes (%.1f ms after the last line;
        # the cards' threads lost their CPUs for %.1f ms)\n"
        fmt = ("batch %d: %.3f ms, %d bytes (%.1f ms after the last line; "
               "the cards' threads lost their CPUs for %.1f ms)")
        self.assertRegex(fmt % (7, 20650.7, 25_000_000, 3.0, 1.5), perf.BATCH)
        self.assertNotRegex("batch 7: 20650.7 ms, 25 bytes", perf.BATCH)

    def test_one_start_a_log(self):
        with self.assertRaisesRegex(ValueError, "printed twice"):
            perf.parse(log(20.0) + log(20.0))

    def test_missing_batches(self):
        with self.assertRaisesRegex(ValueError, r"\[9\]"):
            perf.rate(perf.parse(log(20.0, batches=9)), 1000)
        with self.assertRaisesRegex(ValueError, "13"):
            perf.rate(perf.parse(log(20.0, batches=12)), 1000, length_key=True)


class UpstreamArithmetic(unittest.TestCase):
    def test_super_hidden_bf16(self):
        # RFC 0015 §2: 104 x 996 / (8 x 627) ~ 20.6 s a batch for Super's 627 tok/s per H100.
        tokens = 104 * 996
        seconds = tokens / (8 * 627)
        self.assertAlmostEqual(seconds, 20.6, delta=0.06)
        # guide/performance.md:16 says the hidden-bf16 rows ran requests of 995 tokens; 20.6 is that figure.
        self.assertEqual(round(104 * 995 / (8 * 627), 1), 20.6)
        self.assertEqual(round(104 * 995 / (8 * 738), 1), 17.5)  # Maverick, the same sentence
        # The tool, on a log whose batches take that long, gives back 627.
        r = perf.rate(perf.parse(log(seconds)), tokens)
        self.assertAlmostEqual(r["rate_tok_s_gpu"], 627, places=1)
        self.assertEqual(r["batches_timed"], list(range(1, 10)))

    def test_timed_batches_only(self):
        # Batch 0 (loading, pinning) and 10-14 do not count; 1-13 do for length keys.
        secs = [500.0] + [20.0] * 9 + [999.0] * 5
        self.assertAlmostEqual(perf.rate(perf.parse(log(secs)), 8000)["rate_tok_s_gpu"], 8000 / 20 / 8)
        long = perf.rate(perf.parse(log(secs)), 8000, length_key=True)
        self.assertEqual(long["batches_timed"], list(range(1, 14)))
        self.assertAlmostEqual(long["rate_tok_s_gpu"], 13 * 8000 / (9 * 20 + 4 * 999) / 8)


class Records(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.out = self.tmp / "results.jsonl"

    def start(self, i, seconds, room=False, key="ultra-bf16", check=1.2, size=30_000_000, status="done", code=0):
        run_id = f"20270301T00000{i}Z-P1-perf-{key}"
        m = json.loads(FIXTURE.read_text())
        gpus = m["hardware"]["gpus"] * 8
        m.update(run_id=run_id, step="perf", key=key, status=status, exit_code=code,
                 hardware=dict(m["hardware"], gpus=gpus), peak_hbm_bytes=[140_000_000_000] * 8)
        (self.tmp / f"{run_id}.json").write_text(json.dumps(m))
        (self.tmp / f"{run_id}.log").write_text(log(seconds, size=size))
        args = ["record", str(self.tmp / f"{run_id}.log"), "--manifest", str(self.tmp / f"{run_id}.json"),
                "--key", key, "--key-pin", PIN, "--requests", "112", "--tokens-per-request", "996",
                "--baseline-a", "9090", "--out", str(self.out)]
        args += ["--check-s", str(check)] if check is not None else []
        args += ["--room-for-vllm"] if room else []
        return quiet(perf.main, args)

    def test_record_fields_and_targets_pass(self):
        tokens = 112 * 996
        for i, rate in enumerate((90.0, 85.0, 120.0)):
            code, out, err = self.start(i, tokens / (8 * rate))
            self.assertEqual(code, 0, err)
        recs = perf.read_records(self.out)
        self.assertEqual(list(recs[0]), list(perf.FIELDS))
        self.assertAlmostEqual(recs[0]["rate_tok_s_gpu"], 90.0, places=3)  # ms are printed to 3 places
        self.assertAlmostEqual(recs[0]["overhead_A"], 9090 / 90.0, places=3)
        self.assertEqual(recs[0]["peak_hbm_gb"], [140.0] * 8)
        self.assertEqual(recs[0]["tokens_per_batch"], tokens)
        code, out, _ = quiet(perf.main, ["check-targets", str(self.out)])
        self.assertEqual(code, 0, out)
        self.assertIn("PASS    S3 P1 rate at 1K (ultra-bf16, no room for vLLM, P1): median 90.0", out)
        self.assertTrue(out.splitlines()[-1].startswith("targets: PASSED"))
        table = quiet(perf.main, ["table", str(self.out)])[1]
        self.assertIn("| ultra-bf16 | no room for vLLM | P1 | 3 | 90.0 | 85.0-120.0 |", table)

    def test_a_gap_in_sampling_leaves_the_peak_out(self):
        self.assertEqual(self.start(0, 20.0)[0], 0)
        path = next(self.tmp.glob("*-P1-perf-*.json"))
        m = json.loads(path.read_text())
        path.write_text(json.dumps(m | {"notes": "one; " + perf.manifest.HBM_GAP}))
        self.out.unlink()
        args = ["record", str(path.with_suffix(".log")), "--manifest", str(path), "--key", "ultra-bf16", "--key-pin", PIN,
                "--requests", "112", "--tokens-per-request", "996", "--baseline-a", "9090", "--out", str(self.out)]
        self.assertEqual(quiet(perf.main, args)[0], 0)
        self.assertEqual(perf.read_records(self.out)[0]["peak_hbm_gb"], [])
        path.write_text(json.dumps(m | {"sampling_incomplete": True}))
        self.out.unlink()
        self.assertEqual(quiet(perf.main, args)[0], 0)
        rec, = perf.read_records(self.out)
        self.assertEqual((rec["peak_hbm_gb"], rec["peak_rss_gb"]), ([], None))

    def test_never_rounds_up(self):
        tokens = 112 * 996
        for i in range(3):
            self.start(i, tokens / (8 * 79.996))
        code, out, _ = quiet(perf.main, ["check-targets", str(self.out)])
        self.assertEqual(code, 1)
        self.assertIn("FAIL    S3", out)
        self.assertIn("79.99", out)

    def test_proof_and_check_floors(self):
        tokens = 112 * 996
        self.start(0, tokens / (8 * 100), size=64 * 2**20 + 1, check=10.0)
        self.start(1, tokens / (8 * 100), check=None)
        self.start(2, tokens / (8 * 100))
        code, out, _ = quiet(perf.main, ["check-targets", str(self.out)])
        self.assertEqual(code, 1)
        self.assertIn("FAIL    S4 P6 proof size: largest 67108865 bytes", out)
        self.assertIn("PASS    S4 P8 check on one core: slowest 10.0 s", out)

    def test_incomplete(self):
        self.start(0, 112 * 996 / (8 * 100))
        self.start(1, 112 * 996 / (8 * 100), room=True)
        code, out, _ = quiet(perf.main, ["check-targets", str(self.out)])
        self.assertEqual(code, 3)
        self.assertEqual(out.count("MISSING S3"), 2)  # each configuration is judged on its own starts
        self.assertIn("(one run)", quiet(perf.main, ["table", str(self.out)])[1])

    def test_refusals(self):
        with self.assertRaisesRegex(SystemExit, "failed, exit 1"):
            self.start(0, 20.0, status="failed", code=1)
        self.assertEqual(self.start(1, 20.0)[0], 0)
        self.assertEqual(self.start(1, 20.0)[0], 1)  # the same run twice
        with self.assertRaisesRegex(SystemExit, "of key ultra-bf16, not"):
            m = self.tmp / "20270301T000001Z-P1-perf-ultra-bf16.json"
            quiet(perf.main, ["record", str(m.with_suffix(".log")), "--manifest", str(m), "--key", "other",
                              "--key-pin", PIN, "--requests", "8", "--tokens-per-request", "8192",
                              "--out", str(self.out)])

    def test_schema_rejects(self):
        self.start(0, 20.0)
        rec = perf.read_records(self.out)[0]
        self.assertEqual(perf.errors_of(rec), [])
        bad = dict(rec, rate_tok_s_gpu="fast")
        self.assertTrue(perf.errors_of(bad))
        self.assertTrue(perf.errors_of({**rec, "extra": 1}))
        swapped = {k: rec[k] for k in reversed(perf.FIELDS)}
        self.assertIn("order", perf.errors_of(swapped)[0])


if __name__ == "__main__":
    unittest.main()
