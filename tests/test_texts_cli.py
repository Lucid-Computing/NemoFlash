"""RFC 0010 §1. Run as an unprivileged user on Linux with Python 3.12+ and NumPy.

NEMOFLASH_TEST_FORK=/path/to/trusted/materialized/fork python3 tests/test_texts_cli.py -v

Set KL to that fork's trusted Lean binary directory to check membership as well.
The H200 room is an estimate. These calls check the texts before planning or making a key.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TEXTS = ROOT / "texts" / "ultra-bf16"
FORK = os.environ.get("NEMOFLASH_TEST_FORK")
KL = os.environ.get("KL")


def guide_command(tag):
    guide = ROOT / "docs/blog/proving-nemotron-3-ultra.md"
    [script] = re.findall(rf"^```sh {re.escape(tag)}\n(.*?)\n```$", guide.read_text(), re.M | re.S)
    return script


class VerificationGuide(unittest.TestCase):
    def test_published_commands(self):
        readme = (ROOT / "README.md").read_text()
        for tag in ("reassemble-archive", "quick-check", "overhead-check", "provider-setup", "compare-weight-id"):
            with self.subTest(tag=tag):
                command = guide_command(tag)
                subprocess.run(["sh", "-n"], input=command, text=True, check=True)
                if tag in ("reassemble-archive", "quick-check", "overhead-check"):
                    self.assertIn(f"```sh\n{command}\n```", readme)

    def test_quick_check_stops_when_mktemp_fails(self):
        stub = """sha256sum() { :; }
mktemp() { echo "$PKG"; return 7; }
git() { exit 8; }
"""
        with tempfile.TemporaryDirectory() as pkg:
            result = subprocess.run(["sh"], input=stub + guide_command("quick-check"), text=True,
                                    env=dict(os.environ, PKG=pkg), capture_output=True)
        self.assertEqual(result.returncode, 7, result.stderr)

    def test_provider_checks_log_before_patching_or_deriving(self):
        check = guide_command("provider-setup").split("export KL", 1)[0] + ")"
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "offhost.log"
            env = dict(os.environ, OFFHOST_LOG=str(log))
            self.assertNotEqual(subprocess.run(["sh", "-c", check], env=env).returncode, 0)
            log.touch(exist_ok=False)
            subprocess.run(["sh", "-c", check], env=env, check=True)

    def test_full_check(self):
        script = guide_command("full-lean-check")
        subprocess.run(["sh", "-n"], input=script, text=True, check=True)
        self.assertIn("set -eu", script)
        self.assertNotIn("--quick", script)
        # ultra_build.sh requires a fresh checkout. run/lean.py performs the replay.
        self.assertIn("bash lean/tools/check.sh sum", script)
        self.assertEqual(script.count("lean/tools/check.sh"), 1)
        sequence = ["export ELAN_TOOLCHAIN", "./build.sh fetch", "sh proved/build.sh plain",
                    "./build.sh road verifier proved", "without fast/", "bash run/ultra_build.sh",
                    '"$PKG/verify/recheck.py"']
        positions = [script.index(step) for step in sequence]
        self.assertEqual(positions, sorted(positions))
        # Compare both bundles before building, then verify both with the derived key.
        before, after = script.split("./build.sh fetch")
        for stage in (before, after):
            self.assertIn("for p in one-reply eight-replies; do", stage)
        self.assertEqual(re.findall(r"^\s*\./fp digest (.*?) >", before, re.M), [
            "examples/ultra-bf16.model examples/ultra-bf16.constraints run/ultra-1k-8.par",
            '"$K/model" "$K/constraints" "$K/par"',
        ])
        self.assertIn('cmp "$W/expected.digest" "$W/$p.digest"', before)
        self.assertIn('"$PKG/verify/recheck.py" "$PKG/proofs/$p" "$W/fork" "$W/work"', after)

    def test_weight_id_comparison(self):
        # setup.py writes "weights" for this unlinked plan. fp exports it as "model".
        command = guide_command("compare-weight-id")
        expected = "49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a"
        other = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "provider"
            bundle = Path(tmp) / "proofs/eight-replies"
            (site / "public").mkdir(parents=True)
            bundle.mkdir(parents=True)
            for weight, model in ((expected, expected), (other, expected), (expected, other), (other, other)):
                with self.subTest(weight=weight, model=model):
                    (site / "public/ids.json").write_text(json.dumps({"weights": weight}))
                    (bundle / "commitments.json").write_text(json.dumps({"model": model}))
                    done = subprocess.run(["sh", "-eu"], input=command, text=True, capture_output=True,
                                          env=dict(os.environ, SITE=str(site), PKG=tmp))
                    self.assertEqual(done.returncode, 0 if weight == model == expected else 1, done.stderr)
                    if done.returncode:
                        self.assertIn("Model commitment mismatch", done.stderr)


@unittest.skipUnless(FORK, "set NEMOFLASH_TEST_FORK to run a trusted local FlashProve fork")
class UltraTexts(unittest.TestCase):
    def call(self, *args, expected=0):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("NEMOFLASH_CARD_BYTES", None)
        if args[:2] == ("./fp", "check"):
            env["NEMOFLASH_CARD_BYTES"] = "150.2e9"  # the same estimate as tests/host.py
        result = subprocess.run([sys.executable, *args], cwd=FORK, env=env, capture_output=True)
        self.assertEqual(result.returncode, expected, f"{result.args}\n{result.stdout.decode()}{result.stderr.decode()}")
        return result.stderr if expected else result.stdout

    def test_full_check_digests(self):
        # Exercise only the published comparisons, without downloading or building anything.
        script = guide_command("full-lean-check")
        start = script.index("./fp digest ")
        checks = script[start:].split("\ndone", 1)[0] + "\ndone"
        eight_slots = Path(FORK) / "run/ultra-1k-8.par"
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PKG=tmp, W=tmp)
            for name in ("one-reply", "eight-replies"):
                key = Path(tmp) / "proofs" / name / "key"
                key.mkdir(parents=True)
                for kind in ("model", "constraints"):
                    shutil.copyfile(TEXTS / f"ultra-bf16.{kind}", key / kind)
                shutil.copyfile(eight_slots, key / "par")

            def compare():
                return subprocess.run(["sh", "-eu"], cwd=FORK, env=env, input=checks, text=True, capture_output=True)

            result = compare()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for name in ("one-reply", "eight-replies"):
                with self.subTest(wrong_parameters=name):
                    par = Path(tmp) / "proofs" / name / "key/par"
                    shutil.copyfile(TEXTS / "ultra-bf16.par", par)  # 112 slots
                    result = compare()
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(f"{name}.digest", result.stdout + result.stderr)
                    par.unlink()
                    self.assertNotEqual(compare().returncode, 0)
                    shutil.copyfile(eight_slots, par)

    @unittest.skipUnless(KL, "set KL to the trusted fork's Lean binary directory")
    def test_lean_membership(self):
        # kld check can accept the class even when kld fits rejects the actual member.
        kld = Path(KL).resolve() / "kld"
        model = TEXTS / "ultra-bf16.model"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "lowered"
            self.call("./fp", "lower", "examples/nemotron-ultra.model", out, "--numerics", "bf16", "--context", "8192")
            for member in (out / "model", model):
                result = subprocess.run([kld, "fits", member, model], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads(result.stdout), [1, {}])

            # Keep 256 heads, but ask for 64 per group. Compare the invalid text to
            # itself so a mismatch between member and class cannot cause the refusal.
            invalid = Path(tmp) / "four.model"
            text = model.read_text()
            self.assertEqual(text.count("groups = 8,"), 1)
            invalid.write_text(text.replace("groups = 8,", "groups = 4,"))
            refusal = subprocess.run([kld, "fits", invalid, invalid], capture_output=True, text=True)
            self.assertEqual(refusal.returncode, 1)
            self.assertEqual(refusal.stdout.strip(), "no: Mamba2: its sizes break a rule of the block")

    def test_lower_and_check(self):
        model = TEXTS / "ultra-bf16.model"
        constraints = TEXTS / "ultra-bf16.constraints"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "lowered"
            self.call("./fp", "lower", "examples/nemotron-ultra.model", out, "--numerics", "bf16", "--context", "8192")
            lowered = out / "model"
            self.assertEqual(self.call("./fp", "digest", lowered), self.call("./fp", "digest", model))

            # A matching model digest alone cannot pair M with constraints for UltraBf16.
            refusal = self.call("./fp", "check", lowered, constraints, expected=1)
            self.assertEqual(refusal.strip(), b"NO: a block is for UltraBf16, and the model is M")

            # Resolve the reference against the named draft before printing both blocks together.
            pair = Path(tmp) / "pair"
            canonical = self.call("-m", "statement.specified", "print", model, constraints)
            self.assertEqual(canonical.partition(b"\nconstraints ")[0], lowered.read_bytes())
            pair.write_bytes(canonical)

            for name in ("ultra-bf16.par", "ultra-bf16-8K.par"):
                with self.subTest(parameters=name):
                    par = TEXTS / name
                    self.assertEqual(self.call("./fp", "digest", model, constraints, par),
                                     self.call("./fp", "digest", pair, par))
                    for files in ((model, constraints), (pair,)):
                        self.assertEqual(self.call("./fp", "check", *files, par).splitlines()[-1], b"yes")


if __name__ == "__main__":
    unittest.main()
