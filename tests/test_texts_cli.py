"""RFC 0010 §1. Run as an unprivileged user on Linux with Python 3.12+ and NumPy.

NEMOFLASH_TEST_FORK=/path/to/trusted/materialized/fork python3 tests/test_texts_cli.py -v

Set KL to that fork's trusted Lean binary directory to check membership as well.
The H200 room is an estimate. These calls check the texts before planning or making a key.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TEXTS = Path(__file__).resolve().parents[1] / "texts" / "ultra-bf16"
FORK = os.environ.get("NEMOFLASH_TEST_FORK")
KL = os.environ.get("KL")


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
