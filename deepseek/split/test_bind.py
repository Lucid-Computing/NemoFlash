"""python3 -m split.test_bind CASE PROOFS [--prover PATH] [--verifier PATH]

Use a locally generated toy and the six returned files. Rebuild the checker plan from the local dimensions.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from split.gpu_plan import full
from split.toy import C


def exercise(case, proofs, flags, values):
    plan = values / "plan"
    with (case / "program").open() as f:
        c = json.loads(next(f))["config"]
    full(plan, {k: c[k] for k in C}, test_keys=True)

    def run(*args, refusal=None):
        result = subprocess.run([sys.executable, "-m", "split.bind", plan, values, *args, "--toy", *flags],
                                capture_output=True, text=True)
        if result.returncode != int(refusal is not None) or (refusal is not None and f"NO {refusal}" not in result.stdout):
            raise AssertionError(result.stdout + result.stderr)
        return result.stdout.strip()

    def different(data, offset=0):
        word = int.from_bytes(data[offset:offset + 2], "little")
        changed = bytes(2) if word & 0x7fff else b"\x80\x3f"
        return data[:offset] + changed + data[offset + 2:]

    for folder in (*case.glob("experts[0-9]*"), *case.glob("public[0-9]*")):
        shutil.copytree(folder, values / folder.name)
    bundle = values / "proofs"
    (bundle / "keep/public").mkdir(parents=True)
    files = ("weights.proof", "safeguard.proof", "batch.proof", "keep/index.seal",
             "keep/public/weights.names", "keep/public/safeguard.names")
    for file in files:
        shutil.copyfile(proofs / file, bundle / file)
    print(run(bundle))
    pin = run("--pin")
    print("weights", pin)
    path = values / "experts0" / "gate"
    original = path.read_bytes()
    path.write_bytes(different(original))
    run(bundle, refusal="weights commitment differs")
    print("refused changed gate weight")
    for word in (0x7f80, 0xff80, 0x7fc1):
        path.write_bytes(word.to_bytes(2, "little") + original[2:])
        run("--pin", refusal=f"{path} contains nonfinite bf16")
    print("refused both infinities and NaN")

    for folder in values.glob("experts[0-9]*"):
        shutil.rmtree(folder)
    cached = (bundle, "--weights-id", pin)
    print(run(*cached))
    run(bundle, "--weights-id", "0" * 64, refusal="weights commitment differs")
    for name in ("n", "h", "gate", "up", "y", "small"):
        layer = c["layers"] - 1 if name == "y" else 0
        path = values / f"public{layer}" / name
        original = path.read_bytes()
        offset = 2 if name == "small" else 0  # change the low digit to a different valid expert
        path.write_bytes(different(original, offset))
        run(*cached, refusal="safeguard commitment differs")
        print("refused changed", name)
        path.write_bytes(original)
    path = values / "public0" / "small"
    original = path.read_bytes()
    path.write_bytes(original[:2] + b"\x80\x41" + original[4:])  # low digit 16
    run(*cached, refusal=f"{path} has invalid expert digits")
    path.write_bytes(original)

    for file in files:
        path = bundle / file
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        run(bundle, "--weights-id", pin, refusal="")
        path.write_bytes(original)
    print("refused truncated proofs, seal and names")


if __name__ == "__main__":
    with TemporaryDirectory(dir=".") as scratch:
        exercise(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:], Path(scratch))
