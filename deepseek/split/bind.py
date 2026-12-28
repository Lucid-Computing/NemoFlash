"""Check Linear against local public rows and expert matrices, using the direct Rust verifier.

python3 -m split.bind PLAN VALUES PROOFS [--weights-id ID] [--toy]
python3 -m split.bind PLAN VALUES --pin [--toy]   # expert ID only, once per release and frame

Only PROOFS comes from the prover (job.sh's out/). PLAN is the checker's own split.gpu_plan.full output.
VALUES holds publicN/ and, unless already pinned, expertsN/. Keep the local files immutable while checking.
"""
import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plan import master
from run.seeds import H


def validate(folder, c, stack):
    d, n, e = c["width"], c["neurons"], c["experts"]
    rows = c["cards"] * c["slots"] * c["positions"]
    if stack == "weights":
        prefix, lengths = "experts", dict.fromkeys(("gate", "up", "down"), e * d * n)
    else:
        prefix = "public"
        lengths = {k: rows * x for k, x in dict(n=d, h=n, gate=n, up=n, y=d, small=8).items()}
        if c.get("edge"):
            lengths.update({k + "_g": lengths[k] for k in ("gate", "up", "y")})
    for i in range(c["layers"]):
        for name, count in lengths.items():
            path = folder / f"{prefix}{i}" / name
            if path.stat().st_size != count * 2:
                raise ValueError(f"{path} has the wrong length")
            words = np.memmap(path, mode="r", dtype="<u2")
            for j in range(0, count, 1 << 22):
                if ((words[j:j + (1 << 22)] & 0x7f80) == 0x7f80).any():
                    raise ValueError(f"{path} contains nonfinite bf16")
            if name == "small":
                x = (words.astype(np.uint32) << 16).view(np.float32).reshape(rows, 8)
                hi, lo = x[:, 0], x[:, 1]
                if ((words & 0x8000).any() or (x != np.floor(x)).any() or x[:, 2:].any()
                        or (lo >= 16).any() or (hi >= e).any() or (hi * 16 + lo >= e).any()):
                    raise ValueError(f"{path} has invalid expert digits or padding")
            if c.get("edge") and (name in ("n", "h") or name.endswith("_g")):
                x = (words.astype(np.uint32) << 16).view(np.float32).astype(float)
                g = name.endswith("_g")
                scaled = np.ldexp(x, 39 if g else 31)
                if ((scaled != np.trunc(scaled)).any() or (np.abs(x) > 2.**(54 if g else 40)).any()
                        or g and (x < 0).any()):
                    raise ValueError(f"{path} outside the rounding proof's bounds")


def public_key(keep, stack):
    """Write a fresh first-table key for this all-public function only."""
    label = {"weights": b"published", "safeguard": b"split/public"}[stack]
    with os.fdopen(os.open(keep / "key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(H(9, label) + b"keyed streams".ljust(72, b"\0"))


def recommit(o, stack, work):
    """Run only the trusted first-table setup. The helper's .head begins with 32 bytes of sizes."""
    setup = master.alone(o.plan / "setup", stack, work / f"{stack}.setup")
    program = master.write(setup, work / f"{stack}.master")
    with program.open() as f:
        header = json.loads(next(f))
    c = header["config"]
    if "private" in c or "padding" in c or header["toy"] != o.toy:
        raise ValueError("expected a raw Linear setup with matching toy setting")
    validate(o.values, c, stack)
    keep = work / stack
    keep.mkdir(mode=0o700)
    flags = ["--test-keys"] if o.toy else []
    if not o.toy:
        public_key(keep, stack)
    prover, *extra = shlex.split(o.prover)
    subprocess.run([prover, program, work / f"{stack}.unused", "--keep", keep, "--weights", o.values, *flags, *extra],
                   check=True, stdout=subprocess.DEVNULL)
    head = (keep / f"{stack}.head").read_bytes()
    frame = header["model" if stack == "weights" else stack].encode()
    inner = H(1, head[64:] + head[32:64] + bytes(6))
    return H(7, frame + inner).hex()


def verify(o, expected):
    def run(program, proof, *args):
        result = subprocess.run([o.verifier, program, proof, *args, *(["--toy"] if o.toy else [])],
                                check=True, text=True, stdout=subprocess.PIPE)
        lines = result.stdout.splitlines()
        if not lines or not lines[-1].startswith("YES TOY:" if o.toy else "YES:"):
            raise ValueError(f"no verdict for {program}")
        return {name: pair for name, *pair in map(str.split, lines) if name in (*expected, "index")}

    # Use the checker's audited programs verbatim. Replanning from a marked setup would use toy targets.
    seal = o.proofs / "keep/index.seal"
    checked = run(o.plan / "index", os.devnull, "--seal", seal)
    args = ["--seal", seal]
    for stack, wanted in expected.items():
        proof = o.proofs / f"{stack}.proof"
        result = run(o.plan / f"{stack}.once", proof)
        if result[stack][0] != wanted:
            raise ValueError(f"{stack} commitment differs from checker values")
        checked[stack] = result[stack]
        args += ["--head", f"{stack}={proof}", "--names", f"{stack}={o.proofs}/keep/public/{stack}.names"]
    batch = run(o.plan / "program", o.proofs / "batch.proof", *args)
    if set(checked) != {"weights", "safeguard", "index"} or batch != checked:
        raise ValueError("the batch used other stack IDs, heads or index")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plan", type=Path)
    parser.add_argument("values", type=Path)
    parser.add_argument("proofs", nargs="?", type=Path)
    parser.add_argument("--weights-id", help="trusted hex ID previously obtained with --pin")
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--toy", action="store_true", help="match plans marked for deterministic --test-keys")
    parser.add_argument("--prover", help="trusted setup command with optional prover arguments")
    parser.add_argument("--verifier", default="verifier/target/release/verifier")
    o = parser.parse_args()
    o.prover = o.prover or ("cpu/prove" if o.toy else "build/prove")
    if o.pin == bool(o.proofs) or o.pin and o.weights_id is not None:
        parser.error("give either PROOFS [--weights-id ID] or --pin")
    with (o.plan / "program").open() as f:
        h = json.loads(next(f))
    if not h.get("safeguard", "").startswith("DeepSeek's public expert rows,") or h["toy"] != o.toy:
        raise ValueError("expected the two-stack Linear plan with matching toy setting")
    with TemporaryDirectory(dir=".") as tmp:
        work = Path(tmp)
        weights = o.weights_id if o.weights_id is not None else recommit(o, "weights", work)
        if o.pin:
            print(weights)
            return
        verify(o, {"weights": weights, "safeguard": recommit(o, "safeguard", work)})
    print("YES TOY (test keys)" if o.toy else "YES")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print("NO", error)
        raise SystemExit(1)
