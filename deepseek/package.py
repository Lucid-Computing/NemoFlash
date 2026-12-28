"""Assemble the one-proof package or its answer writer from a local FlashProve clone."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
PIN = "c0b901329435f3060a9b98720529ef1d5575ae69"
OMIT = ("examples/stored", "lean", "lean-spec", "proved", "readable")
# SHA-256 of the original one-code.sha256 minus the six unused modules listed in README.md.
ONE_MANIFEST = "1ec71d41049c1b2970deb1c2c67051cf33348c43fc74f3cc794820e1c044c7e7"


def manifest(root):
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return "".join(f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n"
                   for name in names).encode()


def add_sources(out, *, say):
    fp = out / "flashprove"
    for source, dest in ((HERE / "split", fp / "split"), (HERE / ("say" if say else "one"), out)):
        for path in source.rglob("*"):
            if path.suffix in {".py", ".sh", ".cpp", ".cu"} or path.name in {"config.json", "LICENSE"}:
                target = dest / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, target)
    (fp / "functions/split").mkdir(parents=True)
    shutil.copy(fp / "split/gpu/split.cu", fp / "functions/split")


def package(clone, out, *, say=False):
    git = ["git", "--no-optional-locks", "-C", clone]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != PIN:
        raise SystemExit(f"Expected FlashProve at {PIN}, found {head}")
    if subprocess.check_output([*git, "status", "--porcelain"]):
        raise SystemExit("Use a clean FlashProve clone")
    sources = (clone.resolve(), HERE / "split", HERE / "say", HERE / "one")
    if any(out.resolve().is_relative_to(src) for src in sources):
        raise SystemExit("Keep the output outside the clone and the source folders")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit("Use a new or empty output directory")

    fp = out / "flashprove"
    fp.mkdir(parents=True)
    archive = subprocess.check_output([*git, "archive", PIN, "--", ".", *(":(exclude)" + d for d in OMIT)])
    subprocess.run(["tar", "-xf", "-"], cwd=fp, input=archive, check=True)
    # Apply relative to the exported tree even if OUT sits inside this repository.
    subprocess.run(["git", "apply", HERE / "flashprove.patch"], cwd=fp, check=True,
                   env=os.environ | {"GIT_CEILING_DIRECTORIES": str(out.resolve())})
    add_sources(out, say=say)
    data = manifest(out)
    if not say and hashlib.sha256(data).hexdigest() != ONE_MANIFEST:
        raise SystemExit("The package differs from the recorded one-proof sources")
    name = "code.sha256" if say else "one-code.sha256"
    (out / name).write_bytes(data)
    print(f"{out / name} ({len(data.splitlines())} files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clone", type=Path, metavar="FLASHPROVE_CLONE")
    parser.add_argument("out", type=Path, metavar="OUT")
    parser.add_argument("--say", action="store_true", help="assemble the answer writer")
    args = parser.parse_args()
    package(args.clone, args.out, say=args.say)
