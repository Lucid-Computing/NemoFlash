#!/usr/bin/env python3
"""The FlashProve fork's patch queue, carried here until the fork repository exists. RFC 0002.

fork/patches/ holds the queue as `git format-patch` files on the upstream pin
(configs/flashprove-limits.json `upstream_commit`). RFC 0002 makes the fork the
source of truth; until a maintainer creates it, this folder is the queue, and
`git am --keep-non-patch fork/patches/*.patch` on `ultra/0.20.0` moves it there unchanged.

  python3 tools/fork.py materialize DIR [--upstream URL_OR_PATH]
      clone upstream at the pin into DIR (new or empty), check the pin, make branch
      ultra/0.20.0 and apply the queue with git am
  python3 tools/fork.py check [DIR]
      lint an applied queue (materialized into a temporary folder if DIR is not given):
      the base is the pin; each commit is tagged [rfcNNNN k/n] and ends NemoFlash-RFC: NNNN;
      series are contiguous and numbered 1..n; NEMOFLASH.md lists every series; listed keys'
      files are untouched; no weights, tokenizers or configs are added; every changed .py
      file compiles. Nothing of upstream is run: compiling only parses.
  python3 tools/fork.py export DIR
      write DIR's commits since the pin into fork/patches (for maintainers after an edit)
  python3 tools/fork.py submodule [--path DIR]
      the fork as this repository mounts it (third_party/flashprove, RFC 0002 §1): its HEAD is the
      commit this repository records, its merge base with the pin is the pin, and its queue passes
      check's lint. Absent, it says MISSING and exits 3.

Exit codes follow upstream's tests: 0 ok, 1 FAIL, 3 MISSING (git or the network).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHES = ROOT / "fork" / "patches"
SUBMODULE = ROOT / "third_party" / "flashprove"  # RFC 0002 §1
LIMITS = json.loads((ROOT / "configs" / "flashprove-limits.json").read_text())
PIN = LIMITS["upstream_commit"]
UPSTREAM = f"https://github.com/{LIMITS['upstream']}.git"
BRANCH = "ultra/" + LIMITS["upstream_version"]
LISTED = ("client/kits.txt", "run/plans.sums", "run/lean.sums", "readable/Sets/")  # RFC 0002 §3 rule 6
BARRED = re.compile(r"(^|/)(config\.json|tokenizer\.json|tokenizer_config\.json)$|\.(safetensors|bin|gguf|pt|pth)$")
TAG = re.compile(r"^\[rfc(\d{4}) (\d+)/(\d+)\] \S")
IDENTITY = ["-c", "user.name=NemoFlash maintainers", "-c", "user.email=maintainers@nemoflash.invalid"]


class Failed(Exception):
    pass


def git(*args, cwd: Path, check=True) -> str:
    out = subprocess.run(["git", *IDENTITY, *args], cwd=cwd, capture_output=True, text=True)
    if check and out.returncode:
        raise Failed(f"git {' '.join(args)}: {out.stderr.strip() or out.stdout.strip()}")
    return out.stdout


def materialize(folder: Path, upstream: str = UPSTREAM) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise Failed(f"{folder} is not empty; give a new folder (never delete one to start again)")
    git("init", "-q", cwd=folder)
    git("fetch", "-q", "--depth", "1", upstream, PIN, cwd=folder)
    git("checkout", "-q", "-b", BRANCH, "FETCH_HEAD", cwd=folder)
    if (head := git("rev-parse", "HEAD", cwd=folder).strip()) != PIN:
        raise Failed(f"upstream gave {head}, not the pin {PIN}")
    patches = sorted(PATCHES.glob("*.patch"))
    if patches:
        git("am", "-q", "--keep-non-patch", "--committer-date-is-author-date", *map(str, patches), cwd=folder)
    return folder


def commits(folder: Path) -> list[tuple[str, str]]:
    """(sha, message) since the pin, oldest first."""
    out = git("log", "--reverse", "--format=%H%x00%B%x01", f"{PIN}..HEAD", cwd=folder)
    return [tuple(x.strip("\n").split("\x00", 1)) for x in out.split("\x01") if x.strip()]


def lint(folder: Path) -> list[str]:
    errors = []
    if git("merge-base", PIN, "HEAD", cwd=folder).strip() != PIN:
        errors.append("the queue does not sit on the upstream pin")
    series: list[list] = []  # [rfc, n, last k]
    for sha, message in commits(folder):
        subject, short = message.splitlines()[0], sha[:10]
        m = TAG.match(subject)
        if not m:
            errors.append(f"{short}: subject is not tagged [rfcNNNN k/n]: {subject!r}")
            continue
        rfc, k, n = m.group(1), int(m.group(2)), int(m.group(3))
        if f"NemoFlash-RFC: {rfc}" not in message.splitlines():
            errors.append(f"{short}: no 'NemoFlash-RFC: {rfc}' line")
        for word in ("Why:", "Touches:", "Tests:"):
            if not any(line.startswith(word) for line in message.splitlines()):
                errors.append(f"{short}: no '{word}' line (RFC 0002 §3)")
        if series and series[-1][0] == rfc and series[-1][2] < series[-1][1]:
            if (k, n) != (series[-1][2] + 1, series[-1][1]):
                errors.append(f"{short}: rfc{rfc} {k}/{n} follows {series[-1][2]}/{series[-1][1]}")
            series[-1][2] = k
        else:
            if series and series[-1][2] != series[-1][1]:
                errors.append(f"rfc{series[-1][0]}: series ends at {series[-1][2]}/{series[-1][1]}")
            if any(s[0] == rfc for s in series):
                errors.append(f"{short}: rfc{rfc} has a second series; one series an RFC, contiguous")
            if k != 1:
                errors.append(f"{short}: rfc{rfc} starts at {k}/{n}")
            series.append([rfc, n, k])
    if series and series[-1][2] != series[-1][1]:
        errors.append(f"rfc{series[-1][0]}: series ends at {series[-1][2]}/{series[-1][1]}")
    index = (folder / "NEMOFLASH.md").read_text() if (folder / "NEMOFLASH.md").exists() else ""
    rows = re.findall(r"^\| (\d+) \| (\d{4}) \|", index, re.M)
    if [r for _, r in rows] != [s[0] for s in series] or [int(i) for i, _ in rows] != list(range(1, len(rows) + 1)):
        errors.append(f"NEMOFLASH.md lists series {rows}, and the log has {[s[0] for s in series]}")
    changed = [x for x in git("diff", "--name-only", "--no-renames", PIN, "HEAD", cwd=folder).splitlines() if x]
    added = set(git("diff", "--name-only", "--diff-filter=A", PIN, "HEAD", cwd=folder).splitlines())
    errors += [f"{x}: a listed key's file changed (RFC 0002 §3 rule 6)" for x in changed if x.startswith(LISTED)]
    errors += [f"{x}: no weights, tokenizers or configs in the fork (RFC 0002 §7)" for x in added if BARRED.search(x)]
    for x in changed:
        if x.endswith(".py") and (folder / x).exists():
            try:
                compile((folder / x).read_text(), x, "exec")  # parses; runs nothing
            except SyntaxError as e:
                errors.append(f"{x}: {e}")
    if bad := git("diff", "--check", PIN, "HEAD", cwd=folder, check=False).strip():
        errors.append("whitespace errors:\n" + bad)
    return errors


def gitlink(folder: Path) -> str | None:
    """The commit that the superproject records for the submodule at folder, or None if folder is no submodule."""
    top = git("rev-parse", "--show-superproject-working-tree", cwd=folder, check=False).strip()
    if not top:
        return None
    rel = folder.resolve().relative_to(Path(top).resolve()).as_posix()
    entry = git("ls-files", "--stage", "--", rel, cwd=Path(top), check=False).split()
    return entry[1] if entry[:1] == ["160000"] else None


def submodule(folder: Path) -> list[str]:
    """The mounted fork's problems: HEAD against the recorded commit, the merge base with the pin, then lint."""
    errors = []
    head = git("rev-parse", "HEAD", cwd=folder).strip()
    if (recorded := gitlink(folder)) and recorded != head:
        errors.append(f"HEAD is {head[:10]}, and this repository records {recorded[:10]} (git submodule update)")
    if (base := git("merge-base", PIN, "HEAD", cwd=folder, check=False).strip()) != PIN:
        return errors + [f"HEAD's merge base with the pin is {base[:10] or 'none'}, not {PIN[:10]} (configs/flashprove-limits.json)"]
    return errors + lint(folder)


def export(folder: Path) -> int:
    for p in PATCHES.glob("*.patch"):
        p.unlink()
    PATCHES.mkdir(parents=True, exist_ok=True)
    git("format-patch", "-q", "--zero-commit", "--no-signature", "-o", str(PATCHES), f"{PIN}..HEAD", cwd=folder)
    print(f"{len(list(PATCHES.glob('*.patch')))} patches in {PATCHES.relative_to(ROOT)}")
    return 0


def check_submodule(folder: Path) -> int:
    shown = folder.resolve().relative_to(ROOT).as_posix() if folder.resolve().is_relative_to(ROOT) else str(folder)
    if not (folder / ".git").exists():
        print(f"MISSING: {shown}, the fork's submodule (RFC 0002 §1 adds it once the fork repository exists)")
        return 3
    if git("cat-file", "-t", PIN, cwd=folder, check=False).strip() != "commit":
        print(f"MISSING: the pin {PIN} is not in {shown}'s history (git -C {shown} fetch --unshallow)")
        return 3
    try:
        errors, n = submodule(folder), len(commits(folder))
    except Failed as e:
        print(f"FAIL: {e}")
        return 1
    for line in errors:
        print(f"FAIL: {line}")
    print(f"submodule check: {shown} has {n} commits on {PIN[:10]}, {len(errors)} problem(s)" + ("" if errors else "; ok"))
    return 1 if errors else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("dir", type=Path)
    m.add_argument("--upstream", default=UPSTREAM, help="a URL or a local clone that has the pin")
    c = sub.add_parser("check")
    c.add_argument("dir", type=Path, nargs="?")
    c.add_argument("--upstream", default=UPSTREAM)
    e = sub.add_parser("export")
    e.add_argument("dir", type=Path)
    s = sub.add_parser("submodule")
    s.add_argument("--path", type=Path, default=SUBMODULE, help="the fork's checkout (default third_party/flashprove)")
    a = ap.parse_args(argv)
    if not shutil.which("git"):
        print("MISSING: git")
        return 3
    if a.cmd == "submodule":
        return check_submodule(a.path)
    try:
        if a.cmd == "materialize":
            materialize(a.dir, a.upstream)
            print(f"{a.dir}: {BRANCH} = upstream {PIN[:10]} + {len(commits(a.dir))} commits")
            return 0
        if a.cmd == "export":
            return export(a.dir)
        with tempfile.TemporaryDirectory() as tmp:
            folder = a.dir or materialize(Path(tmp) / "fork", a.upstream)
            errors = lint(folder)
            n = len(commits(folder))
    except Failed as e:
        print(f"FAIL: {e}")
        return 1
    for line in errors:
        print(f"FAIL: {line}")
    print(f"fork check: {n} commits on {PIN[:10]}, {len(errors)} problem(s)" + ("" if errors else "; ok"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
