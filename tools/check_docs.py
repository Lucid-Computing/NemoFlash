#!/usr/bin/env python3
"""Lint NemoFlash's design documents.

Checks, with no third-party dependencies:
  1. Every RFC in rfcs/ (except the template) has well-formed front matter with
     the required keys, a status from the allowed set, a number that matches
     its file name, and dependencies that name existing RFCs (and no cycles).
  2. rfcs/README.md's index lists every RFC exactly once, with the same title
     and status as the RFC itself.
  3. Every relative Markdown link in the repository's .md files resolves to an
     existing file (anchors are not checked; `upstream:` references are not
     links and are ignored).
  4. No numeric claim in docs/ or rfcs/ goes untagged beyond the listed debt
     (tools/evidence.py: the ratchet on AGENTS.md's evidence standard).

Exit 0 when clean, 1 with one line per problem otherwise.
Usage: python3 tools/check_docs.py [REPO_ROOT]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REQUIRED = ("rfc", "title", "status", "authors", "created", "updated",
            "depends-on", "milestone", "upstream-pin")
STATUSES = {"draft", "review", "accepted", "implemented", "superseded", "rejected"}
RFC_NAME = re.compile(r"^(\d{4})-[a-z0-9-]+\.md$")
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
INDEX_ROW = re.compile(r"^\|\s*\[(\d{4})\]\(([^)]+)\)\s*\|\s*([^|]+?)\s*\|\s*([a-z]+)\s*\|")
SKIP_DIRS = {".git", "node_modules", "target", "out", ".venv", "venv"}


def parse_front_matter(text: str) -> dict[str, str] | None:
    """Return the flat key/value pairs of a leading '---' block, or None."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end < 0:
        return None
    fields: dict[str, str] = {}
    for line in text[4:end].splitlines():
        line = line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            return None
        fields[key.strip()] = value.strip()
    return fields


def parse_list(value: str) -> list[str]:
    value = value.strip()
    if not (value.startswith("[") and value.endswith("]")):
        return []
    return [v.strip() for v in value[1:-1].split(",") if v.strip()]


def check_rfcs(root: Path, errors: list[str]) -> dict[str, dict[str, str]]:
    rfcs: dict[str, dict[str, str]] = {}
    for path in sorted((root / "rfcs").glob("*.md")):
        if path.name in ("README.md", "0000-template.md"):
            continue
        rel = path.relative_to(root)
        m = RFC_NAME.match(path.name)
        if not m:
            errors.append(f"{rel}: file name must be NNNN-kebab-title.md")
            continue
        fm = parse_front_matter(path.read_text(encoding="utf-8"))
        if fm is None:
            errors.append(f"{rel}: missing or malformed front matter")
            continue
        for key in REQUIRED:
            if key not in fm:
                errors.append(f"{rel}: front matter lacks '{key}'")
        if fm.get("rfc") != m.group(1):
            errors.append(f"{rel}: rfc number {fm.get('rfc')!r} != file number {m.group(1)}")
        if fm.get("status") not in STATUSES:
            errors.append(f"{rel}: status {fm.get('status')!r} not in {sorted(STATUSES)}")
        heading = f"# RFC {m.group(1)}: {fm.get('title', '')}"
        if heading not in path.read_text(encoding="utf-8"):
            errors.append(f"{rel}: expected heading line '{heading}'")
        fm["_path"] = str(rel)
        rfcs[m.group(1)] = fm
    for num, fm in rfcs.items():
        for dep in parse_list(fm.get("depends-on", "[]")):
            if dep not in rfcs:
                errors.append(f"{fm['_path']}: depends on unknown RFC {dep}")
    # Cycle check (depth-first).
    state: dict[str, int] = {}

    def visit(n: str, stack: list[str]) -> None:
        state[n] = 1
        for dep in parse_list(rfcs[n].get("depends-on", "[]")):
            if dep not in rfcs:
                continue
            if state.get(dep) == 1:
                errors.append(f"rfcs: dependency cycle {' -> '.join(stack + [n, dep])}")
            elif state.get(dep) is None:
                visit(dep, stack + [n])
        state[n] = 2

    for n in rfcs:
        if n not in state:
            visit(n, [])
    return rfcs


def check_index(root: Path, rfcs: dict[str, dict[str, str]], errors: list[str]) -> None:
    index = root / "rfcs" / "README.md"
    if not index.exists():
        errors.append("rfcs/README.md: missing index")
        return
    seen: dict[str, int] = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        m = INDEX_ROW.match(line)
        if not m:
            continue
        num, target, title, status = m.groups()
        seen[num] = seen.get(num, 0) + 1
        fm = rfcs.get(num)
        if fm is None:
            errors.append(f"rfcs/README.md: lists RFC {num}, which does not exist")
            continue
        if Path(fm["_path"]).name != Path(target).name:
            errors.append(f"rfcs/README.md: RFC {num} links {target}, file is {fm['_path']}")
        if title != fm.get("title"):
            errors.append(f"rfcs/README.md: RFC {num} title {title!r} != {fm.get('title')!r}")
        if status != fm.get("status"):
            errors.append(f"rfcs/README.md: RFC {num} status {status!r} != {fm.get('status')!r}")
    for num in rfcs:
        if seen.get(num, 0) != 1:
            errors.append(f"rfcs/README.md: RFC {num} listed {seen.get(num, 0)} times, expected once")


def markdown_files(root: Path):
    for path in root.rglob("*.md"):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        yield path


def check_links(root: Path, errors: list[str]) -> None:
    for path in markdown_files(root):
        text = path.read_text(encoding="utf-8")
        # Ignore fenced code blocks.
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for target in LINK.findall(text):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue  # URL, mailto:, upstream:, or in-page anchor
            file_part = target.split("#", 1)[0]
            if not file_part:
                continue
            resolved = (path.parent / file_part).resolve()
            if not resolved.exists():
                errors.append(f"{path.relative_to(root)}: broken link {target}")


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parent.parent)
    errors: list[str] = []
    rfcs = check_rfcs(root, errors)
    check_index(root, rfcs, errors)
    check_links(root, errors)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evidence
    evidence.check(root, errors)
    for e in errors:
        print(e)
    print(f"check_docs: {len(rfcs)} RFCs, {len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
