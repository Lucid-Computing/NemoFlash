#!/usr/bin/env python3
"""Evidence tags in docs/ and rfcs/: a ratchet, so that no new claim goes untagged.

AGENTS.md asks that every factual claim in docs/ and rfcs/ carry one tag: [up], [hf], [ours],
[est], [measured] or [web]. A machine cannot tell a claim from prose, so this tool takes a
proxy: a *numeric block* is a paragraph, list item or table row that holds a number a claim
would hold (a size, a count, a unit, a rate), once the numbers that are names are taken out
(RFC and issue numbers, dates, versions, section marks, hashes, line numbers, code spans,
link targets, bound names like B4). A numeric block is *covered* when it carries a tag, or:
  - a table row, when its table's header does, or its caption (the heading, paragraph or list
    item just above it), or the paragraph just after it (a source note);
  - a list item, when its list's lead-in (a heading just above it, or a paragraph ending in ':') does,
    or, for a nested item, when its parent item ends in ':' and is covered.
Blocks under a "References" heading are citations, not claims, and are skipped.

The repository started with many untagged numeric blocks. Their fingerprints (sha256 of the
block's text with whitespace collapsed, 16 hex digits) are listed in EVIDENCE_BASELINE, and
`check` fails on any untagged numeric block not listed there. So a new or edited block must be
tagged ("touch it, tag it"), and the list only shrinks: `check` also fails while the list
names blocks that are no longer there or are now tagged, until `prune` drops them.

  python3 tools/evidence.py check            # exit 0 clean, 1 with one line per problem
  python3 tools/evidence.py show [PATH...]   # the untagged blocks, listed or not, to work the debt down
  python3 tools/evidence.py stats            # per file: numeric blocks, untagged, listed
  python3 tools/evidence.py prune            # drop listed blocks that are gone or now tagged
  python3 tools/evidence.py baseline         # list every untagged block anew (maintainers; say why in the commit)

Dependency-free. tools/check_docs.py runs `check` as its fourth check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_BASELINE = Path("docs/evidence-baseline.json")
NOT_CLAIMS = {"docs/ROADMAP.md"}  # the issue tracker's plan: statuses and links, not claims

TAG = re.compile(r"\[(?:up|hf|ours|est|measured|web)(?:[\]:,;\s])")
UNIT = (r"%|GB|GiB|TB|TiB|MB|MiB|KiB|kB|B|bytes|h|min|s|ms|us|µs|tok/s|tokens|×|x|M|K|k|G|T|bits|W|"
        r"cores|cards|layers|heads|experts|params|weights|rows|replies|prompts")
NUM = re.compile(r"(?<![\w.#§/^-])(\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?)(?:\s?(" + UNIT + r"))?(?![\w/])")
NAMES = [re.compile(p) for p in (
    r"`[^`]*`",                       # code spans
    r"\]\([^)]*\)",                   # link targets
    r"\bRFCs? \d{4}(?:[,/ and]+\d{4})*",
    r"\b\d{4}-\d\d-\d\d(?:T[\d:]+Z)?\b",  # dates
    r"§\s?\d+(?:\.\d+)*",             # section marks
    r"\bv?\d+\.\d+\.\d+(?:\.\w+)?\b",  # versions
    r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b",  # hashes
    r"#\d+",                          # issue numbers
    r"\b[A-Z]{1,2}\d+(?:\.\d+)?\b",   # names like B4, P1, R2, A3, S7, D8, V1, H200
    r"[\w./-]+:\d+(?:[-,]\d+)*",      # path:line
    r"\bsm_\d+a?\b",
    r"\b\d+(?:st|nd|rd|th)\b",
    r"\(\d{4}[a-z]?\)",               # (1963): a cited year
    r"\b(?:19|20)\d\d\b",             # years
    r"\[\d+\]",                       # footnote marks
    r"\b0\d{3}\b",                    # bare RFC numbers: 0005, 0014–0016
    r"\blines? \d+(?:\s*[-–,]\s*\d+)*",  # line references
)]


@dataclass
class Block:
    line: int
    text: str
    kind: str        # "para", "item", "row"
    group: int       # blocks of one table or one list share a group
    lead: int        # the group's lead-in block (index), or -1
    indent: int = 0  # a list item's indent: a nested item's lead-in is its parent item

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(" ".join(self.text.split()).encode()).hexdigest()[:16]


def numbers(text: str) -> list[str]:
    """The numbers in TEXT that a claim would hold, once the numbers that are names are taken out."""
    for p in NAMES:
        text = p.sub(" ", text)
    out = []
    for m in NUM.finditer(text):
        digits = m.group(1).replace(",", "")
        if m.group(2) or not re.fullmatch(r"\d", digits):  # a bare digit is a count in prose: "two", "3 steps"
            out.append(m.group(0))
    return out


def tagged(text: str) -> bool:
    return bool(TAG.search(text + " "))


def blocks(text: str) -> list[Block]:
    """Paragraphs, list items and table rows outside front matter, code, comments and References."""
    out: list[Block] = []
    cur: list[str] = []
    state = {"kind": "para", "start": 0, "group": 0, "lead": -1, "group_lead": -1, "indent": 0}
    in_code = in_comment = skip = False
    prev = None          # the kind of the last non-blank line: "para", "item", "row" or None after a heading
    lines = text.splitlines()
    body = 0
    if lines and lines[0] == "---":
        body = next((i + 1 for i in range(1, len(lines)) if lines[i] == "---"), 0)

    def flush() -> None:
        if cur:
            out.append(Block(state["start"], " ".join(cur), state["kind"], state["group"], state["lead"],
                             state["indent"] if state["kind"] == "item" else 0))
            cur.clear()

    def begin(kind: str, n: int, new_group: bool) -> None:
        flush()
        if new_group:
            state["group"] += 1
            last = out[-1] if out else None
            leads = last and (last.kind == "head" or (kind == "row" and last.kind == "item") or (
                last.kind == "para" and (kind == "row" or last.text.rstrip().endswith(":"))))
            state["lead"] = state["group_lead"] = len(out) - 1 if kind in ("item", "row") and leads else -1
        state["kind"], state["start"] = kind, n

    for n, raw in enumerate(lines[body:], body + 1):
        s = raw.strip()
        if s.startswith(("```", "~~~")):
            flush(); in_code = not in_code; continue
        if in_code:
            continue
        if in_comment or s.startswith("<!--"):
            flush(); in_comment = "-->" not in s; continue
        if s.startswith("#"):
            flush(); prev = None
            skip = bool(re.match(r"#+\s+(References|Sources|Bibliography)\b", s, re.I))
            state["group"] += 1
            out.append(Block(n, s, "head", state["group"], -1))  # context only: a heading is not a claim
            continue
        if skip:
            continue
        if not s:
            flush()
            if prev == "row":
                prev = None
            continue
        if s.startswith("|"):
            if set(s.replace("|", "").strip()) <= set("-: "):
                continue
            begin("row", n, prev != "row")
            cur.append(s); flush(); prev = "row"
            continue
        if re.match(r"([-*+]|\d+[.)])\s+", s):
            begin("item", n, prev != "item")
            indent = len(raw) - len(raw.lstrip())
            parent = next((j for j in range(len(out) - 1, -1, -1)
                           if out[j].kind == "item" and out[j].group == state["group"] and out[j].indent < indent), -1)
            state["lead"] = parent if parent >= 0 and out[parent].text.rstrip().endswith(":") else state["group_lead"]
            cur.append(s); prev = "item"
            state["indent"] = indent
            continue
        if prev == "item" and raw.startswith((" ", "\t")):
            if not cur:
                begin("item", n, False)
            cur.append(s)
            continue
        if not cur or state["kind"] != "para":
            begin("para", n, True)
        cur.append(s); prev = "para"
    flush()
    return out


def covered(bl: list[Block], i: int) -> bool:
    b = bl[i]
    if tagged(b.text):
        return True
    if b.kind == "row":
        rows = [x for x in bl if x.kind == "row" and x.group == b.group]
        if rows and tagged(rows[0].text):
            return True
        first, last = bl.index(rows[0]), bl.index(rows[-1])
        if rows[0].lead >= 0 and tagged(bl[rows[0].lead].text):
            return True
        after = bl[last + 1] if last + 1 < len(bl) else None
        if after and after.kind == "para" and tagged(after.text):
            return True
    if b.kind == "item" and b.lead >= 0:
        lead = bl[b.lead]
        return tagged(lead.text) if lead.kind != "item" else covered(bl, b.lead)
    return False


def documents(root: Path) -> list[Path]:
    docs = sorted(p for p in (root / "docs").rglob("*.md"))
    rfcs = sorted(p for p in (root / "rfcs").glob("[0-9][0-9][0-9][0-9]-*.md"))
    return [p for p in docs + rfcs if p.relative_to(root).as_posix() not in NOT_CLAIMS]


def untagged(root: Path) -> dict[str, list[Block]]:
    """{relative path: [untagged numeric blocks]} for every document in scope."""
    out = {}
    for p in documents(root):
        bl = blocks(p.read_text(encoding="utf-8"))
        out[p.relative_to(root).as_posix()] = [b for i, b in enumerate(bl)
                                               if b.kind != "head" and numbers(b.text) and not covered(bl, i)]
    return out


def numeric_count(root: Path, rel: str) -> int:
    return sum(1 for b in blocks((root / rel).read_text(encoding="utf-8")) if b.kind != "head" and numbers(b.text))


def load_baseline(root: Path) -> dict[str, set[str]]:
    path = root / EVIDENCE_BASELINE
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: set(v) for k, v in data.get("files", {}).items()}


def save_baseline(root: Path, listed: dict[str, set[str]]) -> None:
    data = {
        "about": "Untagged numeric blocks in docs/ and rfcs/ at the time the ratchet began; tools/evidence.py. "
                 "This list only shrinks: tag a block, then run `python3 tools/evidence.py prune`.",
        "files": {k: sorted(v) for k, v in sorted(listed.items()) if v},
    }
    (root / EVIDENCE_BASELINE).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def check(root: Path, errors: list[str]) -> tuple[int, int]:
    """Append one line per problem to ERRORS; return (untagged blocks now, listed in the baseline)."""
    now = untagged(root)
    listed = load_baseline(root)
    for rel, bad in now.items():
        allowed = listed.get(rel, set())
        for b in bad:
            if b.fingerprint not in allowed:
                errors.append(f"{rel}:{b.line}: untagged numbers {', '.join(numbers(b.text)[:3])}: "
                              f"tag the claim [up], [hf], [ours], [est], [measured] or [web] (AGENTS.md)")
    stale = sum(len(v - {b.fingerprint for b in now.get(k, [])}) for k, v in listed.items())
    if stale:
        errors.append(f"{EVIDENCE_BASELINE}: lists {stale} block(s) that are gone or now tagged: "
                      f"run `python3 tools/evidence.py prune` so that the list shrinks")
    return sum(len(v) for v in now.values()), sum(len(v) for v in listed.values())


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sh = sub.add_parser("show")
    sh.add_argument("paths", nargs="*")
    sub.add_parser("stats")
    sub.add_parser("prune")
    sub.add_parser("baseline")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # `show | head` ends quietly

    if a.cmd == "check":
        errors: list[str] = []
        now, listed = check(root, errors)
        for e in errors:
            print(f"FAIL: {e}")
        print(f"evidence: {now} untagged numeric block(s), {listed} listed in {EVIDENCE_BASELINE}, "
              f"{len(errors)} problem(s)" + ("" if errors else "; ok"))
        return 1 if errors else 0
    if a.cmd == "show":
        now = untagged(root)
        listed = load_baseline(root)
        want = {Path(p).resolve().relative_to(root).as_posix() for p in a.paths} if a.paths else set(now)
        for rel in sorted(want):
            for b in now.get(rel, []):
                mark = "listed" if b.fingerprint in listed.get(rel, set()) else "NEW"
                print(f"{rel}:{b.line}: [{mark}] {', '.join(numbers(b.text)[:4])}: {b.text[:140]}")
        return 0
    if a.cmd == "stats":
        now = untagged(root)
        listed = load_baseline(root)
        print(f"{'file':60s} {'numeric':>8s} {'untagged':>9s} {'listed':>7s}")
        for rel in sorted(now):
            print(f"{rel:60s} {numeric_count(root, rel):8d} {len(now[rel]):9d} {len(listed.get(rel, ())):7d}")
        print(f"{'total':60s} {sum(numeric_count(root, r) for r in now):8d} {sum(map(len, now.values())):9d} "
              f"{sum(map(len, listed.values())):7d}")
        return 0
    if a.cmd == "prune":
        now = untagged(root)
        listed = load_baseline(root)
        kept = {k: v & {b.fingerprint for b in now.get(k, [])} for k, v in listed.items()}
        dropped = sum(map(len, listed.values())) - sum(map(len, kept.values()))
        save_baseline(root, kept)
        print(f"evidence prune: dropped {dropped}, {sum(map(len, kept.values()))} listed")
        return 0
    if a.cmd == "baseline":
        now = untagged(root)
        save_baseline(root, {k: {b.fingerprint for b in v} for k, v in now.items()})
        print(f"evidence baseline: {sum(map(len, now.values()))} untagged numeric block(s) listed")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
