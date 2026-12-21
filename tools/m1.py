#!/usr/bin/env python3
"""The M1 texts check: does FlashProve take Ultra's texts, and does the pin refuse them only for B1-B5?

RFC 0010 §1 steps 2-4 and its test plan item 1; RFC 0014 rungs 3 and 4 item 1 (`./fp check`
on the mini-Ultra toys); SPEC §9 M1 ("Ultra source text lowers; ./fp check passes with Python
bounds lifted"). It runs upstream's own `./fp lower`, `./fp digest` and `./fp check`, which
need Python with numpy and nothing else: no GPU, no Lean build, no weights. Upstream's
AGENTS.md asks for an unprivileged account, so this tool refuses to run as root.

    python3 tools/m1.py all --fork FORK --pin PIN [--out DIR]
        FORK: a tree of the fork (tools/fork.py materialize DIR); PIN: a tree of the upstream pin.
        Prints one line per check and a last line "m1: passed: ..." (exit 0) or "m1: FAILED: ..." (1).
        3 if a tree, numpy or the account is wrong.

The checks:
- lower:  the fork lowers texts/nemotron-ultra.model (--numerics bf16 --context 8192); its model
          digest equals that of texts/ultra-bf16/ultra-bf16.model (RFC 0010 §1 step 3).
- fork:   the fork's ./fp check says yes to ultra-bf16 with ultra-bf16.par and ultra-bf16-8K.par on
          an H200's card (NEMOFLASH_CARD_BYTES, RFC 0009), and refuses 112 slots on its default
          card, an H100's, for the cards' memory alone.
- peel:   on the pin, ./fp check refuses the same texts. Each refusal is mapped to a bound, B1-B5
          (docs/research/03-limits-and-gaps.md) or the card's room (RFC 0009), the size it names is
          brought to the pin's bound, and the check runs again, until a yes. The bounds met must be
          exactly those configs/flashprove-limits.json predicts (tools/nemotron_params.py), and the
          1K text must end in a yes. An 8K length offering no slot on the pin's card ends that peel.
- toys:   each texts/mini-ultra member is lowered by the fork and checked alone: yes. On the pin
          it is lowered and peeled: the bounds met must equal the prediction (tests/test_toys.py).
- edges:  on the fork, each widened bound takes its new edge and refuses one step past it
          (RFC 0014 rung 3), on Ultra's model alone.

The peeled texts are probes, not specs: they are written under --out (default out/m1/), which
git ignores. Nothing here changes either tree.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import nemotron_params as np_  # noqa: E402
import nemotron_source as ns  # noqa: E402

LIMITS = json.loads((ROOT / "configs" / "flashprove-limits.json").read_text())
OVERLAY = json.loads((ROOT / "fork" / "ultrawide-limits.json").read_text())
TEXTS = ROOT / "texts"
ULTRA_SOURCE = TEXTS / "nemotron-ultra.model"
ULTRA = TEXTS / "ultra-bf16"
TOYS = sorted((TEXTS / "mini-ultra").glob("*.model"))
H200_CARD_BYTES = "150.2e9"  # RFC 0009's card bytes for an H200 (fork series 6; NEMOFLASH.md)
ROOM = "room"  # the cards' memory: not a size bound, RFC 0009

# A limits key -> the bound of docs/research/03-limits-and-gaps.md that it is part of.
BOUND_OF_KEY = {
    "flashprove_layers": "B1",
    "mamba_heads": "B2", "mamba_d_inner": "B2",
    "mamba_heads_per_group": "B3",
    "shared_hidden": "B4",
    "experts_x_max_hidden_latent": "B5", "experts_over_8_x_expert_hidden": "B5",
}

# ./fp check's refusals, as upstream words them at the pin (functions/hybrid/takes.py; statement/).
REFUSALS = [
    (re.compile(r"^NO: layers: a depth = (?P<value>\d+) isn't offered.*offered: up to (?P<max>\d+)"), "B1"),
    (re.compile(r"^NO: Mamba2\.heads = (?P<value>\d+) isn't offered.*offered: \d+ to (?P<max>\d+), step \d+"), "B2"),
    (re.compile(r"^NO: Mamba2\.groups = (?P<groups>\d+) isn't offered beside heads = (?P<value>\d+); "
                r"offered: \d+ to (?P<max>\d+) heads a group"), "B3"),
    (re.compile(r"^NO: MoE\.shared\.hidden = (?P<value>\d+) isn't offered.*offered: \d+ to (?P<max>\d+), step \d+"), "B4"),
    (re.compile(r"^NO: MoE\.experts = (?P<value>\d+) isn't offered beside hidden or latent = (?P<width>\d+); "
                r"offered: up to (?P<max>\d+)"), "B5"),
    (re.compile(r"^NO: Key\.slots = (?P<value>\d+) isn't offered beside length = (?P<length>\d+) and these sizes; "
                r"offered: up to (?P<max>\d+), for the cards' memory"), ROOM),
]


class Unusable(Exception):
    """A tree, numpy or the account isn't fit to run upstream's code: exit 3."""


@dataclass
class Refusal:
    bound: str
    value: int
    max: int
    fields: dict = field(default_factory=dict)


def classify(line: str) -> Refusal | None:
    """The bound a last line of ./fp check names, or None for a yes or a refusal this tool doesn't map."""
    for pattern, bound in REFUSALS:
        m = pattern.match(line.strip())
        if m:
            g = {k: int(v) for k, v in m.groupdict().items()}
            return Refusal(bound, g.pop("value"), g.pop("max"), g)
    return None


# ---------------------------------------------------------------- probes: one size to the pin's bound
def _sub(pattern: str, text: str, value: int) -> str:
    new, n = re.subn(pattern, lambda m: m.group(1) + str(value), text, count=1)
    if n != 1:
        raise ValueError(f"no match for {pattern!r}")
    return new


def _get(pattern: str, text: str) -> int:
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"no match for {pattern!r}")
    return int(m.group(2) if m.lastindex and m.lastindex >= 2 else m.group(1))


HEADS = r"(Mamba2\(heads = )(\d+)"
GROUPS = r"(Mamba2\([^)]*?groups = )(\d+)"
SHARED = r"(shared = MLP\(hidden = )(\d+)"
EXPERTS = r"(MoE\(experts = )(\d+)"
HIDDEN = r"(expert = MLP\(hidden = )(\d+)"
LATENT = r"(latent = )(\d+)"


def layer_items(text: str) -> tuple[int, int, list[str]]:
    """(start, end, items) of a lowered model's `layers = [[...], ...]` line."""
    start = text.index("  layers = [")
    end = text.index("\n", start)
    body = text[start + len("  layers = ["):end].rstrip()
    if not body.endswith("]"):
        raise ValueError("the layers line doesn't end on its own line")
    return start, end, re.findall(r"\[[^\[\]]*\]", body[:-1])


def with_layers(text: str, items: list[str]) -> str:
    start, end, _ = layer_items(text)
    return text[:start] + "  layers = [" + ", ".join(items) + "]" + text[end:]


def experts_allowed(hidden: int, latent: int, limits: dict) -> int:
    """The most latent experts the limits take beside these widths: a step of 32 from 32, and 32, 64 or a multiple of 128."""
    def cap(key, level):
        return next(v["max"] for v in limits["limits"] if v["key"] == key and v["level"] == level)
    table, rows = cap("experts_x_max_hidden_latent", "python"), cap("experts_over_8_x_expert_hidden", "lean-check")
    best = 0
    for e in range(32, 1025, 32):
        if (e in (32, 64) or e % 128 == 0) and e * max(hidden, latent) <= table and e // 8 * hidden <= rows:
            best = e
    return best


def shrink(model: str, r: Refusal, limits: dict = LIMITS) -> str:
    """The model with only the size that refusal r names brought to the bound it offers."""
    if r.bound == "B1":
        _, _, items = layer_items(model)
        return with_layers(model, items[:r.max])
    if r.bound == "B2":
        return _sub(HEADS, model, r.max)
    if r.bound == "B3":
        return _sub(HEADS, model, _get(GROUPS, model) * r.max)
    if r.bound == "B4":
        return _sub(SHARED, model, r.max)
    if r.bound == "B5":
        return _sub(EXPERTS, model, min(r.max, experts_allowed(_get(HIDDEN, model), _get(LATENT, model), limits)))
    raise ValueError(f"{r.bound} is not a size of the model")


def set_slots(par: str, length: int, slots: int) -> str:
    new, n = re.subn(rf"(length = {length}, slots = )\d+", lambda m: m.group(1) + str(slots), par, count=1)
    if n != 1:
        raise ValueError(f"no key of length {length}")
    return new


def renamed(model: str, name: str) -> str:
    """./fp lower names its model M; constraints and parameters name theirs. The digest ignores the name."""
    return re.sub(r"^model \w+ \{", f"model {name} {{", model, count=1, flags=re.M)


def predicted(source: Path, limits: dict = LIMITS) -> set[str]:
    """The bounds B1-B5 that a source text breaks, by tools/nemotron_params.py on the limits table."""
    report = np_.count(ns.words(ns.parse(source.read_text())))
    return {BOUND_OF_KEY[v["key"]] for v in np_.check_limits(report, limits) if not v["ok"] and v["key"] in BOUND_OF_KEY}


# ---------------------------------------------------------------- running upstream's ./fp
@dataclass
class Tree:
    path: Path

    def fp(self, *args, card: str | None = None) -> tuple[int, str]:
        env = dict(os.environ)
        env.pop("NEMOFLASH_CARD_BYTES", None)
        if card:
            env["NEMOFLASH_CARD_BYTES"] = card
        r = subprocess.run(["./fp", *map(str, args)], cwd=self.path, env=env, capture_output=True, text=True)
        text = (r.stdout + r.stderr).strip()
        return r.returncode, (text.splitlines()[-1] if text else "")

    def lower(self, source: Path, out: Path, context: int | None = None) -> Path:
        args = ["lower", source, out, "--numerics", "bf16"] + (["--context", str(context)] if context else [])
        code, last = self.fp(*args)
        if code or not (out / "model").is_file():
            raise RuntimeError(f"./fp lower {source.name}: exit code {code}; last line: {last}")
        return out / "model"

    def digest(self, path: Path) -> str:
        r = subprocess.run(["./fp", "digest", str(path)], cwd=self.path, capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.startswith("model "):
                return line.split()[1]
        raise RuntimeError(f"./fp digest {path}: exit code {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")


def usable(tree: Path) -> Tree:
    if not (tree / "fp").is_file() or not (tree / "statement").is_dir():
        raise Unusable(f"{tree} is not a FlashProve tree (no ./fp)")
    return Tree(tree)


def peel(tree: Tree, model: str, out: Path, constraints: Path | None = None, par: str | None = None,
         card: str | None = None, steps: int = 12) -> list[tuple[str, int, str, Refusal | None]]:
    """Run ./fp check, shrink the refused size, again, until a yes or a refusal not mapped. Returns the steps."""
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for i in range(steps):
        m = out / f"step{i}.model"
        m.write_text(model)
        args = [m]
        if constraints is not None:
            p = out / f"step{i}.par"
            p.write_text(par)
            args += [constraints, p]
        code, last = tree.fp("check", *args, card=card)
        r = None if code == 0 else classify(last)
        log.append((f"step {i}", code, last, r))
        if code == 0 or r is None:
            break
        if r.bound == ROOM:
            if r.max == 0:
                break  # no slot at this length on this card: the room alone refuses
            par = set_slots(par, r.fields["length"], r.max)
        else:
            model = shrink(model, r)
    return log


# ---------------------------------------------------------------- the checks
@dataclass
class Result:
    name: str
    ok: bool
    detail: str


def bounds_met(log) -> list[str]:
    return [r.bound for _, _, _, r in log if r is not None]


def check_lower(fork: Tree, out: Path) -> Result:
    lowered = fork.lower(ULTRA_SOURCE, out / "lower-ultra", 8192)
    a, b = fork.digest(lowered), fork.digest(ULTRA / "ultra-bf16.model")
    return Result("lower", a == b, f"fork lowers nemotron-ultra.model to model {a[:16]}; ultra-bf16.model is {b[:16]}")


def check_fork(fork: Tree) -> list[Result]:
    out = []
    model, cons = ULTRA / "ultra-bf16.model", ULTRA / "ultra-bf16.constraints"
    for par in ("ultra-bf16.par", "ultra-bf16-8K.par"):
        code, last = fork.fp("check", model, cons, ULTRA / par, card=H200_CARD_BYTES)
        out.append(Result(f"fork {par} (H200 card)", code == 0, f"exit code {code}; last line: {last}"))
    code, last = fork.fp("check", model, cons, ULTRA / "ultra-bf16.par")
    r = classify(last)
    out.append(Result("fork ultra-bf16.par (default card)", code == 1 and r is not None and r.bound == ROOM,
                      f"exit code {code}; last line: {last}"))
    return out


def check_peel(pin: Tree, out: Path) -> list[Result]:
    results = []
    want = predicted(ULTRA_SOURCE)
    lowered = renamed(pin.lower(ULTRA_SOURCE, out / "pin-lower-ultra", 8192).read_text(), "UltraBf16")
    for par, must_end_yes in (("ultra-bf16.par", True), ("ultra-bf16-8K.par", False)):
        log = peel(pin, lowered, out / f"peel-{par}", ULTRA / "ultra-bf16.constraints", (ULTRA / par).read_text(),
                   card=H200_CARD_BYTES)
        met = bounds_met(log)
        sizes = {b for b in met if b != ROOM}
        code, last = log[-1][1], log[-1][2]
        mapped = all(r is not None for _, c, _, r in log if c != 0)
        if must_end_yes:
            ok = mapped and code == 0 and sizes == want
        else:  # 8K: ends in a yes, or in a length with no slot on the pin's card
            r = log[-1][3]
            ok = mapped and sizes == want and (code == 0 or (r is not None and r.bound == ROOM and r.max == 0))
        trail = " -> ".join(f"{r.bound}" + (f"({r.fields.get('length')}: {r.value}->{r.max})" if r.bound == ROOM else "")
                            for r in (x[3] for x in log) if r is not None)
        results.append(Result(f"pin peel {par}", ok, f"{trail} -> exit code {code}; last line: {last}; "
                                                     f"size bounds met {sorted(sizes)}, predicted {sorted(want)}"))
    return results


def check_toys(fork: Tree, pin: Tree, out: Path) -> list[Result]:
    results = []
    for toy in TOYS:
        name = toy.stem
        m = fork.lower(toy, out / f"fork-lower-{name}")
        code, last = fork.fp("check", m)
        results.append(Result(f"fork {name}", code == 0, f"exit code {code}; last line: {last}"))
        lowered = pin.lower(toy, out / f"pin-lower-{name}").read_text()
        log = peel(pin, lowered, out / f"peel-{name}")
        met = set(bounds_met(log))
        want = predicted(toy)
        code, last = log[-1][1], log[-1][2]
        results.append(Result(f"pin peel {name}", code == 0 and met == want,
                              f"{' -> '.join(bounds_met(log))} -> exit code {code}; last line: {last}; predicted {sorted(want)}"))
    return results


def edge_models(model: str) -> list[tuple[str, str, bool]]:
    """(name, model, should pass) at and one step past each widened bound (fork/ultrawide-limits.json)."""
    cap = {(c["key"], c["level"]): c["set"].get("max") for c in OVERLAY["changes"]}
    _, _, items = layer_items(model)
    depth = cap[("flashprove_layers", "python")]
    heads = cap[("mamba_heads", "python")]
    per = cap[("mamba_heads_per_group", "python")]
    shared = cap[("shared_hidden", "python")]
    wide = np_.with_overlay(LIMITS, OVERLAY)
    hidden, latent = _get(HIDDEN, model), _get(LATENT, model)
    most = experts_allowed(hidden, latent, wide)
    filler = next(x for x in items if x.count(",") == 1)  # a two-block layer
    four = _sub(GROUPS, model, 4)
    return [
        (f"B1 depth {depth}", with_layers(model, (items + [filler] * depth)[:depth]), True),
        (f"B1 depth {depth + 1}", with_layers(model, (items + [filler] * depth)[:depth + 1]), False),
        (f"B2 heads {heads}", _sub(HEADS, model, heads), True),
        (f"B2 heads {heads + 8}", _sub(HEADS, model, heads + 8), False),
        (f"B3 {per} a group", _sub(HEADS, four, 4 * per), True),
        (f"B3 {per + 2} a group", _sub(HEADS, four, 4 * (per + 2)), False),
        (f"B4 shared {shared}", _sub(SHARED, model, shared), True),
        (f"B4 shared {shared + 128}", _sub(SHARED, model, shared + 128), False),
        (f"B5 experts {most}", _sub(EXPERTS, model, most), True),
        (f"B5 experts {most + 128}", _sub(EXPERTS, model, most + 128), False),
    ]


def check_edges(fork: Tree, out: Path) -> list[Result]:
    results = []
    base = renamed((out / "lower-ultra" / "model").read_text(), "UltraBf16")
    out = out / "edges"
    out.mkdir(parents=True, exist_ok=True)
    for name, model, should in edge_models(base):
        path = out / (re.sub(r"\W+", "-", name) + ".model")
        path.write_text(model)
        code, last = fork.fp("check", path)
        r = classify(last)
        bound = name.split()[0]
        ok = code == 0 if should else (code == 1 and r is not None and r.bound == bound)
        results.append(Result(f"fork edge {name}", ok, f"exit code {code}; last line: {last}"))
    return results


def run_all(fork: Tree, pin: Tree, out: Path) -> list[Result]:
    results = [check_lower(fork, out)]
    results += check_fork(fork)
    results += check_edges(fork, out)
    results += check_peel(pin, out)
    results += check_toys(fork, pin, out)
    return results


def preflight() -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise Unusable("this runs upstream's code, which asks for an unprivileged account (upstream AGENTS.md, 'Not as root')")
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise Unusable("./fp check needs numpy in this Python (upstream requirements.txt pins numpy==2.3.5)")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_ = sub.add_parser("all", help="every check; last line m1: passed or m1: FAILED")
    a_.add_argument("--fork", type=Path, required=True)
    a_.add_argument("--pin", type=Path, required=True)
    a_.add_argument("--out", type=Path, default=ROOT / "out" / "m1")
    p_ = sub.add_parser("predict", help="the bounds B1-B5 each text breaks, by the limits table (no upstream needed)")
    p_.add_argument("--overlay", action="store_true", help="under fork/ultrawide-limits.json")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        limits = np_.with_overlay(LIMITS, OVERLAY) if a.overlay else LIMITS
        for src in [ULTRA_SOURCE, *TOYS]:
            print(f"{src.relative_to(ROOT)}: {', '.join(sorted(predicted(src, limits))) or 'none'}")
        return 0
    try:
        preflight()
        fork, pin = usable(a.fork.resolve()), usable(a.pin.resolve())
        results = run_all(fork, pin, a.out.resolve())
    except Unusable as e:
        print(f"m1: cannot start: {e}")
        return 3
    except (RuntimeError, ValueError) as e:
        print(f"m1: FAILED: {e}")
        return 1
    for r in results:
        print(f"{'ok  ' if r.ok else 'FAIL'} {r.name}: {r.detail}")
    bad = [r.name for r in results if not r.ok]
    if bad:
        print(f"m1: FAILED: {len(bad)} of {len(results)} checks: {', '.join(bad)}")
        return 1
    print(f"m1: passed: {len(results)} checks (lower, fork, edges, pin peel, toys)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
