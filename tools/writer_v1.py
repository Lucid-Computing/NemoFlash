#!/usr/bin/env python3
"""RFC 0012 V1: does the writer venv read Ultra's config natively, without remote code?

  python3 tools/writer_v1.py CONFIG [--expected configs/nemotron-3-ultra.json] [--any-version] [--no-vllm]

Run it inside the writer venv (transformers 5.19.0, vLLM 0.32.0: upstream run/writer.txt:183,192).
CONFIG is a local config.json or a folder holding one; nothing is fetched. The tool sets
HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 before it imports either library, passes
local_files_only=True and trust_remote_code=False (as upstream's writer does, run/write.py:231),
and refuses anything that is not a local path.

It loads the config through transformers.AutoConfig and through vLLM's ModelConfig, reads the
block kinds each one resolved, and compares them, block by block, with the 108-block pattern that
tools/nemotron_params.py reads from the pinned config (48 Mamba, 48 MoE, 12 attention).

Which attribute holds the kinds in transformers 5.19 is not verified here. The tool tries each
known one in turn and reports which it found: layers_block_type (Ultra's config.json [hf]),
hybrid_override_pattern (Nano's and Super's), layer_types (transformers' generic name). Kinds are
mapped with nemotron_params.BLOCK_LETTER, which also takes the in-memory names linear_attention and
full_attention.

Each check prints one line: PASS, FAIL, MISSING or NOTE. Exit 0 if all pass, 1 if one fails,
3 (MISSING) if transformers or vLLM is not importable and nothing failed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from nemotron_params import BLOCK_LETTER, pattern  # noqa: E402

PINS = {"transformers": "5.19.0", "vllm": "0.32.0"}  # upstream run/writer.txt:183,192 (RFC 0012 §1)
ATTRIBUTES = ("layers_block_type", "hybrid_override_pattern", "layer_types")
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
MISSING_EXIT = 3


def letters(value) -> str:
    """A kinds value (a pattern string or a list of names) in FlashProve's alphabet."""
    if isinstance(value, str):
        if set(value) <= set("ME*-"):
            return value
        raise ValueError(f"a pattern string with letters outside M, E, *, -: {sorted(set(value) - set('ME*-'))}")
    names = list(value)
    if odd := sorted({str(x) for x in names if x not in BLOCK_LETTER}):
        raise ValueError(f"block kinds this tool does not know: {odd}")
    return "".join(BLOCK_LETTER[x] for x in names)


def extract(cfg) -> list[tuple[str, str]]:
    """(attribute, pattern) for each known attribute that cfg has and that is set, in ATTRIBUTES' order."""
    found = []
    for name in ATTRIBUTES:
        try:
            value = getattr(cfg, name)
        except Exception:  # an absent attribute, or a property that raises
            continue
        if value is None or callable(value):
            continue
        found.append((name, letters(value)))
    return found


def compare(got: str, want: str) -> str | None:
    """None if equal, else what differs first."""
    if got == want:
        return None
    if len(got) != len(want):
        return f"{len(got)} blocks, not {len(want)}"
    i = next(i for i, (x, y) in enumerate(zip(got, want)) if x != y)
    return f"block {i} is {got[i]!r}, not {want[i]!r}"


def counts(p: str) -> str:
    c = Counter(p)
    return f"{len(p)} blocks: {c['M']} Mamba, {c['E']} MoE, {c['*']} attention" + (f", {c['-']} MLP" if c["-"] else "")


def judge(source: str, cfg, want: str) -> list[tuple[str, str]]:
    """The lines for one loaded config."""
    try:
        found = extract(cfg)
    except ValueError as e:
        return [("FAIL", f"{source}: {e}")]
    if not found:
        return [("FAIL", f"{source}: the config has none of {', '.join(ATTRIBUTES)} set")]
    out = []
    for name, got in found:
        why = compare(got, want)
        out.append(("FAIL" if why else "PASS",
                    f"{source}: {name} gives {counts(got)}" + (f"; {why}" if why else "; in the expected order")))
    return out


def local_folder(path: Path) -> tuple[Path, Path | None]:
    """A folder holding config.json, and a temporary folder to remove, if one was made."""
    if path.is_dir():
        if not (path / "config.json").is_file():
            raise SystemExit(f"writer_v1: {path} holds no config.json")
        return path, None
    if path.is_file():
        tmp = Path(tempfile.mkdtemp(prefix="writer-v1-"))
        shutil.copyfile(path, tmp / "config.json")
        return tmp, tmp
    raise SystemExit(f"writer_v1: {path} is not a local file or folder; this tool never downloads")


def version_line(name: str, module, any_version: bool) -> tuple[str, str]:
    v = getattr(module, "__version__", "unknown")
    if v == PINS[name]:
        return "PASS", f"{name} {v} (the writer pin)"
    return ("NOTE" if any_version else "FAIL"), f"{name} {v}, not the writer pin {PINS[name]}"


def run(config: Path, want: str, any_version=False, use_vllm=True, importer=importlib.import_module) -> list:
    os.environ.update(OFFLINE)
    lines = [("NOTE", f"expected: {counts(want)} (tools/nemotron_params.py)")]
    folder, tmp = local_folder(config)
    try:
        try:
            transformers = importer("transformers")
        except ImportError as e:
            lines.append(("MISSING", f"transformers is not importable ({e}); run this in the writer venv"))
        else:
            lines.append(version_line("transformers", transformers, any_version))
            try:
                cfg = transformers.AutoConfig.from_pretrained(str(folder), trust_remote_code=False,
                                                              local_files_only=True)
            except Exception as e:  # report the library's refusal verbatim
                lines.append(("FAIL", f"AutoConfig.from_pretrained: {type(e).__name__}: {e}"))
            else:
                lines.append(("NOTE", f"AutoConfig resolved {type(cfg).__name__}"))
                lines += judge("transformers", cfg, want)
        if not use_vllm:
            lines.append(("MISSING", "vLLM not asked (--no-vllm): V1 needs both libraries"))
            return lines
        try:
            vllm = importer("vllm")
            vconfig = importer("vllm.config")
        except ImportError as e:
            lines.append(("MISSING", f"vllm is not importable ({e}); run this in the writer venv"))
        else:
            lines.append(version_line("vllm", vllm, any_version))
            try:
                mc = vconfig.ModelConfig(model=str(folder), tokenizer=str(folder), trust_remote_code=False,
                                         skip_tokenizer_init=True, generation_config="vllm")
            except Exception as e:
                lines.append(("FAIL", f"vllm ModelConfig: {type(e).__name__}: {e}"))
            else:
                hf = getattr(mc, "hf_text_config", None) or mc.hf_config
                lines.append(("NOTE", f"vLLM resolved {type(hf).__name__}, architectures "
                                      f"{getattr(mc.hf_config, 'architectures', None)}"))
                lines += judge("vllm", hf, want)
        return lines
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def exit_code(lines) -> int:
    kinds = {k for k, _ in lines}
    return 1 if "FAIL" in kinds else MISSING_EXIT if "MISSING" in kinds else 0


def main(argv: list[str], importer=importlib.import_module) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path, help="a local config.json, or a folder holding one")
    ap.add_argument("--expected", type=Path, default=ROOT / "configs" / "nemotron-3-ultra.json",
                    help="the config whose pattern is expected (default: the pinned Ultra config)")
    ap.add_argument("--any-version", action="store_true", help="other library versions are a NOTE, not a FAIL")
    ap.add_argument("--no-vllm", action="store_true", help="transformers only (not V1 in full)")
    a = ap.parse_args(argv)
    want = pattern(json.loads(a.expected.read_text()))
    lines = run(a.config, want, a.any_version, not a.no_vllm, importer)
    for kind, text in lines:
        print(f"{kind:<7} {text}")
    code = exit_code(lines)
    print(f"V1: {['PASSED', 'FAILED', '', 'MISSING'][code]}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
