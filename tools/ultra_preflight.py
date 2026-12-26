#!/usr/bin/env python3
"""Offline preflight of a mounted Ultra checkpoint: file list, small-file hashes, shard headers and sizes.

    python3 tools/ultra_preflight.py CHECKPOINT [--pin configs/ultra-checkpoint.sha256] [--hash-shards] [--site DIR]

By default it reads the small files whole and, of each shard, only its safetensors header (a few MB in
all), so it ends in seconds. Run it right after a download: it finds a missing or truncated
shard at once (not damage inside a file of the right size, which needs --hash-shards), and the layouts the fork's reader would trip on hours into setup. It checks:
- the folder holds every file the pin names, and the index names exactly the pinned shards;
- the small files have the pin's SHA-256;
- each shard's tensors tile its data section with no gap, and the file is exactly header + data long;
- every tensor is BF16 but the routers' e_score_correction_bias (F32), is where the index says, and lies
  at a multiple of its item size, as the fork's memory-mapped reader needs (functions/exact/frame.py);
- the element counts are tools/nemotron_params.py's for the folder's own config.json, which the pin holds
  by hash: backbone, router biases, stored total. (configs/nemotron-3-ultra.json is not read here.)

That is metadata. It says nothing about tensor values, and the last line says HEADERS AND SIZES ONLY.
--hash-shards then also streams every shard through SHA-256 (constant memory; it reads the whole
checkpoint, 1.04 TiB for Ultra) and compares it with the pin. Only then does the last line say that all
file hashes match the pin: the same statement as `sha256sum -c`, and worth exactly what the pin is.
It leaves no record that anything trusts: the fork's `run/setup.py --pinned` hashes again by itself.

--site DIR compares the free disk there with the bytes of the expert stacks that the fork's weights step
copies out (functions/hybrid/experts_frame.py `stacked`). That is a LOWER BOUND: kept trees, indexes, the
writer's copy and the rest of the site come on top, so passing it does not show that the site fits.
Dependency-free and offline. Exit 0 on a pass, 1 on a refusal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import nemotron_params  # noqa: E402

ITEM = {"BF16": 2, "F32": 4}
F32 = re.compile(r".*\.gate\.e_score_correction_bias")   # the one tensor kind the release stores in F32
STACKED = re.compile(r"backbone\.layers\.\d+\.mixer\.experts\.\d+\.(up|down)_proj\.weight")
HEADER_MOST = 2**27   # the fork reads no longer header (functions/ints/known.py tensors_of)


class Refused(Exception):
    pass


def pinned(text: str) -> dict[str, str]:
    """name -> sha256 from a sha256sum list; # lines are notes."""
    rows = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not m or m[2] in rows or Path(m[2]).name != m[2]:
            raise Refused(f"the pin has a line that is not sha256sum's, or a name twice: {line[:80]!r}")
        rows[m[2]] = m[1]
    return rows


def sha256(path: Path) -> str:
    """Streamed, in constant memory."""
    h, buf = hashlib.sha256(), memoryview(bytearray(1 << 20))
    with open(path, "rb", buffering=0) as f:
        while n := f.readinto(buf):
            h.update(buf[:n])
    return h.hexdigest()


def once(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("an object names a key twice")
    return out


def loaded(path: Path, data: bytes):
    try:
        return json.loads(data, object_pairs_hook=once)
    except (ValueError, RecursionError) as e:
        raise Refused(f"{path.name}: not readable as JSON ({str(e)[:80]})")


def whole(x) -> bool:
    return type(x) is int and x >= 0   # no bool, no float: 0.0 == 0 would pass a comparison


def header(path: Path) -> tuple[int, dict]:
    """(bytes ahead of the data, tensors) of a safetensors file, reading the header alone."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= HEADER_MOST:
            raise Refused(f"{path.name}: a header of {n} bytes")
        head = loaded(path, f.read(n))
    if not isinstance(head, dict):
        raise Refused(f"{path.name}: the header is no JSON object")
    head.pop("__metadata__", None)
    for name, x in head.items():
        if not (
            isinstance(x, dict)
            and isinstance(x.get("dtype"), str) and x["dtype"] in ITEM
            and isinstance(x.get("shape"), list) and all(map(whole, x["shape"]))
            and isinstance(x.get("data_offsets"), list) and len(x["data_offsets"]) == 2 and all(map(whole, x["data_offsets"]))
        ):
            raise Refused(f"{path.name}: {name[:80]!r} is no tensor of BF16 or F32 with whole sizes and offsets")
    return 8 + n, head


def check_shard(path: Path, where: dict[str, str]) -> dict[str, dict]:
    """The shard's tensors, after the layout checks. where is the index's weight_map."""
    start, head = header(path)
    end = 0
    for name, x in sorted(head.items(), key=lambda kv: kv[1]["data_offsets"]):
        want = "F32" if F32.fullmatch(name) else "BF16"
        if x["dtype"] != want:
            raise Refused(f"{path.name}: {name} is {x['dtype']}, and the release has it in {want}")
        size = prod(x["shape"]) * ITEM[want]
        if x["data_offsets"] != [end, end + size]:
            raise Refused(f"{path.name}: {name} lies at {x['data_offsets']}, not at [{end}, {end + size}]")
        if (start + end) % ITEM[want]:
            raise Refused(f"{path.name}: {name} begins at byte {start + end}, off its {want} grid")
        if where.get(name) != path.name:
            raise Refused(f"{path.name}: the index puts {name} in {where.get(name)}")
        end += size
    if (have := path.stat().st_size) != start + end:
        raise Refused(f"{path.name}: {have:,} bytes on disk, and its header declares {start + end:,}")
    return head


def check(folder: Path, pin: dict[str, str]) -> dict:
    """Refuses, or returns the counts. Reads headers and small files only."""
    shards = sorted(n for n in pin if n.endswith(".safetensors"))
    if lacking := {"config.json", "model.safetensors.index.json"} - set(pin):
        raise Refused(f"the pin names no {sorted(lacking)[0]}")
    if missing := [n for n in pin if not (folder / n).is_file()]:
        raise Refused(f"{len(missing)} pinned file(s) missing, such as {missing[0]}")
    for name in sorted(set(pin) - set(shards)):
        if sha256(folder / name) != pin[name]:
            raise Refused(f"{name} differs from the pin")
    index, cfg = (loaded(folder / n, (folder / n).read_bytes()) for n in ("model.safetensors.index.json", "config.json"))
    where = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(where, dict) or not all(isinstance(v, str) for v in where.values()):
        raise Refused("the index has no weight_map of tensor names to file names")
    if set(where.values()) != set(shards):
        raise Refused("the index names other shards than the pin")
    n = {"tensors": 0, "bf16": 0, "backbone": 0, "bias": 0, "data_bytes": 0, "file_bytes": 0, "stack_bytes": 0}
    for shard in shards:
        head = check_shard(folder / shard, where)
        n["tensors"] += len(head)
        n["file_bytes"] += (folder / shard).stat().st_size
        for name, x in head.items():
            count = prod(x["shape"])
            n["data_bytes"] += count * ITEM[x["dtype"]]
            aside = name.startswith("mtp.")   # left out of the commitment (RFC 0004 section 5)
            n["bf16"] += count * (x["dtype"] == "BF16")
            n["backbone"] += count * (x["dtype"] == "BF16" and not aside)
            n["bias"] += count * (x["dtype"] == "F32" and not aside)
            n["stack_bytes"] += 2 * count * bool(STACKED.fullmatch(name))
    if n["tensors"] != len(where):
        raise Refused(f"the shards hold {n['tensors']} tensors, and the index names {len(where)}")
    try:
        want = nemotron_params.count(cfg)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise Refused(f"config.json is no NemotronH config that tools/nemotron_params.py reads ({e!r})")
    total = index["metadata"].get("total_size") if isinstance(index.get("metadata"), dict) else None
    for what, have, due in (
        ("backbone BF16 elements", n["backbone"], want["backbone_params"]),
        ("router bias F32 elements", n["bias"], want["parts"].get("router_bias_fp32", 0)),
        ("stored BF16 elements", n["bf16"], want["stored_params_hf"]),
        ("data bytes", n["data_bytes"], n["data_bytes"] if total is None else total),
    ):
        if have != due:
            raise Refused(f"{what}: {have:,} in the headers, {due!r} expected")
    return n | {"shards": shards, "small": len(pin) - len(shards)}


def hash_shards(folder: Path, pin: dict[str, str], shards: list[str]) -> None:
    """Refuses unless every shard has the pin's SHA-256. Reads every byte of every shard."""
    other = []
    for i, name in enumerate(shards, 1):
        print(f"sha256 {i}/{len(shards)} {name}", file=sys.stderr, flush=True)
        if sha256(folder / name) != pin[name]:
            other.append(name)
    if other:
        raise Refused(f"{len(other)} of {len(shards)} shards differ from the pin by SHA-256: {', '.join(other[:5])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--pin", type=Path, default=ROOT / "configs" / "ultra-checkpoint.sha256")
    ap.add_argument("--hash-shards", action="store_true",
                    help="after the layout checks, also stream every shard through SHA-256 against the pin (reads the whole checkpoint)")
    ap.add_argument("--site", type=Path,
                    help="where the site will lie: refuse if its free disk is under the expert stacks alone. "
                         "A lower bound only; passing it does not show that the whole site fits")
    a = ap.parse_args(argv)
    try:
        pin = pinned(a.pin.read_text())
        n = check(a.checkpoint, pin)
        print(f"shard bytes {n['file_bytes']:,}; data bytes {n['data_bytes']:,}; expert stacks the weights step writes "
              f"{n['stack_bytes']:,} (a lower bound on the site's disk, not its size)")
        if a.site:
            if (free := shutil.disk_usage(a.site).free) < n["stack_bytes"]:
                raise Refused(f"{a.site} has {free:,} bytes free, under the lower bound of {n['stack_bytes']:,} for the expert stacks alone")
            print(f"--site: {free:,} bytes free, over that lower bound. This does not show that the whole site fits.")
        if a.hash_shards:
            hash_shards(a.checkpoint, pin, n["shards"])
    except (Refused, OSError, UnicodeDecodeError) as e:
        print(f"ultra_preflight: REFUSED: {e}")
        return 1
    shards = len(n["shards"])
    if a.hash_shards:
        print(f"ultra_preflight: ALL {len(pin)} FILE HASHES MATCH the pin {a.pin} ({shards} shards streamed, {n['small']} small files), "
              f"after layout checks on {n['tensors']} tensors.")
    else:
        print(f"ultra_preflight: HEADERS AND SIZES ONLY: layout OK for {shards} shards ({n['tensors']} tensors), and {n['small']} small "
              f"files match the pin. The {shards} shard SHA-256 were NOT checked: run again with --hash-shards.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
