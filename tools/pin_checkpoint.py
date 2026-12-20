#!/usr/bin/env python3
"""Pin a Hugging Face checkpoint revision by SHA-256 (RFC 0004, section 1).

Writes a `sha256sum -c` file: one line per safetensors shard (hash from
Hugging Face's LFS record) plus one per small file the fork reads (hashed
here from the downloaded bytes). It refuses if the shard list and the
index's weight_map disagree, or if the shard count is not the expected one.

    python3 tools/pin_checkpoint.py \
        --repo nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 \
        --revision 77df655d5e9f8362164ed14dd8b48f8bce657498 \
        --shards 225 --out configs/ultra-checkpoint.sha256

Dependency-free; needs network access to huggingface.co. The pin comes from
Hugging Face's record and our own download, never from a provider.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import urllib.request

HF = "https://huggingface.co"

# Small files the fork reads besides the shards (RFC 0004, step 2).
SMALL_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


class PinError(Exception):
    pass


def shard_hashes(info: dict) -> dict[str, tuple[str, int]]:
    """name -> (sha256, size) for every LFS safetensors file in a revision record."""
    out = {}
    for s in info.get("siblings", []):
        name = s["rfilename"]
        lfs = s.get("lfs")
        if name.endswith(".safetensors"):
            if not lfs or "sha256" not in lfs:
                raise PinError(f"{name}: no LFS sha256 in the record")
            out[name] = (lfs["sha256"], int(lfs["size"]))
    return out


def lfs_sha256(info: dict, name: str) -> str | None:
    for s in info.get("siblings", []):
        if s["rfilename"] == name and s.get("lfs"):
            return s["lfs"].get("sha256")
    return None


def check_index(shards: dict, index: dict, expected: int | None) -> None:
    named = set(index.get("weight_map", {}).values())
    have = set(shards)
    if expected is not None and len(have) != expected:
        raise PinError(f"{len(have)} shards in the revision, expected {expected}")
    if named != have:
        missing = sorted(named - have)[:5]
        extra = sorted(have - named)[:5]
        raise PinError(f"index weight_map and shard list differ: missing {missing}, unnamed {extra}")


def render(repo: str, revision: str, rows: dict[str, str], date: str) -> str:
    head = [
        f"# {repo} at revision {revision}",
        f"# Made by tools/pin_checkpoint.py on {date}. Shards: Hugging Face LFS sha256;",
        "# small files: sha256 of the bytes downloaded at the revision.",
        "# Check from the checkpoint folder: sha256sum -c <this file>",
    ]
    body = [f"{rows[name]}  {name}" for name in sorted(rows)]
    return "\n".join(head + body) + "\n"


def build(repo, revision, info, small, expected):
    """small: name -> bytes. Returns name -> sha256 for every pinned file."""
    if info.get("sha") != revision:
        raise PinError(f"record is for revision {info.get('sha')}, not {revision}")
    shards = shard_hashes(info)
    check_index(shards, json.loads(small["model.safetensors.index.json"]), expected)
    rows = {name: sha for name, (sha, _) in shards.items()}
    for name, data in small.items():
        digest = hashlib.sha256(data).hexdigest()
        lfs = lfs_sha256(info, name)
        if lfs is not None and lfs != digest:
            raise PinError(f"{name}: downloaded sha256 {digest} but LFS record says {lfs}")
        rows[name] = digest
    return rows


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "nemoflash-pin/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True, help="full commit id")
    ap.add_argument("--shards", type=int, help="expected shard count")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if len(a.revision) != 40:
        ap.error("--revision must be a full 40-character commit id")
    info = json.loads(fetch(f"{HF}/api/models/{a.repo}/revision/{a.revision}?blobs=true"))
    small = {n: fetch(f"{HF}/{a.repo}/resolve/{a.revision}/{n}") for n in SMALL_FILES}
    try:
        rows = build(a.repo, a.revision, info, small, a.shards)
    except PinError as e:
        print(f"pin_checkpoint: refused: {e}", file=sys.stderr)
        return 1
    date = datetime.date.today().isoformat()
    with open(a.out, "w") as f:
        f.write(render(a.repo, a.revision, rows, date))
    total = sum(size for _, size in shard_hashes(info).values())
    print(f"pin_checkpoint: {len(rows)} files pinned ({len(rows) - len(small)} shards, "
          f"{total:,} shard bytes) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
