"""Portable checker for the fixed 256-row proof. Only the walk's claims and edge.npz cross from the prover."""
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
from split import edge_layer, forty, layers
from split.layer import D, N, Release

ORIGINAL = ("n", "h", "gate", "up", "y", "small")
PUBLIC = tuple("public0/" + k for k in (*ORIGINAL, "gate_g", "up_g", "y_g"))
PROFILES = tuple(m + suffix for m, _, _ in edge_layer.MATRICES for suffix in (".npy", ".detail.npy"))
packed = os.environ.get("PACKED", "0") == "1"


def path(key):
    return Path(os.environ[key])


@cache
def model():
    return Release(path("MODEL"))


def profile(i):
    """Only this process builds profiles. Publish the entire layer after all six files are complete."""
    root = path("EDGE_PROFILES")
    name = f"layer{i:02}"
    release = model()
    files = sorted({f for key, f in release.map.items() if key.startswith(f"layers.{i}.ffn.experts.")})
    key = [str(release.folder.resolve()), forty.digest(release.folder / "model.safetensors.index.json")]
    for f in files:
        stat = (release.folder / f).stat()
        key.append([f, stat.st_size, stat.st_mtime_ns])
    folder = root / name
    if forty.saved(folder, PROFILES, key):
        print(name, "cached profiles", flush=True)
        return
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as temp:
        out = Path(temp) / name
        edge_layer.profiles(release, temp, i, threads=int(os.environ.get("PROFILE_THREADS", 8)))
        forty.write(out / "done.json", json.dumps(dict(key=key, files=forty.describe(out, PROFILES))))
        if folder.exists():
            shutil.rmtree(folder)
        out.rename(folder)
    print(name, "profiles ready", flush=True)


def digests(file):
    result = {}
    for line in file.read_text().splitlines():
        # A walk may also hash its mix and streams. Only the six named public files are used below.
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](?:\./)?(.+)", line)
        if not m or m[2] in result:
            raise ValueError(f"bad or duplicate walk digest in {file}")
        result[m[2]] = m[1]
    return result


def freeze(count):
    """Pin the walk inputs before proving. The original six digests omit the corrections."""
    walked, checker = path("WALKED"), path("CHECKER")
    checker.mkdir(parents=True, exist_ok=True)
    if count == 1 and (checker / "checked.json").exists() and packed != (checker / "values/layer00/rows.bin").is_file():
        raise ValueError("use the full run's PACKED setting to preserve its checker receipt")
    hashes = digests(walked / "check.sha256")
    for i in range(count):
        name = f"layer{i:02}"
        claim = walked / "claims" / (name + ".npz")
        key = [forty.digest(claim)] + [hashes[f"{name}/public0/{k}"] for k in ORIGINAL]
        file = checker / (name + ".walk")
        if file.exists() and json.loads(file.read_text()) != key:
            raise ValueError(f"{name} changed after the checker fixed the walk")
        forty.write(file, json.dumps(key))
    forty.write(checker / "check.sha256", (walked / "check.sha256").read_text())


def original(raw, i, claim, hashes):
    name = f"layer{i:02}"
    (raw / (name + ".npz")).write_bytes(claim)
    forty.check_mode(raw / (name + ".npz"))
    layers.public(raw, i, raw, raw)
    for k in ORIGINAL:
        if forty.digest(raw / "public0" / k) != hashes[f"{name}/public0/{k}"]:
            raise ValueError(f"{name} {k} differs from the original walk")


class Rows(Release):
    """Stream packed nibbles then scales in edge.listed order, once per group of rows from one expert."""
    def __init__(self, release, stream):
        self.release, self.stream, self.size = release, stream, 0

    def packed_rows(self, layer, e, w, rows):
        k = N if w == "w2" else D
        if self.release is None:
            x = np.fromfile(self.stream, "u1", len(rows)*k//2).reshape(len(rows), k//2)
            s = np.fromfile(self.stream, "u1", len(rows)*k//32)
        else:
            x, s = self.release.packed_rows(layer, e, w, rows)
            if self.stream is not None:
                x.tofile(self.stream)
                s.tofile(self.stream)
        self.size += x.size + s.size
        return x, s


def inputs(i, mac=False):
    name = f"layer{i:02}"
    checker = path("CHECKER")
    walked = path("WALKED") if "WALKED" in os.environ else checker
    dest = checker / "values" / name
    claim = ((dest if mac else walked / "claims") / (name + ".npz")).read_bytes()
    hashes = digests(walked / "check.sha256")
    frozen = [hashlib.sha256(claim).hexdigest()] + [hashes[f"{name}/public0/{k}"] for k in ORIGINAL]
    if json.loads((checker / (name + ".walk")).read_text()) != frozen:
        raise ValueError(f"{name} differs from the checker's frozen walk")
    # Read a snapshot. This is the only file needed from the batch producer for making values.
    extra = (path("BACK") / name / "edge.npz").read_bytes()
    key = frozen + [hashlib.sha256(extra).hexdigest(), packed]
    files = PUBLIC + (name + ".npz", "subset.npz") + (("rows.bin",) if packed else ())
    return name, dest, claim, hashes, extra, key, files


def make(i):
    name, dest, claim, hashes, extra, key, files = inputs(i)
    dest.parent.mkdir(parents=True, exist_ok=True)
    prior = forty.saved(dest, files, key)
    if prior:
        return prior["counts"]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        raw = Path(tmp) / name
        raw.mkdir()
        original(raw, i, claim, hashes)
        side = Path(tmp) / "edge.npz"
        side.write_bytes(extra)
        subset = {}
        with (raw / "rows.bin" if packed else Path(os.devnull)).open("wb") as stream:
            release = Rows(model(), stream if packed else None)
            counts = edge_layer.augment(raw, i, raw, path("EDGE_PROFILES"), side, release=release, export=subset)
        if release.size != counts["packed_B"]:
            raise ValueError("wrong number of weight bytes")
        np.savez(raw / "subset.npz", **subset)
        counts.update(claim_B=len(claim), edge_B=len(extra), public_B=sum((raw/k).stat().st_size for k in PUBLIC))
        record = dict(key=key, files=forty.describe(raw, files), counts=counts)
        forty.write(raw / "done.json", json.dumps(record))
        if dest.exists():
            shutil.rmtree(dest)
        raw.rename(dest)
        return counts


def verify(i, pin, trusted, negative=False):
    from split import bind
    name, dest, claim, hashes, extra, key, files = inputs(i, True)
    if forty.digest(dest / "done.json") != trusted or not forty.saved(dest, files, key):
        raise ValueError(f"{name} inconsistent checker receipt or changed files")
    with TemporaryDirectory(dir=path("WORK40")) as temp:
        raw = Path(temp)
        original(raw, i, claim, hashes)
        side = raw / "edge.npz"
        side.write_bytes(extra)
        with np.load(dest / "subset.npz") as subset, (dest / "rows.bin" if packed else Path(os.devnull)).open("rb") as stream:
            reader = Rows(None, stream) if packed else None
            edge_layer.augment(raw, i, raw, ".", side, release=reader, replay=subset)
            if stream.read(1):
                raise ValueError("trailing packed weights")
        for file in PUBLIC:
            if (raw / file).read_bytes() != (dest / file).read_bytes():
                raise ValueError(f"{name} differs from the checker's {file}")
        opts = SimpleNamespace(plan=path("WORK40") / "plan", values=raw, proofs=path("BACK") / name,
                               toy=True, prover=shlex.quote(str(path("PROVER"))), verifier=str(path("VERIFIER")))
        rows = bind.recommit(opts, "safeguard", raw)
        try:
            bind.verify(opts, {"weights": pin, "safeguard": rows})
        except sp.CalledProcessError as e:
            if not negative or e.returncode != 1 or e.cmd[1] != opts.plan / "program":
                raise
            # Only a failed batch equation counts. Missing files, IDs or bad ties never count.
            result = sp.run(e.cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
            if result.returncode != 1 or not re.search(r"^NO:.*the check fails at entry", result.stdout, re.M):
                raise
            print("Expected Rust refusal", result.stdout.strip())
            return
        if negative:
            raise ValueError("the forced batch was accepted")
    print(name, "YES (test keys)", flush=True)


def main(action, count):
    start = monotonic()
    if action == "freeze":
        return freeze(count)
    if action in ("profile", "make"):
        with ProcessPoolExecutor(min(count, 8)) as pool:
            result = list(pool.map(profile if action == "profile" else make, range(count)))
        if action == "make":
            root = path("CHECKER")
            table = ["layer " + " ".join(result[0])]
            for i, row in enumerate(result):
                table.append(f"{i:02} " + " ".join(map(str, row.values())))
            table.append("total " + " ".join(str(sum(row[k] for row in result)) for k in result[0]))
            print(*table, sep="\n", flush=True)
            suffix = "-trial" if count == 1 else ""
            forty.write(root / f"counts{suffix}.txt", "\n".join(table)+"\n")
            entries = [forty.digest(root / "values" / f"layer{i:02}/done.json") for i in range(count)]
            receipt = root / f"checked{suffix}.json"
            forty.write(receipt, json.dumps(entries))
            print("Checker receipt", forty.digest(receipt), receipt)
    elif action in ("verify", "refuse"):
        pins = forty.pins(path("EXPECTED_PINS").read_text())
        root = path("CHECKER")
        file = root / ("checked-trial.json" if count == 1 else "checked.json")
        if count == 1 and not file.exists():
            file = root / "checked.json"
        records = json.loads(file.read_text())
        print("Checker receipt", forty.digest(file), file)
        if len(records) < count:
            raise ValueError("incomplete checker receipts")
        for i in range(count):
            verify(i, pins[i], records[i], action == "refuse")
    else:
        raise ValueError("unknown step")
    print(action, count, "layers", round(monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
