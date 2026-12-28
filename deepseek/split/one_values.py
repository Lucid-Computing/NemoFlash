"""One private process per role. No expanded files, provider values, plans or proofs enter make()."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import shutil
import sys
import numpy as np

from split import closed, edge_layer, forty, layers
from split.closed import path

SLOTS = 2048
NAMES = ("gate", "up", "down")


def receipt(checker):
    """One trusted digest covers the ordered release pin and all 40 checker receipts."""
    return hashlib.sha256((checker/"pin.txt").read_bytes() + (checker/"checked.json").read_bytes()).hexdigest()


def shape(folder):
    # Reuse completed private expansions on this node only. The pin and .once check their contents.
    return [[(folder/k).stat().st_size, (folder/k).stat().st_mtime_ns] for k in NAMES]


def expanded(folder):
    marker = folder / "done.json"
    try:
        return json.loads(marker.read_text()) == shape(folder)
    except FileNotFoundError:
        return False


def expand(i):
    folder = path("EXPANDED") / f"experts{i}"
    if expanded(folder):
        return
    if folder.exists():
        shutil.rmtree(folder)
    tmp = folder.parent / f"partial{i}"
    if tmp.exists():
        shutil.rmtree(tmp)
    closed.model().write(tmp, i)
    (tmp / "experts0").rename(folder)
    tmp.rmdir()
    for k in NAMES:
        (folder/k).chmod(0o400)
    forty.write(folder / "done.json", json.dumps(shape(folder)))
    print("expanded", i, flush=True)


def prove(i):
    """Produce the nine files consumed by the GPU and send just the prefix and exception claims."""
    name = f"layer{i:02}"
    claims, dest = path("WALKED") / "claims", path("ROWS") / f"public{i}"
    out = path("BACK") / name
    out.mkdir(parents=True, exist_ok=True)
    key = [SLOTS, forty.digest(claims / (name + ".npz"))]
    files = [Path(k).name for k in closed.PUBLIC] + ["edge.npz"]
    if not forty.saved(dest, files, key):
        with TemporaryDirectory(dir=dest.parent) as tmp:
            raw = Path(tmp)
            (raw / "experts0").symlink_to(path("EXPANDED") / f"experts{i}")
            layers.public(raw, i, claims, claims)
            pub = raw / "public0"
            edge_layer.augment(raw, i, claims, path("EDGE_PROFILES"), pub / "edge.npz", slots=SLOTS, prove=True)
            forty.write(pub / "done.json", json.dumps(dict(key=key, files=forty.describe(pub, files))))
            if dest.exists():
                shutil.rmtree(dest)
            pub.rename(dest)
    shutil.copyfile(dest / "edge.npz", out / "edge.part")
    (out / "edge.part").replace(out / "edge.npz")


def check(i, replay):
    name, dest, claim, hashes, extra, key, _ = closed.inputs(i, replay)
    files = (name + ".npz", "subset.npz") + (("rows.bin",) if closed.packed else ())
    key.append(SLOTS)
    if replay:
        trusted = json.loads((path("CHECKER") / "checked.json").read_text())["values"][name]
        if forty.digest(dest / "done.json") != trusted or not (receipt := forty.saved(dest, files, key)):
            raise ValueError(f"{name} inconsistent checker receipt")
        if "WALKED" in os.environ:
            local = path("WALKED") / "claims" / (name + ".npz")
            if forty.digest(local) != key[0]:
                raise ValueError(f"{name} differs from local walk claims")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if prior := forty.saved(dest, files, key):
            return prior["counts"]
    with TemporaryDirectory(dir=path("TMPDIR")) as tmp:
        raw = Path(tmp)
        closed.original(raw, i, claim, hashes)
        side = raw / "edge.npz"
        side.write_bytes(extra)
        subset = {}
        context = np.load(dest / "subset.npz") if replay else nullcontext(None)
        rows = (dest if replay else raw) / "rows.bin" if closed.packed else Path(os.devnull)
        with context as subset_in, rows.open("rb" if replay else "wb") as stream:
            reader = (closed.Rows(None, stream) if closed.packed else None) if replay else closed.Rows(
                closed.model(), stream if closed.packed else None)
            counts = edge_layer.augment(raw, i, raw, path("EDGE_PROFILES"), side, slots=SLOTS, release=reader,
                                        replay=subset_in, export=None if replay else subset)
            if (reader is not None and reader.size != counts["packed_B"]) or (replay and stream.read(1)):
                raise ValueError(f"{name} wrong packed weight size")
        public = forty.describe(raw, closed.PUBLIC)
        counts.update(claim_B=len(claim), edge_B=len(extra), public_B=sum(size for size, _ in public.values()))
        if replay:
            if receipt["public"] != public or receipt["counts"] != counts:
                raise ValueError(f"{name} public rows differ from checker")
            (raw / "public0").rename(path("ROWS") / f"public{i}")
        else:
            np.savez(raw / "subset.npz", **subset)
            # Transfer the authenticated hashes and replay data. The Mac regenerates the 4.405 GB itself.
            dest.mkdir(exist_ok=True)
            (dest / "done.json").unlink(missing_ok=True)
            for k in files:
                shutil.copyfile(raw / k, dest / k)
            record = dict(key=key, files=forty.describe(dest, files), counts=counts, public=public)
            forty.write(dest / "done.json", json.dumps(record))
        return counts


def make(i):
    return check(i, False)


def replay(i):
    return check(i, True)


def main(action):
    if action == "freeze":
        closed.freeze(40)
        return
    fn = dict(expand=expand, profile=closed.profile, prove=prove, make=make, replay=replay)[action]
    n = 4 if action == "replay" else 8
    with ProcessPoolExecutor(max_workers=n) as pool:
        counts = list(pool.map(fn, range(40)))
    if action in ("make", "replay"):
        total = {k: sum(row[k] for row in counts) for k in counts[0]}
        print(action, json.dumps(total), flush=True)
        checker = path("CHECKER")
        if action == "make":
            values = {f"layer{i:02}": forty.digest(checker / f"values/layer{i:02}/done.json") for i in range(40)}
            record = dict(values=values, counts=total, packed=closed.packed)
            forty.write(checker / "checked.json", json.dumps(record))
        elif json.loads((checker / "checked.json").read_text())["counts"] != total:
            raise ValueError("checker counts differ")


if __name__ == "__main__":
    main(sys.argv[1])
