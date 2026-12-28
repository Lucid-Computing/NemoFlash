"""Private worker for job40.sh and verify40.sh. Each GPU process sees exactly one card."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from time import monotonic

PLAN = ("program", "index", "setup", "master.setup", "weights.once", "safeguard.once", "requests",
        "weights.master", "weights.setup", "safeguard.master", "safeguard.setup", "index.setup")
WEIGHTS = ("weights.tree.0", "weights.head", "weights.index", "public/weights.names", "public/weights.id", "weights.proof")
INDEX = ("index.tree.0", "index.head", "index.seal")
PROFILES = os.environ.get("EDGE_PROFILES")  # absolute path, from the pinned release
EDGE_ROWS = int(os.environ.get("EDGE_ROWS", 0)) if PROFILES else 0
BUNDLE = ("weights.proof", "safeguard.proof", "batch.proof", "keep/public/weights.names", "keep/public/safeguard.names", "keep/index.seal")
if PROFILES:
    BUNDLE += ("edge.npz",)
GPU = ["build/prove", "--gpus", "1", "--room", "144"]


def check_mode(file):
    import numpy as np
    with np.load(file) as z:
        if any(k == "h" or k.endswith(("_at", "_own")) for k in z) != bool(PROFILES):
            raise ValueError("the walk's corrections require the matching edge plan and profiles")


def plan(folder):
    from plan import master
    from split.gpu_plan import layer_plan
    layer_plan(folder, edge=bool(PROFILES), positions=EDGE_ROWS)
    for stack in ("weights", "safeguard", "index"):
        setup = master.alone(folder / "setup", stack, folder / f"{stack}.setup")
        if stack != "index":
            master.write(setup, folder / f"{stack}.master")


def pins(text):
    lines = text.splitlines()
    if len(lines) != 40 or any(not re.fullmatch(f"{i:02} [0-9a-f]{{64}}", line) for i, line in enumerate(lines)):
        raise ValueError("need exactly 40 ordered weights pins, 00 through 39")
    ids = [line[3:] for line in lines]
    if len(set(ids)) != 40:
        raise ValueError("duplicate weights pins")
    return ids


def pinned(i):
    # A one-layer trial can use the earlier list before the new 40 independent pins exist.
    return pins(Path(os.environ.get("EXPECTED_PINS", state / "pins.txt")).read_text())[i]


def compare(folder, create=False):
    for file in PLAN:
        path = folder / file
        data = (own / file).read_bytes()
        if create and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        if not path.is_file() or path.stat().st_size != len(data) or path.read_bytes() != data:
            raise ValueError(f"{path} differs from the locally audited program")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(path)


def describe(root, files):
    return {f: [(root / f).stat().st_size, digest(root / f)] for f in files}


def saved(root, files, key):
    try:
        record = json.loads((root / "done.json").read_text())
        if record["key"] == key and record["files"] == describe(root, files):
            return record
    except (FileNotFoundError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
        pass


def save(root, sources, key, times=None):
    # The marker follows every byte. A killed worker can leave only an incomplete layer.
    start = monotonic()
    root.mkdir(exist_ok=True, parents=True)
    (root / "done.json").unlink(missing_ok=True)
    for name, src in sources.items():
        dest = root / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not src.stat().st_size:
            raise ValueError(f"empty {src}")
        temp = dest.with_name(dest.name + ".part")
        if name == "weights.proof" and "batch.proof" in sources and os.environ.get("SHARED_WEIGHTS"):
            # Keep one physical copy across prompts on the same output filesystem.
            shared = Path(os.environ["SHARED_WEIGHTS"]) / root.name
            shared.parent.mkdir(parents=True, exist_ok=True)
            if not shared.exists() or digest(shared) != digest(src):
                shutil.copyfile(src, shared.with_suffix(".part"))
                shared.with_suffix(".part").replace(shared)
            temp.unlink(missing_ok=True)
            os.link(shared, temp)
        else:
            shutil.copyfile(src, temp)
        temp.replace(dest)
    record = dict(key=key, files=describe(root, sources), times=times)
    if times is not None:
        times["save"] = round(monotonic() - start, 3)
        times["total"] = round(sum(times.values()), 3)
    write(root / "done.json", json.dumps(record))
    return record


def gpu(program, output, raw, keep, *options):
    keep.mkdir(parents=True, exist_ok=True)
    check = ["--check"] if program.endswith(".once") or program == "program" else []
    print("starting", program, flush=True)
    sp.run([GPU[0], own / program, output, *GPU[1:], "--verbose", "--weights", raw, "--keep", keep,
            "--test-keys", *check, *options], check=True)


def tie(raw, stack):
    keep = raw / stack
    gpu(stack + ".master", raw / "first", raw, keep / "master")
    gpu(stack + ".setup", raw / "copy", raw, keep)
    gpu(stack + ".once", keep / (stack + ".proof"), raw, keep)
    # Test-key selection and leaf salts still require the directory, even with no master files.
    shutil.rmtree(keep / "master")
    (keep / "master").mkdir()
    return keep


def first():
    """Only card zero, before any other worker. The index is identical for every layer."""
    if mode == "pin":
        return
    if mode == "prove":
        if not saved(index, INDEX, "index"):
            raise ValueError("incomplete index cache, rerun setup")
        pinned(0)
    elif mode == "run" or not saved(index, INDEX, "index"):
        source = work / "fresh-index"
        gpu("index.setup", work / "unused", work, source)
        save(index, {f: source / f for f in INDEX}, "index")


def layer(i, release):
    from split.layers import public
    name = f"layer{i:02}"
    part = state / "pins" / name
    # Check only this layer's shards. A missing shard needn't stop the other workers.
    shards = sorted({f for key, f in release.map.items() if key.startswith(f"layers.{i}.ffn.experts.")})
    stats = [(model / f).stat() for f in shards]
    stamp = part.with_suffix(".files")
    current = json.dumps([(f, s.st_size, s.st_mtime_ns) for f, s in zip(shards, stats)])
    if stamp.exists() and stamp.read_text() != current:
        raise ValueError(f"{name} release files changed, use a fresh STATE")
    if not stamp.exists():
        write(stamp, current)
    pin = part.read_text().strip() if part.exists() else None
    expected = pinned(i) if os.environ.get("EXPECTED_PINS") else None
    if expected and (pin or mode == "prove") and pin != expected:
        raise ValueError(f"{name} cached pin differs from expected release pin")
    if mode == "prove":
        pin = pinned(i)
    if pin and not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError(f"bad pin for {name}")
    cache, out = state / name, back / name
    claim = digest(claims / (name + ".npz")) if mode in ("run", "prove") else None
    if pin:
        if mode == "pin":
            return dict(times={}, files={}, status="cached")
        done = saved(out, BUNDLE, [pin, claim]) if claim else saved(cache, WEIGHTS, pin)
        if done:
            return done | dict(status="cached")
    mark = monotonic()
    times = {}

    def elapsed(key):
        nonlocal mark
        end = monotonic()
        times[key], mark = round(end - mark, 3), end

    if mode == "prove":
        if not saved(cache, WEIGHTS, pin):
            raise ValueError("incomplete weights cache, rerun setup")
        elapsed("load")
    with TemporaryDirectory(prefix=name + "-", dir=work) as tmp:
        raw = Path(tmp)
        release.write(raw, i)
        elapsed("expand")
        if not pin:
            # Fresh first-table computation. No claims, proof, kept files or prover IDs enter it.
            result = sp.check_output([sys.executable, "-m", "split.bind", own, raw, "--pin", "--toy",
                                      "--prover", " ".join(GPU)], text=True).strip()
            if not re.fullmatch("[0-9a-f]{64}", result):
                raise ValueError(f"invalid independent pin {result!r}")
            if expected and result != expected:
                raise ValueError(f"{name} computed {result}, expected release pin {expected}")
            pin = result
            write(part, pin + "\n")
            elapsed("pin")
        if mode == "pin":
            times["total"] = round(sum(times.values()), 3)
            return dict(times=times, files={})
        if claim:
            check_mode(claims / (name + ".npz"))
            # In edge mode augment checks the active products and makes the prefixes in one pass.
            public(raw, i, claims, claims if PROFILES else None)
            if PROFILES:
                from split.edge_layer import augment
                augment(raw, i, claims, PROFILES, raw / "edge.npz", release=release, slots=EDGE_ROWS, prove=True)
            elapsed("rows")
        weights = cache
        if mode != "prove":
            weights = tie(raw, "weights")
            elapsed("setup")
        if (weights / "public/weights.id").read_bytes().hex() != pin:
            raise ValueError("weights ID differs from the independent release pin")
        if mode == "setup":
            (cache / "master").mkdir(exist_ok=True, parents=True)
            record = save(cache, {f: weights / f for f in WEIGHTS}, pin, times)
        else:
            rows = tie(raw, "safeguard")
            elapsed("public")
            weights.joinpath("master").mkdir(exist_ok=True)
            gpu("program", raw / "batch.proof", raw, weights, "--second", rows, "--index", index, "--requests", own / "requests")
            elapsed("batch")
            if digest(claims / (name + ".npz")) != claim:
                raise ValueError("claims changed during proving")
            sources = (weights / "weights.proof", rows / "safeguard.proof", raw / "batch.proof",
                       weights / "public/weights.names", rows / "public/safeguard.names", index / "index.seal")
            if PROFILES:
                sources += (raw / "edge.npz",)
            record = save(out, dict(zip(BUNDLE, sources, strict=True)), [pin, claim], times)
        return record


def worker(rank, layers):
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        n = len(allowed) // 8
        if n and layers != [0]:
            os.sched_setaffinity(0, allowed[rank*n:(rank+1)*n])
    if rank or layers == [0]:
        sp.run([GPU[0], "--test-cards", *GPU[1:]], check=True)
    if layers == [0]:
        first()
    from split.layer import Release
    release = Release(model)
    failed = False
    for i in layers:
        if os.environ.get("EXPECTED_PINS") and (work / "stop").exists():
            return 1
        name = f"layer{i:02}"
        try:
            record = layer(i, release)
            if layers == [0]:
                pin = pinned(0) if mode == "prove" else (state / "pins" / name).read_text().strip()
                print("Independent weights pin 00", pin, flush=True)
                if os.environ.get("PIN00") and os.environ["PIN00"] != pin:
                    raise ValueError("the layer 00 pin differs from the earlier release check")
                if mode in ("run", "prove") and os.environ.get("VERIFIER"):
                    from split.layers import public
                    with TemporaryDirectory(dir=work) as tmp:
                        public(Path(tmp), i, claims, claims)
                        if PROFILES:
                            from split.edge_layer import augment
                            augment(Path(tmp), i, claims, PROFILES, back / name / "edge.npz", release=release, slots=EDGE_ROWS)
                        sp.run([sys.executable, "-m", "split.bind", own, tmp, back / name, "--toy", "--weights-id", pin,
                                "--prover", " ".join(GPU), "--verifier", os.environ["VERIFIER"]], check=True)
            record.setdefault("status", "ok")
        except Exception as error:
            failed = True
            print(f"{name} FAILED: {error}", file=sys.stderr, flush=True)
            if os.environ.get("EXPECTED_PINS"):
                (work / "stop").touch()
                return 1
            record = dict(status="FAILED", times={}, files={})
        write(work / (name + ".json"), json.dumps(record))
        print(name, record["status"], record["times"], flush=True)
    return int(failed)


def table(count):
    fields = "expand pin rows setup load public batch save total".split()
    print("layer status", *fields, "weights_B safeguard_B batch_B all_B")
    failed = False
    for i in range(count):
        try:
            r = json.loads((work / f"layer{i:02}.json").read_text())
        except FileNotFoundError:
            r = dict(status="missing", times={}, files={})
        failed |= r["status"] not in ("ok", "cached")
        sizes = {k: v[0] for k, v in r["files"].items()}
        print(f"{i:02}", r["status"], *(r["times"].get(k, "-") for k in fields),
              *(sizes.get(k, 0) for k in BUNDLE[:3]), sum(sizes.values()))
    if count == 40 and mode != "prove":
        if not all((state / "pins" / f"layer{i:02}").is_file() for i in range(40)):
            print("Release pins incomplete. Rerun to fill the missing layers.", file=sys.stderr)
            return 1
        text = "".join(f"{i:02} {(state / 'pins' / f'layer{i:02}').read_text().strip()}\n" for i in range(40))
        pins(text)
        path = state / "pins.txt"
        if path.exists() and path.read_text() != text:
            raise ValueError("the pins differ from the earlier list")
        write(path, text)
    return int(failed)


def init():
    if state.resolve() == back.resolve():
        raise ValueError("keep the trusted release STATE separate from BACK")
    state.mkdir(parents=True, exist_ok=True)
    (state / "pins").mkdir(exist_ok=True)
    idx = model / "model.safetensors.index.json"
    # Catch accidental reuse. The released files and the setup directory must stay immutable.
    identity = json.dumps([str(model.resolve()), digest(idx)])
    stamp = state / "release.json"
    if stamp.exists() and stamp.read_text() != identity:
        raise ValueError("use a new STATE for a different release")
    if not stamp.exists():
        write(stamp, identity)
    compare(state / "plan", mode != "prove")
    if mode in ("run", "prove"):
        compare(back / "plan", True)


def verify():
    if PROFILES:
        raise ValueError("use split.check40 with the checker's own KERNELS=theirs walk")
    from types import SimpleNamespace
    from split import bind
    from split.layers import public
    expected = pins(Path(os.environ["PINS"]).read_text())
    compare(back / "plan")
    started = monotonic()
    for i, pin in enumerate(expected):
        start = monotonic()
        with TemporaryDirectory(dir=work) as tmp:
            vals = Path(tmp)
            check_mode(claims / f"layer{i:02}.npz")
            public(vals, i, claims, Path(os.environ["VALUES"]))
            o = SimpleNamespace(plan=own, values=vals, proofs=back / f"layer{i:02}", toy=True,
                                prover=shlex.quote(os.environ["PROVER"]), verifier=os.environ["VERIFIER"])
            rows = bind.recommit(o, "safeguard", vals)
            bind.verify(o, {"weights": pin, "safeguard": rows})
        print(f"layer{i:02} YES TOY {monotonic()-start:.3f}s", flush=True)
    unit = 1 if sys.platform == "darwin" else 1024
    rss = [round(resource.getrusage(k).ru_maxrss * unit / 1e6) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    print(f"Verified 40 layers in {monotonic()-started:.2f}s. Peak MB for checker and largest child {rss}")


if __name__ == "__main__":
    work = Path(os.environ["WORK40"])
    own = work / "plan"
    back, claims, model, state = (Path(os.environ.get(k, ".")) for k in ("BACK", "CLAIMS", "MODEL", "STATE"))
    cmd, *args = sys.argv[1:]
    mode = os.environ.get("MODE")
    index = (work if mode == "run" else state) / "index"
    if cmd == "plan":
        plan(own)
    elif cmd == "init":
        init()
    elif cmd == "worker":
        sys.exit(worker(int(args[0]), list(map(int, args[1:]))))
    elif cmd == "table":
        sys.exit(table(int(args[0])))
    elif cmd == "verify":
        verify()
    else:
        sys.exit("unknown task")
