"""One node and one GPU process per step. Only a completed stage can supply files to the next."""
from pathlib import Path
from multiprocessing.connection import Connection
from time import monotonic
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess as sp
import sys

from split.forty import PLAN, describe, digest, write
from split import one_watch
from split.one_watch import room

S = Path(os.environ["ONE_STATE"])
PY = sys.executable
BACK = Path(os.environ["BACK"])
CHECKER = Path(os.environ["CHECKER"])
FP = Path.cwd()
CPU = S / "build/fp/cpu/prove"
GPU = S / "build/fp/build/prove"
BUNDLE = ("weights.proof", "safeguard.proof", "batch.proof", "keep/public/weights.names",
          "keep/public/safeguard.names", "keep/index.seal")
LOG = S / "logs"


def command(name, args, **kwargs):
    log = LOG / (name + ".log")
    with log.open("w") as f:
        try:
            sp.run(args, stdout=f, stderr=sp.STDOUT, check=True, **kwargs)
        except sp.CalledProcessError:
            print("Failed", *args, "log", log, flush=True)
            sp.run(["tail", "-25", log])
            raise
    return log


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(file, text):
    if file.exists():
        require(file.read_text() == text, f"{file} changed, choose a fresh WORK or return folder")
    else:
        write(file, text)


def snapshot(folder, files):
    result = {}
    for k in files:
        p = folder / k
        size = p.stat().st_size
        require(size > 0, f"empty {p}")
        result[k] = [size, p.stat().st_mtime_ns if ".tree." in k else digest(p)]
    return result


def stage(where, name, files, fn, *, disk=1, host=16, cards=0):
    dest, partial = where / name, where / ("." + name)
    where.mkdir(parents=True, exist_ok=True)
    label = str(dest.relative_to(S))
    if dest.exists():
        one_watch.report("resume " + label)
        record = json.loads((dest / "done.json").read_text())
        require(snapshot(dest, files) == record["files"], f"changed completed stage {label}")
        print("resume", label, flush=True)
        return dest
    if partial.exists():
        shutil.rmtree(partial)
    room(label, S, disk, host, cards)
    start = monotonic()
    partial.mkdir()
    fn(partial)
    record = dict(files=snapshot(partial, files), seconds=round(monotonic()-start, 3))
    write(partial / "done.json", json.dumps(record))
    partial.rename(dest)
    print("finished", label, record["seconds"], "s", flush=True)
    return dest


def build(dest):
    fp = dest / "fp"
    shutil.copytree(FP, fp, ignore=shutil.ignore_patterns("build", "target", "__pycache__", ".git"))
    # Linux tmpfs can reject O_DIRECT. This private build writes ordinary files, as for the smaller trees.
    file = fp / "prover/kept.cu"
    code, flag = file.read_text(), "REPLACE | (tree->n >= 1 << 30 ? O_DIRECT : 0)"
    require(code.count(flag) == 1, "unexpected kept-tree writer")
    file.write_text(code.replace(flag, "REPLACE"))
    env = os.environ.copy()
    env.pop("CHECKED", None)
    command("build-gpu", ["make", "-j24", "build/prove"], cwd=fp, env=env)
    command("build-cpu", ["make", "-C", "cpu", "-j24", "prove"], cwd=fp, env=env)


def planning(dest, case):
    log = command(case + "-plan", [PY, "-m", "split.one_cases", "plan", case, dest])
    print(*log.read_text().splitlines()[-2:], sep="\n", flush=True)


def gpu_flags(cards):
    return ["--gpus", str(cards), "--room", "144"]


def pin(root, case, plan, raw):
    def independent(d):
        work = d / "scratch"
        work.mkdir()
        cmd = shlex.join([str(GPU), *gpu_flags(8)])
        command(case + "-pin", [PY, "-m", "split.one_cases", "pin", case, work, plan, raw, cmd])
        value = (work / "id").read_text().strip()
        require(len(value) == 64 and len(bytes.fromhex(value)) == 32, "invalid release pin")
        write(d / "pin.txt", value + "\n")
        shutil.rmtree(work)
    return (stage(root, "independent", ["pin.txt"], independent, disk=38, cards=8) / "pin.txt").read_text().strip()


def prove(root, case, plan, raw, cpu, pin_id=None, shared=None, setup_only=False, reference=None):
    """The same CLI and files as split.forty. Keep stages separate so a failed tie doesn't redo setup."""
    cards = 2 if case == "toy2" else 8
    title = case + ("-cpu-" if cpu else "-gpu-")
    where = root / ("cpu" if cpu else "gpu")
    weights = shared or where

    def execute(program, dest, keep, *extra):
        args = [CPU if cpu else GPU, plan / program, dest / "proof", "--test-keys", "--weights", raw, "--keep", keep]
        if program.endswith(".once") or program == "program":
            args.append("--check")
        if cpu:
            replay = dest / "replay"
            replay.mkdir()
            (replay / ".scratch").touch()
            args += ["--model", "split/model.py", "--replay", replay]
            if program == "program":
                args += ["--receipts", dest / "receipts", "--openings", dest / "openings", "--layout", dest / "layout"]
        else:
            args += [*gpu_flags(cards), "--verbose"]
        command(title + program, [*args, *extra])
        if program == "weights.once" and pin_id is not None:
            require((keep / "public/weights.id").read_bytes().hex() == pin_id, f"{case} wrong weights pin")
        # A nonmatching reference must leave the step unfinished, just like a nonzero exit.
        if reference:
            outputs = {}
            if program.endswith(".once"):
                stack = program.split(".")[0]
                outputs[stack + ".proof"] = dest / "proof"
                outputs[f"keep/public/{stack}.names"] = keep / "public" / (stack + ".names")
            elif program == "program":
                outputs["batch.proof"] = dest / "proof"
            elif program == "index.setup":
                outputs["keep/index.seal"] = keep / "index.seal"
            for k, p in outputs.items():
                require(p.read_bytes() == reference[k].read_bytes(), f"{case} GPU differs from CPU on {k}")

    def trees(stack):
        return [stack + ".head"] + ([] if cpu else [f"{stack}.tree.{i}" for i in range(cards)])

    def step(base, program, files, fn, disk=1):
        host = 256 if cpu else (96 if program == "program" else 24)
        return stage(base, program, files, fn, disk=disk, host=host, cards=0 if cpu else cards)

    def index_setup(d):
        (d / "keep").mkdir()
        execute("index.setup", d, d / "keep")

    def tie(base, stack):
        tree = ["keep/" + k for k in trees(stack)]
        gb = (38 if stack == "weights" else 8) if case == "full" else 4

        def setup(d, parent=None):
            keep = d / "keep"
            keep.mkdir()
            if parent:
                (keep / "master").symlink_to(parent / "keep")
            execute(stack + (".setup" if parent else ".master"), d, keep)

        first = step(base, stack + ".master", tree, setup, gb)
        copy = step(base, stack + ".setup", tree, lambda d: setup(d, first), gb)

        def once(d):
            keep = d / "keep"
            keep.mkdir()
            (keep / "master").symlink_to(first / "keep")
            for k in trees(stack):
                (keep / k).symlink_to(copy / "keep" / k)
            execute(stack + ".once", d, keep)

        result = step(base, stack + ".once", ["proof", "keep/" + stack + ".index",
                      "keep/public/" + stack + ".names", "keep/public/" + stack + ".id"], once)
        return result

    w = tie(weights, "weights")
    got = (w / "keep/public/weights.id").read_bytes().hex()
    require(pin_id is None or pin_id == got, f"{case} weights ID differs from independent pin")
    index = step(weights, "index.setup", ["keep/" + k for k in (*trees("index"), "index.seal")], index_setup)
    if setup_only:
        return
    public = tie(where, "safeguard")

    def batch(d):
        execute("program", d, w / "keep", "--second", public / "keep", "--index", index / "keep",
                "--requests", plan / "requests")

    last = step(where, "program", ["proof"], batch, 3)
    return dict(zip(BUNDLE, [w/"proof", public/"proof", last/"proof", w/"keep/public/weights.names",
                             public/"keep/public/safeguard.names", index/"keep/index.seal"], strict=True))


def gates(stop):
    for case in ("toy2", "toy8", "small"):
        root = S / case
        plan = stage(root, "plan", PLAN, lambda d: planning(d, case))
        if case == "small":
            root = root / os.environ["ONE_REQUEST"]
        data = ["experts0/" + k for k in ("gate", "up", "down")]
        data += ["public0/" + k for k in ("n", "h", "gate", "up", "y", "small", "gate_g", "up_g", "y_g")]
        raw = stage(root, "raw", data, lambda d: command(case + "-raw",
                    [PY, "-m", "split.one_cases", "sample", case, d]), host=12)
        expected = pin(root, case, plan, raw) if case == "small" else None
        reference = prove(root, case, plan, raw, True) if case != "small" else None
        bundle = prove(root, case, plan, raw, False, expected, reference=reference)
        if case != "small":
            for k in BUNDLE:
                require(bundle[k].read_bytes() == reference[k].read_bytes(), f"{case} GPU differs from CPU on {k}")
            print(case, "all proofs, names and index seal match CPU byte for byte", flush=True)
        else:
            print("eight real experts passed --check and independent pin", flush=True)
        if case == stop:
            return


def helper(action, disk, host, base=S):
    room(action, base, disk, host)
    start = monotonic()
    log = command(action, [PY, "-m", "split.one_values", action])
    print("finished", action, round(monotonic()-start, 2), "s", flush=True)
    if action == "make":
        print(log.read_text().splitlines()[-1], flush=True)


def exports():
    """Reserve even a prompt with many more exceptions than our sample."""
    import numpy as np
    sizes = []
    for i in range(40):
        size = (Path(os.environ["WALKED"]) / f"claims/layer{i:02}.npz").stat().st_size + 2_000_000
        with np.load(BACK / f"layer{i:02}/edge.npz") as z:
            for name, blocks in (("gate", 160), ("up", 160), ("y", 72)):
                size += blocks * len(z[name + "_refine"])
                if os.environ["PACKED"] == "1":
                    size += 17 * blocks * len(z[name + "_at"])
        sizes.append(size)
    return 0.1 + sum(sizes) / 1e9, 2 + sum(sorted(sizes)[-8:]) / 1e9


def run_full(action):
    from split.one_values import expanded, receipt
    root = S / "full"
    plan = stage(root, "plan", PLAN, lambda d: planning(d, "full"), host=32)
    raw = Path(os.environ["EXPANDED"])
    raw.mkdir(exist_ok=True)
    helper("profile", 18, 40)
    missing = sum(not expanded(raw / f"experts{i}") for i in range(40))
    helper("expand", 1 + 27.2 * missing, 32)
    expected = pin(root, "full", plan, raw)
    same(CHECKER / "pin.txt", expected + "\n")
    same(CHECKER / "plan.json", json.dumps(describe(plan, PLAN), sort_keys=True))
    shared = root / "gpu"
    prove(root, "full", plan, raw, False, expected, shared=shared, setup_only=True)
    if action == "setup":
        return
    request = root / os.environ["ONE_REQUEST"]
    rows = request / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    os.environ["ROWS"] = str(rows)
    for i in range(40):
        link = rows / f"experts{i}"
        if not link.exists():
            link.symlink_to(raw / link.name)
        require(link.resolve() == raw / link.name, "wrong weight path")
    room("sidecars", BACK, 2.4, 8)
    helper("prove", 10, 48)
    written, scratch = exports()
    room("checker scratch", S, scratch, 48)
    helper("make", written, 48 + scratch, CHECKER)
    print("Trusted checker receipt for check-one.sh", "ONE_RECEIPT=" + receipt(CHECKER), flush=True)
    bundle = prove(request, "full", plan, rows, False, expected, shared=shared)
    room("return", BACK)
    for k, src in bundle.items():
        dest = BACK / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dest)
    print("proofs", BACK, "checker", CHECKER, "pin", expected, flush=True)


def main(action):
    start = monotonic()
    with Connection(int(sys.argv[2])) as channel:
        one_watch.channel = channel
        if action not in ("toy2", "toy8"):
            from split.layer import Release
            release = Release(os.environ["MODEL"])
            names = sorted({f for k, f in release.map.items() if ".ffn.experts." in k})
            meta = [[f, (release.folder/f).stat().st_size, (release.folder/f).stat().st_mtime_ns] for f in names]
            same(S / "release", json.dumps([str(release.folder), digest(release.folder/"model.safetensors.index.json"), meta]))
            for folder in (CHECKER, BACK):
                folder.mkdir(parents=True, exist_ok=True)
                same(folder / "request", os.environ["ONE_REQUEST"])
            helper("freeze", .02, 2, CHECKER)
        stage(S, "build", ["fp/cpu/prove", "fp/build/prove"], build, disk=6, host=64)
        n = 2 if action == "toy2" else 8
        room("devices", S, cards=n)
        log = command("cards", [GPU, "--test-cards", *gpu_flags(n)])
        tested = re.findall(r"^card (\d+) is well:", log.read_text(), re.M)
        require(tested == list(map(str, range(n))), f"expected {n} healthy CUDA devices, see {log}")
        gates(action)
        if action in ("setup", "run"):
            run_full(action)
        print(action, "complete in", round(monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        # The supervisor keeps the exclusive lock until all writers have stopped and cleanup is over.
        with (S / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            LOG.mkdir(exist_ok=True)
            same(S / "package", os.environ["ONE_CODE"])
            sys.exit(one_watch.supervise(S, [PY, "-u", "-m", "split.one", sys.argv[1]]))
    main(sys.argv[1])
