"""Plan the products and their one-time proofs before enabling deterministic test keys."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from functions.exact import rules
from plan import indexer, link, master
from plan.audit import report
from plan.size import size
from split.linear import Linear
from split.once import Public

CHECKS = ("program", "weights.once", "safeguard.once", "index")
FILES = (*CHECKS, "setup", "master.setup")


def engine(c):
    # Four limbs for both stacks. A shared public row needs at least 2**15 bf16 words per card.
    if c["cards"] == 8:
        sizes = dict(weight_running=216 << 20, weight_rate_bits=2, weight_tails=128,
                     second_running=1 << 24, second_rate_bits=2, index_running=1 << 21,
                     index_rate_bits=1, byte_price=240_000)
    elif c["experts"] == 384:
        # 2304 rows per matrix, 2**24 points. Leave room in the tails for 200 positions.
        # Round the public row up to a whole fold tile (e.g. 864 positions need 896 Ki words).
        second = max(512, (c["positions"] + 63) // 64 * 64) << 10 if c.get("edge") else 1 << 17
        sizes = dict(weight_running=15 << 19, weight_rate_bits=1, weight_tails=224,
                     second_running=second, second_rate_bits=1, index_running=1 << 19)
    else:
        corner = c["width"] == 512
        sizes = dict(weight_running=c["cards"] << (18 if corner else 17), weight_rate_bits=1, weight_tails=160,
                     second_running=c["cards"] << 17, second_rate_bits=2, index_running=1 << 19,
                     running_width=256 if corner else 128, byte_price=1500, few_roots=False, largest_code=1 << 16)
        if c["width"] == 128:  # Less index work for the small CPU/GPU comparison.
            sizes["index_rate_bits"] = 1
    return dict(weight_cosets=1, running_width=256, index_rate_bits=2, group=16) | sizes | c.get("engine", {})


def together(paths):
    if sys.platform == "darwin":
        # plan.progress.forked needs Linux prctl. Run the same findings serially.
        from unittest.mock import patch
        with patch.object(report, "apart", lambda jobs: lambda: [report.findings(*job) for job in jobs]):
            return report.together(paths, targets=(128, 120))
    return report.together(paths, targets=(128, 120))


def change_marker(path, toy):
    """Keep every other byte, including whitespace. These files bind their own digests."""
    first, body = path.read_bytes().split(b"\n", 1)
    header = json.loads(first)
    old, new = (b'"toy":false', b'"toy":true') if toy else (b'"toy":true', b'"toy":false')
    before = not toy
    if (header["toy"] is not before or first.count(old) != 1 or header.get("uncertified")
            or header.keys() & {"plan", "written", "thin", "texts", "tape"}):
        raise ValueError(f"{path} has an unexpected program header")
    return first.replace(old, new, 1) + b"\n" + body


def for_test_keys(folder):
    # tests/prove.py rebuilds regular .once files from the marked setup with toy targets.
    # Its symlink convention keeps the full-strength one-time programs intact.
    ties = folder / "test-keys"
    ties.mkdir(exist_ok=True)
    for name in FILES:
        path = folder / name
        data = change_marker(folder / "full" / name, True)
        if name.endswith(".once"):
            (ties / name).write_bytes(data)
            path.unlink(missing_ok=True)
            path.symlink_to(Path(ties.name) / name)
        else:
            path.write_bytes(data)


def reaudit(folder, f):
    """Reread the final files against a trusted finished plan. Restore only in scratch."""
    reference = Path(f.path).parent
    with TemporaryDirectory(dir=reference) as temp:
        restored = Path(temp)
        for name in FILES:
            data = change_marker(folder / name, False)
            if data != (reference / name).read_bytes():
                raise ValueError(f"{name} changed beyond the test-key marker")
            (restored / name).write_bytes(data)
        batch = report.audit(restored / "program", f)
        joint = together([restored / name for name in CHECKS])
        if batch != f.audited or "FAILS" in joint:
            raise ValueError(f"restored programs failed re-audit\n{batch}\n{joint}")
        print("restored", batch)
        print("restored", joint.splitlines()[-1], flush=True)


def full(folder, c, *, test_keys=False):
    rules.EXPERTS = 512  # The upstream restriction to 256 belongs to the Lean statement.
    folder = Path(folder)
    out = folder / "full" if test_keys else folder
    out.mkdir(parents=True, exist_ok=True)
    config = c | {"toy": False, "engine": engine(c)}
    print("engine", json.dumps(config["engine"], sort_keys=True))
    f = rules.planner(config, "25MB", Linear).run()
    setup = out / "setup"
    f.finish(out / "program", setup=setup)
    print("\n".join(x for x in f.report().splitlines() if x.startswith(("security", "size", "audit", "AUDIT"))))
    worst, total, _ = f.engine.security()
    if f.program.toy or worst < 128 or total < 120 or not (f.audited or "").startswith("audit passed"):
        raise ValueError("the batch failed the full security checks")

    master.write(setup, out / "master.setup")
    indexer.plan(setup).write(out / "index")
    link.plan(setup, "weights", later=False).write(out / "weights.once")
    public = rules.planner(config, "25MB", Public).run()
    public.finish()
    if public.program.header["safeguard"] != f.program.header["safeguard"]:
        raise ValueError("the once and batch public layouts differ")
    public.program.header["model"] = ""
    public.write(out / "safeguard.once")
    checks = [out / name for name in CHECKS]
    for path in checks[:-1]:
        estimate = size(path)
        print(path.name, estimate)
        # 25 MB is a planning target. The direct Rust verifier accepts less than 1 GiB.
        if estimate.most >= 1 << 30:
            raise ValueError(f"{path.name} could exceed the direct verifier's limit")
    verdict = together(checks)
    print(verdict, flush=True)
    if "FAILS" in verdict:
        raise ValueError("the programs failed the joint audit")

    if test_keys:
        for_test_keys(folder)
        # The GPU prover starts no batch without a request, and tests/prove.py hands this one to it. No rule of ours reads it.
        (folder / "requests").write_text(json.dumps(dict(number=0, seed="0" * 64, temperature=0, prompt=[1], reply=[1])) + "\n")
        reaudit(folder, f)
    return f


def layer_plan(folder, *, edge=False, positions=None):
    """The job and the checker build the same one-card frame without reading a request."""
    from split.large import REAL
    c = REAL | dict(cards=1, layers=1, hashed="gate up y")
    if positions:
        c["positions"] = positions
    return full(folder, c | ({"edge": True} if edge else {}), test_keys=True)
