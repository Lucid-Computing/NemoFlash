"""One audited 40-layer frame and the three smaller gates run before it."""
from pathlib import Path
import numpy as np

from plan import master
from split import edge
from split.gpu_plan import full
from split.large import REAL
from split.layer import Release, floats
from split.layers import words, q8, product
from split.toy import C


def config(case):
    if case == "full":
        c = REAL | dict(engine=dict(second_running=13 << 20))
    elif case == "small":
        c = REAL | dict(layers=1, experts=8, engine=dict(weight_running=15 << 20, second_running=7 << 20,
                                                       weight_rate_bits=1, second_rate_bits=1, weight_tails=224))
    elif case == "toy8":
        c = C | dict(layers=1, cards=8, positions=256, experts=16,
                     engine=dict(weight_running=1 << 20, second_running=1 << 20, weight_rate_bits=1,
                                 weight_tails=160, running_width=128, few_roots=False, largest_code=1 << 16,
                                 index_running=1 << 19, byte_price=1500))
    elif case == "toy2":
        c = C | dict(layers=1)
    else:
        raise ValueError(case)
    return c | dict(edge=True, hashed="gate up y")


def plan(case, folder):
    full(folder, config(case), test_keys=True)
    for name in ("weights", "safeguard", "index"):
        setup = master.alone(folder / "setup", name, folder / (name + ".setup"))
        if name != "index":
            master.write(setup, folder / (name + ".master"))


def sample(case, raw, model=None, prompt=None):
    """Toy8 sends all 2,048 rows to one expert on the last card. The real trial uses eight released experts."""
    c = config(case)
    slots, count, k = c["cards"] * c["positions"], c["experts"], c["width"]
    dest, mats = raw / "public0", raw / "experts0"
    dest.mkdir(parents=True)
    mats.mkdir()
    if case == "small":
        release = Release(model)
        with np.load(Path(prompt) / "claims/layer00.npz") as z:
            r = np.nonzero(z["picks"] >= 0)[0]
            x = dict(n=q8(z["n"][r]), h=floats(z["h"]))
        ids = np.arange(len(r)) % count
    else:
        ids = np.full(108, count - 1) if case == "toy8" else np.arange(48) % count
        a = np.zeros((len(ids), k))
        a[:, 0] = np.where(np.arange(len(ids)) % 3 == 1, -1, 1)
        a[0, [1, 32]] = 2.**-8, 2.**-26
        a[1:, 32] = 2.**-12
        x = dict(n=a, h=a * .5)
    route = np.resize(ids, slots)
    small = np.zeros((slots, 8))
    small[:, 0], small[:, 1] = route // 16, route % 16
    words(small).tofile(dest / "small")
    for out, key, matrix, name in (("gate", "n", "w1", "gate"), ("up", "n", "w3", "up"), ("y", "h", "w2", "down")):
        padded = edge.frame(x[key], slots)
        words(padded).tofile(dest / key)
        width = k if key == "h" else c["neurons"]
        v, s = np.empty((slots, width), "<u2"), np.empty((len(ids), width))
        bounds = []
        with (mats / name).open("wb") as file:
            for i in range(count):
                if case == "small":
                    w = floats(release.words(0, 48 * i + 47, matrix))
                else:
                    w = np.zeros((k, width))
                    w[0] = (1 + i % 4) * np.where(np.arange(width) % 2, -1, 1)
                    w[32] = 1
                    w[0, :2] = w[1, :2] = 1
                    w[32, 0] = 0
                    w[32, 2] = 2.**-60  # a widely separated term in a different 32-block
                words(w).tofile(file)
                bounds.append(edge.profile(w.T))
                ix = np.flatnonzero(route == i)
                if len(ix):
                    active = ix[ix < len(ids)]
                    v[ix], sums = product(padded[ix], w, keep_sum=True)
                    s[active] = sums[:len(active)]
        head, detail = map(np.stack, zip(*bounds))
        g, at, refine = edge.guards(x[key], ids, v, head, detail, sums=s, approximate=True)
        if case != "small" and (not g.any() or not np.isin([0, 1], at).all()):
            raise ValueError("toy did not exercise stretch and ties")
        v.tofile(dest / out)
        g.tofile(dest / (out + "_g"))
        print(case, out, "listed", len(at), "refine", len(refine), "stretched", np.count_nonzero(g), flush=True)


if __name__ == "__main__":
    import os
    import sys
    from types import SimpleNamespace
    from split import bind
    action, case, location = sys.argv[1:4]
    folder = Path(location)
    if action == "plan":
        plan(case, folder)
    elif action == "sample":
        sample(case, folder, os.environ.get("MODEL"), os.environ.get("WALKED"))
    elif action == "pin":
        p, raw, cmd = sys.argv[4:]
        o = SimpleNamespace(plan=Path(p), values=Path(raw), toy=True, prover=cmd)
        # No master, ID, or proof from the provider. The release expansion is the checker's, made before proving.
        value = bind.recommit(o, "weights", folder)
        (folder / "id").write_text(value + "\n")
    else:
        raise ValueError(action)
