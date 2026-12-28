"""python3 -m split.toy FOLDER [cards=2 ...] : made-up experts, the true y, and the programs. "false" changes one y."""
import sys
from pathlib import Path
import numpy as np
from split import model
from split.rules import Split, settings
from plan.check import check

C = {"cards": 2, "slots": 1, "positions": 64, "layers": 2, "width": 128, "heads": 4, "sources": 2, "neurons": 128,
     "experts": 4, "ends": None, "everywhere": True, "hashed": "y"}
rng = np.random.default_rng(0)
bf = lambda x: (np.asarray(x, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)
raw = lambda x: (bf(x).view(np.uint32) >> 16).astype("<u2")[..., None]


def nearest(S, grid):
    """RN: the nearest bf16 number to S 2^grid, ties up. Plain integers, none of the prover's tables."""
    if not S: return 0.0
    drop = max(abs(S).bit_length() - 8, -133 - grid, 0)
    return float((2 * S + (1 << drop) >> drop + 1) if drop else S) * 2.0 ** (grid + drop)


def reference(n, w1, w2, w3, e, w):
    out, hits = [], np.zeros(2, int)
    for i in range(len(n)):
        a, b = (model.m.product(n[i : i + 1], x[e[i]].T, model.PAIR)[0] for x in (w1, w3))
        silu = model.m.whole(model.m.put({"x": np.zeros((1, 4))}, "none", "split_gate", a.reshape(1, -1)).values(), model.SILU_GRID).ravel()
        ten = 10 << -model.PAIR
        hits += [sum(a > ten), sum(abs(b) > ten)]
        silu, b = np.where(a > ten, model.top(), silu), np.array([max(-ten, min(ten, x)) for x in b], object)
        h = [nearest(int(x), model.PAIR + model.SILU_GRID + model.W_GRID) for x in silu * b * int(model.m.whole(w[i], model.W_GRID))]
        out.append([nearest(int(x), model.PAIR) for x in model.m.product(np.array([h]), w2[e[i]].T, model.PAIR)[0]])
    print('neurons held at 10: gate', hits[0], 'up', hits[1], 'of', a.size * len(n))
    return np.array(out)


if __name__ == "__main__":
    folder, c = Path(sys.argv[1]), C | settings(sys.argv)
    rows, d, N, E = c["cards"] * c["slots"] * c["positions"], c["width"], c["neurons"], c["experts"]
    for l in range(c["layers"]):
        for x in (folder / f"layer{l}", folder / f"public{l}"): x.mkdir(parents=True, exist_ok=True)
        w1, w3 = (bf(rng.normal(0, 0.5, (E, N, d))) for _ in "ab"); w2 = bf(rng.normal(0, 0.1, (E, d, N)))
        n, e, w = bf(rng.normal(0, 1, (rows, d))), rng.integers(E, size=rows), bf(rng.uniform(0.05, 0.9, rows))
        y = reference(n.astype(float), w1.astype(float), w2.astype(float), w3.astype(float), e, w.astype(float))
        if "false" in sys.argv and l == 0: y[3, 5] *= 1 + 2**-7
        small = np.zeros((rows, 8)); small[:, 0], small[:, 1], small[:, 2] = e // 16, e % 16, w
        for name, x in {"gate": w1, "up": w3, "down": w2}.items(): raw(x.swapaxes(1, 2)).tofile(folder / f"layer{l}/{name}")  # inputs first
        for name, x in {"n": n, "y": y, "small": small}.items(): raw(x).tofile(folder / f"public{l}/{name}")
    if "check" in sys.argv:
        F = Split(c, plan=False).run(); sys.exit(not check(F, model.call, folder))
    F = Split(c).run(); F.finish(folder / "program", setup=folder / "setup"); print(F.report()[-600:] if F.report() else "")
