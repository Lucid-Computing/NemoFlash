"""python -m split.test_edge CASE [hide] makes the full-strength one-card toy. Hide drops one real discrepancy."""
from pathlib import Path
import sys
import numpy as np
from split.edge import checked, frame, guards, profile, stretch
from split.gpu_plan import full
from split.layer import floats
from split.layers import up, words, q8
from split.toy import C


def binade_edges():
    """Zero and powers of two need the smaller neighbour spacing, even when S equals v."""
    x = np.zeros((2, 5120))
    w = np.zeros((1, 5120))
    x[0, :128:32] = 1, 2.**-25, -1, -2.**-25
    x[1, :192:32] = 2.**14, 2.**-10, 2.**-10, 2.**-10, -2.**14, 1
    x[1, 161] = -3 * 2.**-10
    w[0, :192:32] = w[0, 161] = 1
    assert np.array_equal(q8(words(x)), x)
    blocks = (x * w).reshape(len(x), -1, 32).sum(2)
    assert np.array_equal(blocks.astype("f4"), blocks)
    s = blocks.sum(1, keepdims=True)
    v, d = up(s), words(blocks.cumsum(1, dtype="f4")[:, -1])
    assert np.array_equal(s[:, 0], [0, 1]) and np.array_equal(floats(d), [-2.**-25, 1 - 2.**-8])
    head, detail = profile(w)
    ids = np.zeros(len(x), int)
    g, at, refine = guards(x, ids, v, head[None], detail[None], sums=s)
    assert np.array_equal(at, [0, 1]) and not g.any()
    _, got = checked(x, ids, v, head[None], detail[None], at, refine, d, lambda e, j: w[j])
    assert np.array_equal(got[:, 0], d)
    for hidden in at:
        try:
            guards(x, ids, v, head[None], detail[None], at=at[at != hidden], refine=at[at == hidden])
        except ValueError as exc:
            assert "unlisted position" in str(exc)
        else:
            raise AssertionError("an omitted correction with S = v was accepted")
    return x, w, blocks


def toy(folder, hide=False):
    from plan import master
    c = C | dict(cards=1, layers=1, positions=64, hashed="gate up y", edge=True)
    (folder / "experts0").mkdir(parents=True, exist_ok=True)
    dest = folder / "public0"
    dest.mkdir(exist_ok=True)
    slots, k = c["positions"], c["width"]
    rows = slots // 2
    ids = np.arange(rows) % c["experts"]
    small = np.zeros((slots, 8))
    small[:, 1] = np.resize(ids, slots)
    words(small).tofile(dest / "small")
    n = np.zeros((rows, k))
    n[:, 0] = 1
    n[0, [1, 32]] = 2.**-8, 2.**-26
    assert np.array_equal(q8(words(n)), n)
    inputs = {"n": n}
    for name, key, matrix in (("gate", "n", "gate"), ("up", "n", "up"), ("y", "h", "down")):
        w = np.zeros((c["experts"], k, k))
        w[:, 0] = 1
        if name == "gate":
            w[0, 1, :2] = w[0, 32, 1] = 1
        if name == "y":
            inputs["h"] = q8(words(np.full((rows, k), 1 / (1 + np.exp(-1)))))
        words(w).tofile(folder / "experts0" / matrix)
        x = inputs[key]
        padded = frame(x, slots)
        words(padded).tofile(dest / key)
        sums = np.stack([r @ w[i] for r, i in zip(padded, np.resize(ids, slots))])
        v = up(sums)
        s, d = sums[:rows], words(sums[:rows])  # here, at most two nonzero blocks
        head, detail = map(np.stack, zip(*(profile(a.T) for a in w)))
        g, at, refine = guards(x, ids, v, head, detail, sums=s)
        if name == "gate":
            # 1+2^-8 and 1+2^-8+2^-26 both become a float32 midpoint, then 1 by nearest even.
            assert (v[0, :2] == 0x3f81).all() and (d[0, :2] == 0x3f80).all()
            assert np.array_equal(at, [0, 1])
            if hide:
                at = at[:1]
        factors, output = checked(x, ids, v, head, detail, at, refine, d.flat[at], lambda e, j: w[e, :, j])
        shifted = up(s + floats(factors[:rows]) * (s - floats(v[:rows])))
        if name == "gate" and hide:
            assert shifted[0, 1] != v[0, 1] and output[0, 1] != d[0, 1]
        else:
            assert np.array_equal(g, factors) and np.array_equal(output, d) and np.array_equal(shifted, v[:rows])
        v.tofile(dest / name)
        factors.tofile(dest / (name + "_g"))
    plan = folder / "plan"
    full(plan, c, test_keys=True)
    for name in ("weights", "safeguard", "index"):
        setup = master.alone(plan / "setup", name, plan / (name + ".setup"))
        if name != "index":
            master.write(setup, plan / (name + ".master"))


if __name__ == "__main__":
    binade_edges()
    toy(Path(sys.argv[1]), "hide" in sys.argv)
