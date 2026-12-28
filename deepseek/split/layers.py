"""One fixed slot for any released layer. Run python3 -m split.layers FOLDER MODEL CLAIMS NN for a single case."""
import sys
from pathlib import Path

import numpy as np

from split.layer import D, E, N, ROWS, Release, floats


# NumPy equivalents of layer.py's roundings so the small checker needs no torch.
def words(x):
    """float32 to bf16, nearest even (the intermediate rounding before q8)."""
    bits = x.astype("<f4").view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def up(x):
    unit = np.ldexp(1., np.maximum(-133, np.frexp(x)[1] - 8))
    return words(np.floor(x / unit + .5) * unit)


def product(x, w, *, keep_sum=False):
    """Only sums close enough to a rounding boundary need the integer dot product."""
    y = x @ w
    if keep_sum:
        approx = y.copy()  # for choosing the exception list, before replacing ambiguous dots
    # Each bf16 product fits float64 exactly. At most k additions, partial sums bounded by k * max |xw|.
    error = x.shape[1]**2 * 2.**-52 * np.abs(x).max(1, keepdims=True) * max(abs(w.min()), abs(w.max()))
    for r, c in zip(*np.nonzero(up(y - error) != up(y + error))):
        # All products are multiples of 2**-266. Round the exact signed integer, ties toward +infinity.
        total = sum(map(int, np.ldexp(x[r] * w[:, c], 266)))
        drop = max(133, abs(total).bit_length() - 8)
        y[r, c] = ((total + (1 << (drop - 1))) >> drop) * 2.**(drop - 266)
    return (up(y), approx) if keep_sum else up(y)


def q8(a):
    """E4M3FN in 32-element groups. Three fraction bits, least subnormal 2**-9."""
    v = (a.astype("<u4") << 16).view("<f4").reshape(-1, 32)
    m, e = np.frexp(np.maximum(np.abs(v).max(1), np.float32(1e-4)) * np.float32(1 / 448))
    scale = np.ldexp(np.float32(1), e - (m == .5))[:, None]
    x = np.clip(v / scale, -448, 448)
    unit = np.ldexp(np.float32(1), np.maximum(np.frexp(x)[1] - 4, -9))
    return ((np.rint(x / unit) * unit).astype(np.float64) * scale).reshape(a.shape)


def public(folder, layer, claims, values=None):
    """Prover checks all products. Checker supplies independent n, picks and weights, and checks products via split.bind."""
    name = f"layer{layer:02}"
    if layer not in range(40):
        raise ValueError(f"unknown {name}")
    file = name + ".npz"

    def field(z, key, dtype, shape):
        a = z[key]
        if a.dtype != dtype or a.shape != shape:
            raise ValueError(f"{name} expected {key} {dtype} {shape}")
        return a

    with np.load((claims if values is None else values) / file) as z:
        tokens = len(z["picks"])
        picks = field(z, "picks", np.int32, (tokens, 6))
        if tokens > 42 or (picks < -1).any() or (picks >= E).any():
            raise ValueError(f"{name} invalid picks or token count")
        row, col = np.nonzero(picks >= 0)
        e = picks[row, col]
        if len(e) > ROWS:
            raise ValueError(f"{name} too many rows")
        raw = field(z, "n", np.uint16, (tokens, D))[row]
        route = field(z, "weights", np.float32, (tokens, 6))[row, col]

    with np.load(claims / file) as z:
        outputs = {k: field(z, k, np.uint16, (len(e), width)) for k, width in dict(gate=N, up=N, y=D).items()}
        own_h = field(z, "h", np.uint16, (len(e), N)) if "h" in z else None  # from a run with DeepSeek's own sums and curve
    # A layer with no active picks has only dummy zero products, using expert zero.
    if not len(e):
        e, raw, route = np.zeros(1, np.int32), np.zeros((1, D), np.uint16), np.zeros(1, np.float32)
        outputs = {k: np.zeros((1, a.shape[1]), np.uint16) for k, a in outputs.items()}

    def finite(key, a):
        bad = ((a & 0x7f80) == 0x7f80).any(axis=1)
        if bad.any():
            raise ValueError(f"{name} expert {e[bad][0]} nonfinite {key}")

    for k, a in dict(n=raw, **outputs).items():
        finite(k, a)
    if not np.isfinite(route).all():
        raise ValueError(f"{name} expert {e[~np.isfinite(route)][0]} nonfinite weight")
    n = q8(raw)
    g = np.minimum(floats(outputs["gate"]), 10)
    u = np.clip(floats(outputs["up"]), -10, 10)
    with np.errstate(over="ignore"):
        intermediate = words(route[:, None].astype(float) * (g / (1 + np.exp(-g))) * u)
    finite("h", intermediate)
    h = q8(intermediate) if own_h is None or not len(row) else floats(own_h)
    finite("h", words(h))
    for k, x in (("n", n), ("h", h)):
        if not np.array_equal(floats(words(x)), x):
            raise ValueError(f"{name} {k} does not fit bf16")

    if values is None:
        for key, x, matrix in (("gate", n, "gate"), ("up", n, "up"), ("y", h, "down")):
            shape = (E, x.shape[1], outputs[key].shape[1])
            data = np.memmap(folder / "experts0" / matrix, "<u2", mode="r", shape=shape)
            for i in np.unique(e):
                at = np.flatnonzero(e == i)
                got = product(x[at], floats(data[i]))
                diff = got != outputs[key][at]
                if diff.any():
                    r, c = np.unravel_index(diff.argmax(), diff.shape)
                    raise ValueError(f"{name} expert {i} {key}[{at[r]},{c}] expected {got[r,c]:04x}, got {outputs[key][at[r],c]:04x}")
            del data

    dest = folder / "public0"
    dest.mkdir(parents=True, exist_ok=True)
    fill = np.arange(ROWS) % len(e)
    small = np.zeros((len(e), 8))
    small[:, 0], small[:, 1] = e // 16, e % 16
    for k, x in dict(n=words(n), h=words(h), small=words(small), **outputs).items():
        x[fill].tofile(dest / k)
    print(f"{name} {len(row)} active rows", flush=True)


if __name__ == "__main__":
    folder, model, claims = map(Path, sys.argv[1:4])
    layer = int(sys.argv[4])
    Release(model).write(folder, layer)
    public(folder, layer, claims)
