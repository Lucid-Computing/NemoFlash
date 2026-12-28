"""python -m split.edge_layer MODEL PROFILES NN [small] builds trusted bounds from one released layer.
For KERNELS=theirs the original checked walk stays unchanged. edge.npz adds prefix claims and two index sets.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np

from split import edge
from split.layer import D, E, FP4, N, ROWS, Release, floats
from split.layers import product, words

MATRICES = (("gate", "n", "w1"), ("up", "n", "w3"), ("y", "h", "w2"))


def packed(p, s):
    """Same as edge.profile, directly on released pairs. Each nibble is a small integer in half-scale units."""
    i = np.arange(256)
    a, b = (np.abs(FP4[j] * 2).astype(int) for j in (i & 15, i >> 4))
    scale = s.astype(int) - 128
    pair = p.reshape(*s.shape, 16)
    square = (a*a + b*b).astype("u2")[pair].sum(-1, dtype="i4")
    combined = np.bitwise_or.reduce((a | b).astype("u1")[pair], -1).astype(int)
    zeros = np.frexp(combined & -combined)[1] - 1
    grid = np.where(combined, scale + zeros, 100)
    largest = np.maximum(a, b).astype("u1")[pair].max(-1)
    if (s == 255).any() or (grid < -60).any() or (np.ldexp(largest.astype(float), scale) > 2.**40).any():
        raise ValueError("outside supported released scales")
    return edge.encode_profile(np.ldexp(np.sqrt(square), scale), grid, square >> np.maximum(0, 2 * zeros))


def profiles(release, root, number, small=False, threads=1):
    folder = Path(root) / f"layer{number:02}"
    folder.mkdir(parents=True)
    for name, _, matrix in MATRICES:
        k, width = (N, D) if matrix == "w2" else (D, N)
        heads = np.empty((E, k // 32, 2), "f4")
        if not small:
            detail = np.lib.format.open_memmap(folder / (name + ".detail.npy"), "w+", "u1", (E, width, k // 32))
        def one(i):
            base = f"layers.{number}.ffn.experts.{i}.{matrix}."
            (p, shape), (s, _) = (release.read(base + part) for part in ("weight", "scale"))
            if tuple(shape) != (width, k // 2):
                raise ValueError(f"{base} expected {width} x {k}")
            return packed(p, s.reshape(width, k // 32))

        with ThreadPoolExecutor(threads) as pool:
            for i, (head, code) in enumerate(pool.map(one, range(E))):
                heads[i] = head
                if not small:
                    detail[i] = code
        np.save(folder / (name + ".npy"), heads)


def augment(raw, number, claims, root, extra, *, release=None, slots=0, prove=False, export=None, replay=None):
    """Extend public0 in scratch. The checker uses its immutable walk's claims AND checks all six original file digests first.
    Only the prover reads the expanded matrices. An omitted correction must pass either a fresh dot or the stretch rule.
    """
    folder = Path(root) / f"layer{number:02}"
    dest = raw / "public0"
    slots = slots or ROWS
    proving = prove or (release is None and replay is None)
    data = {}
    counts = dict(listed=0, refinements=0, corrections=0, heads_B=0, detail_B=0, packed_B=0)
    if not proving:
        with np.load(extra) as z:
            data = dict(z)
    with np.load(claims / f"layer{number:02}.npz") as z:
        ids = z["picks"]
        ids = ids[ids >= 0]
        n = len(ids)
        if not 0 < n <= ROWS <= slots:
            raise ValueError("the walk requires active expert rows")
        small = floats(np.fromfile(dest / "small", "<u2")).reshape(ROWS, 8)
        route = np.resize(ids, slots)
        if not np.array_equal(16 * small[:, 0] + small[:, 1], route[:ROWS]):
            raise ValueError("different expert order")
        if slots != ROWS:
            words(small[np.arange(slots) % n]).tofile(dest / "small")
        inputs = {key: floats(np.fromfile(dest / key, "<u2")).reshape(ROWS, -1)[:n] for key in "nh"}
        for name, key, matrix in MATRICES:
            x, v = inputs[key], np.fromfile(dest / name, "<u2").reshape(ROWS, -1)
            width = v.shape[1]
            v = np.resize(v[:n], (slots, width))
            blocks = x.shape[1] // 32
            if replay is None:
                head = np.load(folder / (name + ".npy"), mmap_mode="r")
                path = folder / (name + ".detail.npy")
                detail = np.load(path, mmap_mode="r") if path.exists() else None
                if head.shape != (E, blocks, 2) or (detail is not None and detail.shape != (E, width, blocks)):
                    raise ValueError("wrong release profile shape")
            prefix, listed, finer = (name + suffix for suffix in ("_prefix", "_at", "_refine"))
            if proving:
                padded = edge.frame(x, slots)
                raw_w = np.memmap(raw / "experts0" / ("down" if name == "y" else name), "<u2", "r",
                                  shape=(E, x.shape[1], width))
                s = np.empty((n, width))
                for i in np.unique(ids):
                    w = floats(raw_w[i])
                    ix = np.flatnonzero(route == i)
                    rounded, approx = product(padded[ix], w, keep_sum=True)
                    full = ix[ix < n]
                    if not np.array_equal(rounded[:len(full)], v[full]):
                        raise ValueError(f"layer{number:02} expert {i} {name} differs from the release")
                    s[full], v[ix] = approx[:len(full)], rounded
                g, data[listed], data[finer] = edge.guards(x, ids, v, head, detail, sums=s, approximate=True)
                data[prefix] = v[n:]
            else:
                if data[prefix].shape != v[n:].shape or data[prefix].dtype != v.dtype:
                    raise ValueError("bad prefix rows")
                v[n:] = data[prefix]
            walked = v[:n].copy()
            old = edge._indices(z[listed], walked.size)
            own = z[name + "_own"]
            if own.shape != old.shape or own.dtype != v.dtype:
                raise ValueError("bad walk corrections")
            walked.flat[old] = own
            at = edge._indices(data[listed], walked.size)
            refine = edge._indices(data[finer], walked.size)
            if not proving:
                which = ids
                if export is not None:
                    r, c = np.divmod(refine, width)
                    export[name] = head[ids]
                    export[finer] = detail[ids[r], c]
                subset = replay if replay is not None else export
                if subset is not None:
                    head, detail, which = subset[name], subset[finer], np.arange(n)
                    if (head.shape != (n, blocks, 2) or head.dtype != np.float32
                            or detail.shape != (len(refine), blocks) or detail.dtype != np.uint8):
                        raise ValueError("bad checker profile subset")
                g, _, _ = edge.guards(x, which, v, head, detail, at=at, refine=refine)

            def read(experts, outputs):
                if release is None:  # standalone prover with just the expanded matrices
                    return floats(raw_w[experts, :, outputs])
                w = np.empty((len(experts), x.shape[1]))
                for i in np.unique(experts):
                    mask = experts == i
                    w[mask] = floats(release.words(number, i, matrix, outputs[mask])).T
                return w

            if replay is not None and release is None:  # trust the checker's authenticated listed results
                d = v[:n].copy()
                d.flat[at] = walked.flat[at]
            else:
                d = edge.listed(x, ids, v, at, walked.flat[at], read)
            if not np.array_equal(d, walked):
                raise ValueError("the walk used different corrections")
            counts["listed"] += len(at)
            counts["refinements"] += len(refine)
            counts["corrections"] += int(np.count_nonzero(d != v[:n]))
            counts["heads_B"] += 8 * n * blocks
            counts["detail_B"] += len(refine) * blocks
            counts["packed_B"] += len(at) * blocks * 17
            v.tofile(dest / name)
            g.tofile(dest / (name + "_g"))
            print(f"{name} checked separately {len(data[listed])}/{n*width}, refined {len(data[finer])}", flush=True)
        for key, x in inputs.items():
            words(edge.frame(x, slots)).tofile(dest / key)
    if proving:
        np.savez(extra, **data)
    return counts


if __name__ == "__main__":
    profiles(Release(sys.argv[1]), sys.argv[2], int(sys.argv[3]), "small" in sys.argv[4:])
