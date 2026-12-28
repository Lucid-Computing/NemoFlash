"""The checker's public stretch around a claimed bf16 word. Zero stretch is reserved for checked exceptions."""
import numpy as np


def stretch(v, error):
    """Return bf16 words for g. A zero requires an exception. Otherwise RN(v + (1+g)(S-v))=v buys >error both ways."""
    mag = v & 0x7fff
    if v.dtype != np.uint16 or (mag >= 0x7f80).any() or (v == 0x8000).any():
        raise ValueError("invalid claimed bf16")
    if not np.isfinite(error).all() or (np.asarray(error) < 0).any():
        raise ValueError("invalid error")
    # Half the smaller neighbour spacing, including the narrower binade below a power of two.
    half = np.ldexp(1., np.maximum(-134, (mag >> 7).astype(int) - 135 - (mag % 128 == 0)))
    ok = (mag != 0x7f7f) & (error < half)
    e = np.where(ok, error, 0.)
    # Round up strictly, even for zero error. g is a multiple of 2**-39.
    ratio = (e / (half - e)).astype("<f4")
    g = np.maximum(0x2f80, (ratio.view("<u4") >> 16) + 1)
    return np.where(ok, g, 0).astype("<u2")


# Each released block gets a 3-bit increase over its expert's least grid and a 5-bit upper bound
# on length in those units. Code 255 falls back to the expert's bound. No norms from the prover.
_LENGTH = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19, 20, 21, 22, 23, 24,
                    25, 26, 27, 28, 29, 30, 32, 34, 36, 38, 40, 44, 48, 52, 60, 68])


def _blocks(a, *, weights=False):
    """Dyadic grids and lengths. The checked domain leaves every float32 intermediate normal or zero."""
    a = np.asarray(a, float).reshape(len(a), -1, 32)
    if not np.isfinite(a).all() or np.max(np.abs(a)) > 2.**40 or a.shape[1] > 160:
        raise ValueError("outside the supported exponent range or shape")
    mant, exp = np.frexp(np.abs(a))
    bits = (mant * 256).astype(int)
    if np.any(mant * 256 != bits):
        raise ValueError("expected bf16 inputs")
    grid = np.where(bits, exp - 9 + np.frexp(bits & -bits)[1], 100).min(-1)
    if np.any(grid < (-60 if weights else -31)) or np.any(
            np.ldexp(np.abs(a).max(-1), -grid) > (12 if weights else 448 * 512)):
        raise ValueError("outside the FP4/FP8 block bounds")
    # At most 32 squares of 18-bit integers. Even binary64 adds them exactly.
    return np.sqrt(np.sum(a * a, axis=-1)), grid


def profile(w):
    """Once per trusted expert matrix w[output,input]. Keep head[block,2] and, optionally, detail[output,block]."""
    norm, grid = _blocks(w, weights=True)
    # Compare squared lengths to squared cutoffs to avoid rounding down at integer boundaries.
    square = np.ldexp(np.sum(np.asarray(w, float).reshape(len(w), -1, 32)**2, axis=-1), -2 * grid)
    return encode_profile(norm, grid, square)


def encode_profile(norm, grid, square):
    base = grid.min(0)
    head = np.stack((np.nextafter(norm.max(0).astype('f4'), np.float32(np.inf)), base), axis=-1).astype('f4')
    code = (grid - base) * 32 + np.searchsorted(_LENGTH**2, square)
    return head, np.minimum(255, code).astype('u1')


def frame(x, slots=256):
    """First the active uses. Repeated rows become exact prefix checkpoints, with the same expert IDs."""
    n, k = x.shape
    if not 0 < n <= slots or k % 32:
        raise ValueError("bad input frame")
    rows = np.arange(slots) % n
    count = np.bincount(rows)
    end = np.arange(slots) // n * (k // 32) // count[rows]
    end[:n] = k // 32
    return np.where(np.arange(k) < 32 * end[:, None], x[rows], 0)


def _error(nx, gx, nw, gw, ends):
    """One or more independent rows. ends contains upper bounds on absolute prefix sums, including the final sum."""
    b, grid = nx * nw, gx + gw
    total = b.sum(1)
    # A preliminary uniform bound covers the 32 inner and <=160 outer roundings, and binary64 arithmetic here.
    cushion = total * 2.**-12
    caps = []
    left, start = 0, 0
    for j, right in enumerate(ends.T, 1):
        stop = j * b.shape[1] // ends.shape[1]
        part = b[:, start:stop]
        before = part.cumsum(1)
        reach = np.minimum(left + before, (right[:, None] + part.sum(1, keepdims=True)) - before)
        caps.append(np.frexp(reach + cushion[:, None])[1] - 24)
        left, start = right[:, None], stop
    q = np.concatenate(caps, axis=1)
    # Allow even sequential float32 within a block. For the walk's exact block rounded once this overpays.
    inner = np.frexp(b * (1 + 2.**-12))[1] - 24
    error = np.where(inner > grid, np.ldexp(1., inner + 4), 0.).sum(1)

    # cost[j] is the largest possible error so far among paths carrying a guaranteed grid <= 2**j.
    # An addition merges by min. A round at level r can cost 2**(r-1) only from a finer grid,
    # and then the result has grid at least r. All larger levels inherit this path's cost.
    lo, hi = int(grid.min()), int(q.max())
    if lo < hi:
        levels = np.arange(lo, hi + 1)
        cost = np.full((len(b), len(levels)), -np.inf)
        cost[:, -1] = 0  # exact zero
        for least, cap in zip(grid.T, q.T):
            merged = np.where(levels >= least[:, None], cost[:, -1:], cost)
            lost = np.where(levels[1:] <= cap[:, None], merged[:, :-1] + np.ldexp(1., levels[:-1]), -np.inf)
            merged[:, 1:] = np.maximum(merged[:, 1:], lost)
            cost = np.maximum.accumulate(merged, axis=1)
        error += cost[:, -1]
    return error * (1 + 2.**-32)


def _indices(at, size):
    if (at.dtype != np.int64 or at.ndim != 1 or (at < 0).any() or (at >= size).any()
            or (at[1:] <= at[:-1]).any()):
        raise ValueError("bad list of positions")
    return at


def guards(x, ids, v, head, detail=None, *, sums=None, at=None, refine=None, approximate=False):
    """One projection. v includes the framed prefixes. head and optional detail have a leading expert axis.
    Prover supplies active sums to pick two lists. Checker uses only those lists and must check d at every at.
    Both commit v and the returned factors, including zero on the independently checked positions and prefix rows.
    """
    from split.layer import floats
    from split.layers import up
    n, width = len(x), v.shape[1]
    active = v[:n]
    if (v.dtype != np.uint16 or ((v & 0x7fff) >= 0x7f7f).any() or (v == 0x8000).any()
            or not 0 < n <= len(v) or ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any() or (ids >= len(head)).any()):
        raise ValueError("bad frame, expert or bf16 word")
    if sums is None:
        _indices(at, active.size)
        _indices(refine, active.size)
        if refine.size and (detail is None or np.intersect1d(at, refine, assume_unique=True).size):
            raise ValueError("unavailable or redundant refinement")
    nx, gx = _blocks(x)
    nw, gw = head[ids].transpose(2, 0, 1)
    nw, gw = nw.astype(float), gw.astype(int)
    count = np.bincount(np.arange(len(v)) % n)
    g = np.zeros_like(v)

    def missed():
        moved = sums + floats(g[:n]) * (sums - floats(active))
        if approximate:  # selecting the list from binary64 dots, with room for their roundoff
            slack = (nx * nw).sum(1, keepdims=True) * 2.**-38 * (1 + floats(g[:n]))
            return (g[:n] == 0) | (up(moved - slack) != active) | (up(moved + slack) != active)
        return (g[:n] == 0) | (up(moved) != active)

    for k in np.unique(count):
        rows = np.flatnonzero(count == k)
        points = rows[:, None] + n * (np.arange(1, k + 1) % k)
        ends = abs(floats(v[points])) * 1.004 + 2.**-134
        coarse = _error(nx[rows], gx[rows], nw[rows], gw[rows], ends.max(2))
        g[rows] = stretch(active[rows], coarse[:, None])
    if sums is not None:
        refine = np.flatnonzero(missed()) if detail is not None else np.empty(0, np.int64)
    r, c = np.divmod(refine, width)
    for k in np.unique(count[r]):
        where = np.flatnonzero(count[r] == k)
        for start in range(0, len(where), 4096):
            part = where[start:start + 4096]
            i, j = r[part], c[part]
            # A portable checker can bring just the requested codes, in validated refinement order.
            code = detail[part] if detail.ndim == 2 else detail[ids[i], j]
            fine = gw[i] + (code >> 5)
            length = np.ldexp(_LENGTH[code % 32], fine)
            fine, length = np.where(code == 255, gw[i], fine), np.where(code == 255, nw[i], length)
            points = i[:, None] + n * (np.arange(1, k + 1) % k)
            ends = abs(floats(v[points, j[:, None]])) * 1.004 + 2.**-134
            e = _error(nx[i], gx[i], length, fine, ends)
            g[i, j] = stretch(active[i, j], e)
    if sums is not None:
        missing = missed()
        at = np.flatnonzero(missing)
        refine = refine[~missing.flat[refine]]
    g.flat[at] = 0
    if np.count_nonzero(g[:n] == 0) != len(at):
        raise ValueError("unlisted position without a valid stretch")
    return g, at, refine


def checked(x, ids, v, head, detail, at, refine, own, read):
    """Checker for one projection. read(experts, outputs) returns those rows of the local release, as numbers.
    Commit frame(x,len(v)), repeated ids, v and g with split.bind. Use the corrected active words for the walk.
    """
    g, _, _ = guards(x, ids, v, head, detail, at=at, refine=refine)
    return g, listed(x, ids, v, at, own, read)


def listed(x, ids, v, at, own, read):
    """Recompute every listed word, including those absent from the walk's correction list."""
    from split.layers import words
    if own.dtype != np.uint16 or own.shape != at.shape:
        raise ValueError("bad listed words")
    d = v[:len(x)].copy()
    for start in range(0, len(at), 256):
        part = slice(start, start + 256)
        r, j = np.divmod(at[part], v.shape[1])
        w = np.asarray(read(ids[r], j), float)
        if w.shape != (len(r), x.shape[1]):
            raise ValueError("bad released row")
        # walk.py rounds each exact block once. expert.cpp adds inside the block in float32.
        # The margin covers either order. For an exception insist they give the same final word.
        terms = (x[r] * w).reshape(len(r), -1, 32)
        blocks = terms.sum(2).astype(np.float32)
        serial = np.cumsum(terms, axis=2, dtype=np.float32)[:, :, -1]

        def finish(a):
            return words(np.cumsum(a, axis=1, dtype=np.float32)[:, -1] + np.float32(0))

        result = finish(blocks)
        if not np.array_equal(serial, blocks) and not np.array_equal(result, finish(serial)):
            raise ValueError("the two inner float32 orders disagree")
        if not np.array_equal(result, own[part]):
            raise ValueError("listed output differs from DeepSeek")
        d[r, j] = own[part]
    return d
