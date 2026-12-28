"""The calls of rules.py in Python, for the CPU prover."""
import numpy as np
from functions.exact import model as m
from functions.exact.format import *
from functions.exact.gadgets import GATE, SIGN, STORE, Entry, Sign
from functions.exact import format as f

RAW_BF16 = True
W_GRID = -48  # a pick's weight is a multiple of this power of two; toy.py and the checker refuse others
PAIR, PAIR_TOP = 2 * GRID, 2 * TOP + 15  # a sum of products of two bf16 numbers
LIMIT = 10  # DeepSeek's swiglu_limit


class Either(Sign):
    """A sum of either sign. "masked" says that it is negative. Zero isn't, so each sum has one setting."""

    fields = {"side": 1}

    def read(self, t):
        return dict(side=t.side, outer=1, masked=t.side)

    def code(self, S):
        return 0, int(S < 0)

    def numbers(self, key, n):
        return dict(outer=1, masked=n)

    def planes(self, key, n):
        return {"side": n}


f.KNOWN_SITES["split_either"] = Entry(Either(), PAIR, PAIR_TOP, 2)
f.KNOWN_SITES["split_gate"] = Entry(GATE, PAIR, PAIR_TOP, 2)
f.KNOWN_SITES["split_sums"] = Entry(SIGN, PAIR, PAIR_TOP, 2)
f.KNOWN_SITES["split_neuron"] = Entry(STORE, PAIR + SILU_GRID + W_GRID, PAIR_TOP + SILU_TOP + 2, 3)


def split_copy(args, bufs, c):
    bufs["out"][:] = bufs["in"]


def split_choice(args, bufs, c):
    s = m.floats(bufs["small"], 8)
    m.fill(bufs["choice"], (16 * s[:, 0] + s[:, 1]).astype(int))


def top():
    """silu(10) as the gate's own table has it, in units of 2^SILU_GRID."""
    return int(m.whole(m.put({"x": np.zeros((1, 4))}, "none", "split_gate", np.array([[LIMIT << -PAIR]], object)).values(), SILU_GRID)[0, 0])


def clamped(gate, up):
    """The three signs, and the two clamped factors. gate and up count 2^PAIR."""
    ten = LIMIT << -PAIR
    return (ten - gate, ten - up, ten + up), lambda silu: (np.where(gate > ten, top(), silu), np.maximum(-ten, np.minimum(ten, up)))


def split_neurons(args, bufs, c):
    x = m.floats(bufs["in"], c["width"])
    of = lambda key: m.routed_product(x, m.floats(bufs[key], c["width"], c["neurons"]), bufs["choice"], PAIR)
    gates = m.put(bufs, "gate_", "split_gate", gate := of("gate"))
    m.put(bufs, "gate_sums", "split_sums", gate)
    m.put(bufs, "up_sums", "split_sums", up := of("up"))
    signs, factors = clamped(gate, up)
    for i, S in enumerate(signs):
        m.put(bufs, f"sign{i}_", "split_either", S)
    silu, up = factors(m.whole(gates.values(), SILU_GRID).reshape(up.shape))
    w = m.whole(m.floats(bufs["small"], 8)[:, 2:5], W_GRID).sum(1).reshape(-1, 1)
    m.put(bufs, "", "split_neuron", silu * up * w)


def split_down(args, bufs, c):
    S = m.routed_product(m.floats(bufs["in"], c["neurons"]), m.floats(bufs["down"], c["neurons"], c["width"]), bufs["choice"], 2 * GRID)
    m.put(bufs, "", "long_stream", S)


def split_product(args, bufs, c):
    E = c["experts"]
    n = bufs["choice"].size
    x = m.floats(bufs["in"], bufs["in"].size // n)
    w = m.floats(bufs["weights"], x.shape[1], bufs["weights"].size // (E * x.shape[1]))
    S = m.routed_product(x, w, bufs["choice"], PAIR)
    if "g" in bufs:
        m.put(bufs, "raw", "sums", S, PAIR)
        grid = -39
        g = m.whole(m.floats(bufs["g"], S.shape[1]), grid)
        v = m.whole(m.floats(bufs["v"], S.shape[1]), PAIR)
        move = g * (S - v)
        if (move % (1 << -grid)).any():
            raise ValueError("shift off product grid")
        S = S + (move >> -grid)
    m.put(bufs, "", "stream", S)


def call(name, args, bufs, config):
    from split import model
    return getattr(model, name)(args, bufs, config) if hasattr(model, name) else m.call(name, args, bufs, config)
