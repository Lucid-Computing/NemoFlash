"""python3 -m split.layer FOLDER MODEL layerNN.npz [false]: one whole expert layer of DeepSeek-V4.1-Flash-1214, all 384 experts, on the
inputs that the real model gave it (capture/). Writes the weights (27 GB), the public values and the programs, at FlashProve's real
security parameters, for one card. The mark of a toy stays on the program, because only toys may take the test keys, which hide nothing.
"false" changes one output."""
import json, struct, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROWS, E, D, N = 256, 384, 5120, 2304
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])


def pairs():
    # Each finite E2M1 * E8M0 fits bf16 exactly unless it overflows. Low nibble comes first.
    byte = np.arange(256)
    with np.errstate(over="ignore"):
        word = np.ldexp(FP4, (byte - 127)[:, None]).astype("<f4").view("<u4") >> 16
    word[255] = 0x7f80
    return (word[:, byte & 15] | word[:, byte >> 4] << 16).ravel()


PAIRS = pairs()


def floats(a):
    return (a.astype("<u4") << 16).view("<f4").astype(np.float64)


def up(v):
    """FlashProve's nearest bf16 number to an exact float64: ties go up."""
    import torch
    unit = torch.ldexp(torch.ones_like(v), torch.frexp(v)[1] - 8)
    return (torch.floor(v / unit + .5) * unit).to(torch.bfloat16)


def q8(v):
    """DeepSeek's FP8 rounding of values, 32 at a time (deepseek/kernel.py, act_quant), as float64."""
    import torch
    v = v.float().unflatten(-1, (-1, 32))
    m, e = torch.frexp(v.abs().amax(-1).clamp_min(1e-4) * (1 / 448))
    s = torch.ldexp(torch.ones_like(m), e - (m == .5).int())[..., None]
    return ((v / s).clamp(-448, 448).to(torch.float8_e4m3fn).double() * s.double()).flatten(-2)


class Release:
    def __init__(self, folder):
        self.folder, self.map, self.heads = Path(folder), json.loads(Path(folder, "model.safetensors.index.json").read_text())["weight_map"], {}

    def read(self, name, mapped=False):
        shard = self.map[name]
        if shard not in self.heads:
            with open(self.folder / shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.heads[shard] = 8 + n, json.loads(f.read(n))
        start, head = self.heads[shard]
        a, b = head[name]["data_offsets"]
        if mapped:
            return np.memmap(self.folder / shard, "u1", mode="r", offset=start + a, shape=b - a), head[name]["shape"]
        with open(self.folder / shard, "rb") as f:
            f.seek(start + a)
            return np.fromfile(f, np.uint8, b - a), head[name]["shape"]

    def packed_rows(self, layer, e, w, rows):
        name = f"layers.{layer}.ffn.experts.{e}.{w}."
        read = self.read if rows is None else lambda key: self.read(key, mapped=True)
        (x, (n, half)), (s, _) = read(name + "weight"), read(name + "scale")
        if (2 * half, n) != ((N, D) if w == "w2" else (D, N)) or x.size != n * half or s.size * 16 != x.size:
            raise ValueError(f"{name} has wrong dimensions")
        if rows is not None:
            x, s = x.reshape(n, half)[rows], s.reshape(n, -1)[rows].ravel()
        return x.reshape(-1, half), s

    def words(self, layer, e, w, rows=None):
        """Little-endian bf16, (inputs, outputs)."""
        x, s = self.packed_rows(layer, e, w, rows)
        n, half = x.shape
        a = PAIRS[(s.astype("<u2")[:, None] << 8) + x.reshape(-1, 16)].view("<u2").reshape(n, 2 * half)
        if s.max() >= 253 and ((a & 0x7f80) == 0x7f80).any():
            raise ValueError(f"layer {layer} expert {e} {w} has a nonfinite scale or bf16 overflow")
        b = np.empty((2 * half, n), "<u2")
        for j in range(0, n, 64):
            b[:, j:j+64] = a[j:j+64].T
        return b

    def matrix(self, layer, e, w):
        return floats(self.words(layer, e, w))

    def write(self, folder, layer, use=None):
        """Expand the public release once, optionally evaluating a request as each expert passes."""
        dest = Path(folder) / "experts0"
        dest.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(3) as pool, (dest / "gate").open("wb") as fg, (dest / "up").open("wb") as fu, (dest / "down").open("wb") as fd:
            for i in range(E):
                mats = list(pool.map(lambda k: self.words(layer, i, k), ("w1", "w2", "w3")))
                for f, a in zip((fg, fd, fu), mats):
                    a.tofile(f)
                if use is not None:
                    use(i, *map(floats, mats))


if __name__ == "__main__":
    import torch
    from split.gpu_plan import layer_plan
    bits = lambda x: x.to(torch.bfloat16).contiguous().view(torch.int16).numpy()
    bf = lambda a: torch.from_numpy(a.astype(np.int32)).to(torch.uint16).view(torch.bfloat16)

    folder, model, record = Path(sys.argv[1]), Release(sys.argv[2]), Path(sys.argv[3])
    layer, z = int(record.stem.removeprefix("layer")), np.load(record)
    row, pick = np.nonzero(z["picks"] >= 0)
    e = z["picks"][row, pick]
    if not 0 < len(e) <= ROWS or np.any(e >= E):
        raise ValueError("the layer must fit the frame and name valid experts")
    n, w = q8(bf(z["n"])[row]), torch.from_numpy(z["weights"][row, pick]).view(-1, 1).double()
    out = {k: torch.zeros(len(e), s, dtype=torch.bfloat16) for k, s in dict(gate=N, up=N, y=D).items()}
    h = torch.zeros(len(e), N, dtype=torch.float64)

    def products(i, w1, w2, w3):
        at = np.nonzero(e == i)[0]
        if len(at):
            w1, w2, w3 = map(torch.from_numpy, (w1, w2, w3))
            g, u = up(n[at] @ w1), up(n[at] @ w3)
            h[at] = q8((w[at] * torch.nn.functional.silu(g.double().clamp(max=10)) * u.double().clamp(-10, 10)).float().to(torch.bfloat16))
            out["gate"][at], out["up"][at], out["y"][at] = g, u, up(h[at] @ w2)

    model.write(folder, layer, products)
    (folder / "public0").mkdir(parents=True, exist_ok=True)
    off = int((out["y"] != bf(z["each"][row, pick])).sum())
    print(f"layer {layer}: {len(e)} uses of {len(set(e.tolist()))} experts, all that the request made; {off} of {out['y'].numel()} outputs differ from DeepSeek's own GPU code", flush=True)
    fill = torch.arange(ROWS) % len(e)  # further rows repeat the first ones
    small = torch.zeros(ROWS, 8)
    small[:, 0], small[:, 1] = torch.from_numpy(e // 16)[fill], torch.from_numpy(e % 16)[fill]
    for k, x in dict(n=n, h=h, **out).items():
        assert torch.equal(x.to(torch.bfloat16).double(), x.double()), k
        values = x[fill]
        if k == "y" and "false" in sys.argv:
            values[0, 5] = 0. if values[0, 5] else 1.
        bits(values).tofile(folder / f"public0/{k}")
    bits(small).tofile(folder / "public0/small")
    layer_plan(folder)
