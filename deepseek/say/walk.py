"""One text prefill. python3 walk.py prove|check MODEL CLAIMS OUTPUT 'prompt'
Use the local capture sources and release in both processes. Check every OUTPUT/layerNN
with split.bind and that layer's trusted pin before accepting the checker's argmax.
"""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ARMS"] = KERNELS = os.environ.get("KERNELS", "plain")  # theirs: DeepSeek's own GPU kernels outside the experts
START = REPLY = 0  # the reply is tokens[START : START + REPLY]: each must be the best choice after the text before it. What follows it is filler.
WATCH = None       # where.py looks at every layer
DRAFT = False  # say.py looks for the reply with DeepSeek's sums alone and writes nothing
# With theirs the experts add as DeepSeek does too. The proof still shows the exact sum rounded once. Where DeepSeek's float sum
# rounds to a neighbour of that, the claims list the place and DeepSeek's number, and the checker computes that one sum again itself,
# from one row of the released weights. The checker can't see a place that the prover leaves out.
os.environ.setdefault("MODEL", ".")  # capture's CLI defaults are unused
os.environ.setdefault("OUT", ".")
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "next/capture"), str(ROOT / "flashprove")]

import numpy as np
import torch
import capture as C
from split import model as exact
from split.layer import ROWS, q8, up
from split.toy import nearest

M = C.M
if C.ARMS != [KERNELS]:
    raise SystemExit(f"the kernels {KERNELS} did not start")
CONFIG = C.ME / "deepseek/config.json"


class Files(C.Files):
    def __init__(self, folder, prove):
        super().__init__(folder)
        self.prove, self.counts, self.selected = prove, {}, {}

    def find(self, name):
        if not self.prove and ".ffn.experts." in name:
            raise ValueError(f"checker requested {name}")
        # Header reads must not buffer the next tensor, which could be an expert.
        shard = self.map[name]
        if shard not in self.heads:
            f = open(self.folder / shard, "rb", buffering=0)
            n, = struct.unpack("<Q", f.read(8))
            self.heads[shard] = f, 8 + n, json.loads(f.read(n))
        self.name = name
        return super().find(name)

    def bytes(self, f, at, n):
        self.counts[self.name] = self.counts.get(self.name, 0) + n
        return super().bytes(f, at, n)

    def row(self, name, j):
        """One row of one expert's matrix, for a place where DeepSeek's sum rounds otherwise. The checker reads no other expert weight."""
        prove, self.prove = self.prove, True
        try:
            return super().rows(name, [int(j)])
        finally:
            self.prove = prove

    def rows(self, name, ids):
        self.selected[name] = ids
        return super().rows(name, ids)

    def report(self, out, paths):
        # Logical bytes including metadata and repeated table rows, excluding OS read-ahead.
        files = {str(p): p.stat().st_size for p in [self.folder / "model.safetensors.index.json", *paths]}
        for shard, (f, start, _) in self.heads.items():
            f.close()
            files[str(self.folder / shard)] = start
        for name, count in self.counts.items():
            files[str(self.folder / self.map[name])] += count
        info = dict(files=files, tensors=self.counts, selected_rows=self.selected, payload=self.read,
                    total=sum(files.values()), whole_files=sum(Path(p).stat().st_size for p in files))
        (out / "reads.json").write_text(json.dumps(info, indent=1) + "\n")
        print(f"{self.read} tensor bytes, {info['total']} bytes including metadata and claims", flush=True)


def product(x, packed, scale):
    """E4M3 activations times E2M1 weights. Use double only where every partial sum is exact."""
    if (scale.dtype != torch.float8_e8m0fnu or scale.shape != (packed.shape[0], x.shape[1] // 32)
            or packed.shape != (scale.shape[0], 16 * scale.shape[1])):
        raise ValueError("expected one E8M0 scale per 32 weights")
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite product input")
    x = x.to(packed.device)
    w = C.plain.unpack4(packed).double() * scale.double().repeat_interleave(32, -1)
    if not torch.isfinite(w.bfloat16()).all():
        raise ValueError("nonfinite expert weight")
    # frexp exponent e gives 2**(e-4) as a grid. Scale 2**p gives a weight grid 2**(p-1).
    # All products have magnitude < 2**(e+p+3). Bound even a sum of all absolute values.
    e = torch.frexp(x)[1]
    p = scale.view(torch.uint8).int() - 127
    lo = e.masked_fill(x == 0, 1024).amin() + p.amin(-1) - 5
    hi = e.masked_fill(x == 0, -1024).amax() + p.amax(-1) + 3 + (x.shape[1] - 1).bit_length()
    wide = (hi - lo > 53) | (lo < -126)
    result = up(x @ w.T)
    if wide.any():
        sums = exact.m.product(x.cpu().numpy(), w[wide].T.cpu().numpy(), exact.PAIR)
        rounded = np.vectorize(nearest, otypes=[float])(sums, exact.PAIR)
        result[:, wide] = torch.from_numpy(rounded).to(result)
    return result.cpu()


def unpacked(packed, scale):
    return C.plain.unpack4(packed).double() * scale.double().repeat_interleave(32, -1)


def as_deepseek(parts):
    """Sums of 32 products each, [K / 32, ...] in double, added in float32 in order and rounded to bf16 with ties to even."""
    total = torch.zeros(parts.shape[1:], dtype=torch.float32, device=parts.device)
    for part in parts:
        total += part.float()
    return total.bfloat16().cpu()


def float_product(x, packed, scale):
    x, w = x.to(packed.device), unpacked(packed, scale)
    return as_deepseek(torch.bmm(x.unflatten(1, (-1, 32)).transpose(0, 1), w.unflatten(1, (-1, 32)).permute(1, 2, 0)))


def claimed(path, own, widths, rows):
    with np.load(path, allow_pickle=False) as z:
        lists = {f"{name}_{x}" for name in widths for x in ("at", "own")} | {"h"} if KERNELS == "theirs" else set()
        if sorted(z.files) != sorted(own.keys() | widths.keys() | lists):
            raise ValueError(f"{path}: wrong claim fields")
        outputs = {}
        for name in lists - {"h"}:  # h is only for the prover's next step
            outputs[name] = a = z[name]
            if a.ndim != 1 or a.dtype != (np.int64 if name.endswith("_at") else np.uint16):
                raise ValueError(f"{path}: wrong shape or type for {name}")
        for name in own.keys() | widths.keys():
            a = z[name]
            shape, dtype = ((rows, widths[name]), np.uint16) if name in widths else (own[name].shape, own[name].dtype)
            if a.shape != shape or a.dtype != dtype:
                raise ValueError(f"{path}: wrong shape or type for {name}")
            if name in own:
                if a.tobytes() != own[name].tobytes():
                    raise ValueError(f"{path}: different {name}")
            else:
                if ((a & 0x7f80) == 0x7f80).any() or (a == 0x8000).any():
                    raise ValueError(f"{path}: nonfinite or negative zero in {name}")
                outputs[name] = torch.from_numpy(a.copy()).view(torch.bfloat16)
        return outputs


def routed(ffn, x, args, files, layer, claims, out):
    shape = x.shape
    x = x.flatten(0, 1)
    weights, picks = ffn.gate(x)
    own = dict(n=C.numpy(x), picks=C.numpy(picks.int()), weights=C.numpy(weights))
    row, slot = np.nonzero(own["picks"] >= 0)
    ids = own["picks"][row, slot]
    if not 0 < len(ids) <= ROWS or np.any(ids >= args.n_routed_experts) or np.any(own["picks"] < -1):
        raise ValueError("bad expert number or row count")
    if not torch.isfinite(x).all() or not np.isfinite(own["weights"]).all():
        raise ValueError("nonfinite router input or weight")
    groups = [(int(e), np.flatnonzero(ids == e)) for e in np.unique(ids)]
    path = claims / f"layer{layer:02}.npz"
    widths = dict(gate=args.moe_inter_dim, up=args.moe_inter_dim, y=args.dim)
    outputs = {} if files.prove else claimed(path, own, widths, len(ids))

    def corrected(name, matrix, inputs):
        """DeepSeek's own numbers: the proved ones, but for the listed places, each of which is computed again."""
        value, at, theirs = outputs[name], outputs[name + "_at"], outputs[name + "_own"]
        if len(at) != len(theirs) or len(at) and (at[0] < 0 or at[-1] >= value.numel() or (np.diff(at) <= 0).any()):
            raise ValueError(f"{path}: bad list of places for {name}")
        if not len(at):
            return value
        theirs = torch.from_numpy(theirs.copy()).view(torch.bfloat16)
        if not files.prove:
            r, c = np.divmod(at, widths[name])
            w = torch.cat([unpacked(*(files.row(f"layers.{layer}.ffn.experts.{ids[i]}.{matrix}.{k}", j).cpu() for k in ("weight", "scale"))) for i, j in zip(r, c)])
            if not torch.equal(as_deepseek((inputs[r] * w).unflatten(1, (-1, 32)).sum(2).T), theirs):
                raise ValueError(f"{path}: a listed {name} is not DeepSeek's sum")
        value = value.clone()
        value.view(-1)[torch.from_numpy(at)] = theirs
        return value

    def projection(name, matrix, inputs):
        if files.prove:
            own_way = torch.empty(len(ids), widths[name], dtype=torch.bfloat16, device="cpu")
            a = torch.empty(len(ids), widths[name], dtype=torch.bfloat16, device="cpu")
            for expert, at in groups:
                base = f"layers.{layer}.ffn.experts.{expert}.{matrix}."
                packed, scale = files(base + "weight"), files(base + "scale")
                if not DRAFT:
                    a[at] = product(inputs[at], packed, scale)
                if KERNELS == "theirs":
                    own_way[at] = float_product(inputs[at], packed, scale)
            if DRAFT:
                outputs[name] = own_way
                return own_way
            if not torch.isfinite(a).all():
                raise ValueError(f"nonfinite {name}")
            outputs[name] = a
            if KERNELS == "theirs":
                at = np.flatnonzero((own_way != a).numpy())
                outputs[name + "_at"], outputs[name + "_own"] = at.astype(np.int64), C.numpy(own_way.view(-1)[torch.from_numpy(at)])
        return corrected(name, matrix, inputs) if KERNELS == "theirs" else outputs[name]

    # Keep q8 and the curve on the CPU, as in split.check_layer.
    n = q8(x.cpu()[row])
    gate = projection("gate", "w1", n)
    u = projection("up", "w3", n)
    limit = args.swiglu_limit
    w = weights.cpu()[row, slot, None].double()
    if KERNELS == "theirs":  # the makers' own line, on the card
        g, v = gate.to(C.DEV).float().clamp(max=limit), u.to(C.DEV).float().clamp(-limit, limit)
        h = q8((w.float().to(C.DEV) * (torch.nn.functional.silu(g) * v)).bfloat16().cpu())
    else:
        h = q8((w * torch.nn.functional.silu(gate.double().clamp(max=limit))
                * u.double().clamp(-limit, limit)).float().bfloat16())
    y = projection("y", "w2", h)
    small = torch.zeros(len(ids), 8, device="cpu", dtype=torch.bfloat16)
    small[:, 0], small[:, 1] = torch.from_numpy(ids // 16), torch.from_numpy(ids % 16)
    dest = out / path.stem / "public0"
    dest.mkdir(parents=True, exist_ok=DRAFT)
    fill = np.arange(ROWS) % len(ids)
    if not DRAFT:
        for name, value in dict(n=n, h=h, small=small, **{k: outputs[k] for k in widths}).items():
            if not torch.isfinite(value).all() or not torch.equal(value.bfloat16().double(), value.double()):
                raise ValueError(f"{name} does not fit bf16")
            C.numpy(value.bfloat16())[fill].tofile(dest / name)
        if files.prove:
            more = {"h": C.numpy(h.bfloat16())} if KERNELS == "theirs" else {}
            np.savez(path, **own, **more, **{k: v if isinstance(v, np.ndarray) else C.numpy(v) for k, v in outputs.items()})

    total = torch.zeros_like(x, dtype=torch.float32)
    y = y.to(x.device)
    for _, at in groups:  # makers' expert-number order, one contribution per token per expert
        total[row[at]] += y[at]
    return (total + ffn.shared_experts(x)).to(x.dtype).view(shape)


def walk(prove, model, claims, out, args, tok, tokens, metadata=()):
    if not 0 < len(tokens) <= args.max_seq_len or len(tokens) * args.n_activated_experts > ROWS:
        raise ValueError("prompt exceeds the layer frame or is empty")
    out.mkdir(parents=True)
    if prove:
        claims.mkdir(parents=True)
    files, layout = Files(model, prove), M.EngramLayout.from_args(args)
    M.shared_attn = M.SharedAttentionRuntime()
    ids = torch.tensor([tokens], dtype=torch.long, device=C.DEV)
    hashes = M.NgramHashState(args, layout, tok).to(C.DEV)(ids, 0) if layout else None
    h = files.rows("embed.weight", tokens).bfloat16()[None, :, None, :].repeat(1, 1, args.hc_mult, 1)
    pre = M.make_identity_pre_mix(h, args.hc_mult)
    for i in range(args.n_layers):
        block = C.layer_of(i, args, layout, files)
        C.clear(block)
        block.ffn.forward = lambda x, mask=None: routed(block.ffn, x, args, files, i, claims, out)
        if block.engram is not None:
            h = block.engram(h, hashes[:, :, block.engram.layer_hash_index, :])
        if WATCH is not None:
            WATCH(i, block)
        h, pre = block(h, 0, pre, None)
        if not DRAFT:
            C.numpy(h).tofile(out / f"layer{i:02}/streams")
            C.numpy(pre).tofile(out / f"layer{i:02}/mix")
        print(f"layer {i:02}  {files.read:,} tensor bytes so far", flush=True)
    norm = M.RMSNorm(args.dim, args.norm_eps)
    norm.weight = torch.nn.Parameter(files("norm.weight"), requires_grad=False)
    ends, head = norm(block.hc_pre(h, pre))[0].float(), files("head.weight").float()
    scores = torch.stack([torch.nn.functional.linear(ends[p], head) for p in range(START - 1, START + REPLY)])
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite logits")
    choices = scores.argmax(-1)
    if choices[:-1].tolist() != list(tokens[START : START + REPLY]):
        raise ValueError(f"the reply isn't the model's own: {choices[:-1].tolist()} against {list(tokens[START : START + REPLY])}")
    paths = [] if prove else [claims / f"layer{i:02}.npz" for i in range(args.n_layers)]
    if DRAFT:
        return scores
    files.report(out, [*metadata, *paths])
    np.save(out / "tokens.npy", C.numpy(ids))
    np.save(out / "scores.npy", C.numpy(scores))
    return int(choices[-1])


def deterministic(threads=1):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)  # the two walks are compared anyway
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    from transformers import PreTrainedTokenizerFast
    mode, release, claims, output, prompt = sys.argv[1:]
    if mode not in ("prove", "check"):
        raise SystemExit("use prove or check")
    deterministic()
    model = Path(release)
    tokenizer = model / "tokenizer.json"
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer))
    args = M.ModelArgs(**json.loads(CONFIG.read_text()))
    args.max_batch_size, args.max_seq_len = 1, 128
    tokens = tok.encode(f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>", add_special_tokens=False)
    reply, length = json.loads(os.environ.get("SAID", "[]")), int(os.environ.get("LENGTH", 0))
    START, REPLY, asked = len(tokens), len(reply), list(tokens)
    stop = tok.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
    if stop is None or stop in reply:
        raise SystemExit("no end token, or one inside the reply")
    tokens += reply
    if length and len(tokens) > length:
        raise SystemExit("the text is longer than the run")
    # The best choice can depend on how many tokens are read at once, so the whole text always has the same length.
    tokens += [stop] * (length - len(tokens))
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name() if C.DEV == "cuda" else C.DEV)
    token = walk(mode == "prove", model, Path(claims), Path(output), args, tok, tokens, (CONFIG, tokenizer))
    print(mode, "reply", repr(tok.decode(reply)), "then token", token, repr(tok.decode([token])), "(proof checks pending)")
    # The answer belongs to this request and these claims, and it is whole only if the model's own next choice is to stop.
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    answer = dict(prompt=prompt, asked=asked, reply=reply, text=tok.decode(reply), next=token, ended=token == stop, length=len(tokens),
                  release=sha(model / "model.safetensors.index.json"), claims=[sha(Path(claims) / f"layer{i:02}.npz") for i in range(args.n_layers)])
    (Path(output) / "answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1) + "\n")
    if mode == "check":
        if not answer["ended"]:
            raise SystemExit(f"REFUSED: the answer is cut off. After {answer['text']!r} the model goes on with {tok.decode([token])!r}")
        print("WHOLE ANSWER: every token is the model's own choice, and then it stops")
