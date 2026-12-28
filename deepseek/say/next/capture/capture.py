"""One GPU, a few short prompts, one next token each: DeepSeek-V4.1-Flash-1214 by the makers' own code (deepseek/, MIT), one layer in memory
at a time. Only the experts that a token picks are read. All arms go through each layer together, so each expert is read once.
    theirs   the makers' code and GPU kernels
    plain    the makers' code, kernels in plain PyTorch (plain.py): the program that a checker would run
    ours     as plain, but the picked experts by the function that FlashProve is to prove, with the inner FP8 rounding
    short    as ours, without the inner FP8 rounding: is that rounding worth proving?
    noround  as plain, without any rounding of values
MODEL is the released folder, OUT a new folder (under 250 MB). Nothing else is written."""
import importlib, json, os, struct, sys, time, types
from pathlib import Path
import numpy as np
import torch

ME = Path(__file__).resolve().parent
sys.path[:0] = [str(ME), str(ME / "deepseek")]
import plain

MODEL, OUT, DEV = Path(os.environ["MODEL"]), Path(os.environ["OUT"]), os.environ.get("DEVICE", "cuda")
ARMS = os.environ.get("ARMS", "theirs plain ours short noround").split()
KERNELS = "act_quant fp4_act_quant fp4_gemm fp8_gemm hc_split_sinkhorn sparse_attn".split()
try:
    if "theirs" not in ARMS:
        raise ImportError("not asked for")
    kernel = importlib.import_module("kernel")
except Exception as e:  # tilelang is missing or doesn't start: the other arms still tell most
    print(f"arm theirs left out: {e!r}"[:300], flush=True)
    ARMS = [a for a in ARMS if a != "theirs"]
    sys.modules["kernel"] = kernel = types.ModuleType("kernel")
    for name in KERNELS:
        setattr(kernel, name, getattr(plain, name))
import model as M

torch.set_default_dtype(torch.bfloat16)
torch.set_default_device(DEV)  # the makers' code names no device and counts on this (deepseek/model.py, its last lines)
torch.set_grad_enabled(False)
PROMPTS = json.loads(os.environ.get("PROMPTS", "null")) or [
    "What is 2 + 2? Reply with just the digit.", "Name the capital of Sweden in one word.",
    "Write a haiku about snow.", "def fib(n):\n    # finish this function"]
TYPES = {"F8_E4M3": (torch.float8_e4m3fn, 1), "F8_E8M0": (torch.float8_e8m0fnu, 1), "I8": (torch.int8, 1), "U8": (torch.uint8, 1),
         "BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4)}


class Files:
    """Tensors, or some rows of one, straight from the safetensors files."""
    def __init__(s, folder):
        s.folder, s.map, s.heads, s.read = folder, json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"], {}, 0
    def find(s, name):
        shard = s.map[name]
        if shard not in s.heads:
            f = open(s.folder / shard, "rb"); n = struct.unpack("<Q", f.read(8))[0]
            s.heads[shard] = f, 8 + n, json.loads(f.read(n))
        f, start, head = s.heads[shard]
        return f, start + head[name]["data_offsets"][0], *TYPES[head[name]["dtype"]], head[name]["shape"]
    def bytes(s, f, at, n):
        out = bytearray(n); view = memoryview(out); done = 0
        while done < n:
            got = os.preadv(f.fileno(), [view[done:]], at + done)
            assert got, "the file ends early"
            done += got
        s.read += n
        return out
    def __call__(s, name):
        f, at, kind, size, shape = s.find(name)
        return torch.frombuffer(s.bytes(f, at, size * int(np.prod(shape))), dtype=torch.uint8).view(kind).view(shape).to(DEV)
    def rows(s, name, ids):
        f, at, kind, size, (_, width) = s.find(name)
        raw = b"".join(bytes(s.bytes(f, at + int(i) * width * size, width * size)) for i in ids)
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(kind).view(len(ids), width).to(DEV)


class Rows(torch.nn.Module):
    """ParallelEngramEmbedding that reads just the rows it is asked for."""
    def __init__(s, files, name):
        super().__init__(); s.files, s.name = files, name
    def forward(s, ids):
        flat = ids.flatten().tolist()
        x, k = s.files.rows(s.name + ".weight", flat).float(), s.files.rows(s.name + ".scale", flat).float()
        return (x.unflatten(-1, (-1, 32)) * k[..., None]).flatten(-2).to(torch.bfloat16).view(*ids.shape, -1)


def fill(module, files, prefix):
    """The released tensors in a module's parameters, as convert.py and load_model would put them."""
    for name, sub in module.named_modules():
        own = dict(sub.named_parameters(recurse=False))
        for key, p in own.items():
            full = ".".join(x for x in (prefix, name, key) if x)
            if key == "scale":
                continue
            if full not in files.map and key == "bias_vl":
                continue
            t, scale = files(full), files(full.removesuffix("weight") + "scale") if full.removesuffix("weight") + "scale" in files.map else None
            if name.endswith("wo_a") and scale is not None:
                a, b = t.shape[0] // scale.shape[0], t.shape[1] // scale.shape[1]
                t, scale = (t.float() * scale.float().repeat_interleave(a, 0).repeat_interleave(b, 1)).to(torch.bfloat16), None
            if t.dtype != p.dtype:
                assert {t.dtype, p.dtype} <= {torch.bfloat16, torch.float32}, (full, t.dtype, p.dtype)
                t = t.to(p.dtype)
            assert t.shape == p.shape, (full, t.shape, p.shape)
            t = t.contiguous()
            setattr(sub, key, torch.nn.Parameter(t, requires_grad=False))
            if scale is not None:
                sub.scale = torch.nn.Parameter(scale.contiguous(), requires_grad=False)
                getattr(sub, key).scale = sub.scale


def use(arm):
    """The arm's kernels, also inside the makers' module."""
    plain.ROUND = arm != "noround"
    source = kernel if arm == "theirs" else plain
    for name in KERNELS:
        setattr(M, name, getattr(source, name))


class Experts:
    """Stands for MoE.forward. The same steps, but an expert is read when a token first picks it."""
    def __init__(s, files, layer, args):
        s.files, s.layer, s.args, s.held = files, layer, args, {}
    def weights(s, e):
        if e not in s.held:
            at = f"layers.{s.layer}.ffn.experts.{e}."
            s.held[e] = {w: (files_fp4(s.files(f"{at}{w}.weight")), s.files(f"{at}{w}.scale")) for w in ("w1", "w2", "w3")}
        return s.held[e]
    def one(s, arm, e, x, w):
        W = s.weights(e)
        if arm in ("ours", "short"):
            return plain.exact_expert(x, W["w1"], W["w2"], W["w3"], w, arm == "ours", s.args.swiglu_limit)
        def line(x, w):
            q, k = M.act_quant(x.contiguous(), 32, "ue8m0", torch.float8_e8m0fnu)
            return M.fp4_gemm(q, k, w[0], w[1], torch.float8_e8m0fnu, act_block_size=32)
        lim = s.args.swiglu_limit
        gate, up = line(x, W["w1"]).float().clamp(max=lim), line(x, W["w3"]).float().clamp(-lim, lim)
        return line((w * (torch.nn.functional.silu(gate) * up)).to(x.dtype), W["w2"])
    def __call__(s, ffn, arm, x, keep=None):
        shape, x = x.shape, x.view(-1, x.shape[-1])
        weights, picks = ffn.gate(x, None)
        y, each = torch.zeros_like(x, dtype=torch.float32), torch.zeros(*picks.shape, x.shape[-1], dtype=torch.bfloat16, device=x.device)
        for e in sorted(set(picks.flatten().tolist())):
            row, top = torch.where(picks == e)
            out = s.one(arm, e, x[row], weights[row, top, None])
            y[row] += out; each[row, top] = out
        out = (y + ffn.shared_experts(x)).to(x.dtype)
        if keep is not None:
            keep.update(n=x, picks=picks.int(), weights=weights, each=each, out=out)
        return out.view(shape), picks


def files_fp4(t):
    return t if t.dtype == torch.float4_e2m1fn_x2 else t.view(torch.float4_e2m1fn_x2)


def layer_of(i, args, layout, files):
    """One of the makers' blocks with its weights, but without experts and memory table."""
    with torch.device("meta"):
        block = M.Block(i, args, layout)
    block.ffn.experts = None
    if block.engram is not None:
        block.engram.embed = Rows(files, f"layers.{i}.engram.embed")
    M.precompute_freqs_cis.cache_clear()
    a = block.attn
    for m in block.modules():
        for key, b in list(m._buffers.items()):
            m._buffers[key] = None if b is None else torch.zeros(b.shape, dtype=b.dtype, device=DEV)
    long, theta = (args.original_seq_len, args.compress_rope_theta) if a.compress_ratio else (0, args.rope_theta)
    a._buffers["freqs_cis"] = M.precompute_freqs_cis(a.rope_head_dim, args.max_seq_len, long, theta, args.rope_factor, args.beta_fast, args.beta_slow).to(DEV)
    fill(block, files, f"layers.{i}")
    return block


def clear(block):
    for m in block.modules():
        for key, b in m._buffers.items():
            if b is not None and key != "freqs_cis":
                b.fill_(-torch.inf if key == "score_state" else 0)


def numpy(t):
    t = t.detach().cpu()
    return t.contiguous().view(torch.uint16).numpy() if t.dtype == torch.bfloat16 else t.numpy()


def main(args, tokens, tokenizer=None, save=0):
    files, layout, t0 = Files(MODEL), M.EngramLayout.from_args(args), time.time()
    hashes = M.NgramHashState(args, layout, tokenizer).to(DEV) if layout else None
    embed, S = files("embed.weight"), []
    for p, ids in enumerate(tokens):
        ids = torch.tensor([ids], device=DEV)
        h = embed[ids].to(torch.bfloat16).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        for arm in ARMS:
            S.append(types.SimpleNamespace(p=p, arm=arm, h=h.clone(), pre=M.make_identity_pre_mix(h, args.hc_mult), shared=M.SharedAttentionRuntime(),
                                           hash=hashes(ids, 0) if hashes else None, picks=[]))
    del embed
    for i in range(args.n_layers):
        block, experts = layer_of(i, args, layout, files), Experts(files, i, args)
        for s in S:
            use(s.arm); clear(block); M.shared_attn = s.shared
            keep = {} if s.p == save and s.arm == ARMS[0] else None
            def forward(x, mask=None):
                out, picks = experts(block.ffn, s.arm, x, keep); s.picks.append(picks); return out
            block.ffn.forward = forward
            if block.engram is not None:
                s.h = block.engram(s.h, s.hash[:, :, block.engram.layer_hash_index, :])
            s.h, s.pre = block(s.h, 0, s.pre, None)
            for key in ("compress_kv", "index_k"):  # the next arm uses the same buffers
                if getattr(s.shared, key) is not None and i in args.kv_source_layers:
                    setattr(s.shared, key, getattr(s.shared, key).clone())
            if keep is not None and OUT:
                np.savez(OUT / f"layer{i:02}.npz", **{k: numpy(v) for k, v in keep.items()})
        print(f"layer {i}: {len(experts.held)} experts read, {files.read / 1e9:.1f} GB so far, {time.time() - t0:.0f} s", flush=True)
        last = block; del experts
    head, norm = files("head.weight").float(), M.RMSNorm(args.dim, args.norm_eps)
    norm.weight = torch.nn.Parameter(files("norm.weight"), requires_grad=False)
    logits = {(s.p, s.arm): torch.nn.functional.linear(norm(last.hc_pre(s.h, s.pre))[0, -1].float(), head) for s in S}
    return logits, {(s.p, s.arm): torch.stack(s.picks) for s in S}


def report(logits, picks, say=str):
    first, rows = ARMS[0], []
    for p in sorted({p for p, _ in logits}):
        a = logits[p, first]; la = a.log_softmax(-1)
        for arm in ARMS:
            b = logits[p, arm]; lb = b.log_softmax(-1); x, y = picks[p, first].sort(-1).values, picks[p, arm].sort(-1).values
            rows.append(dict(prompt=p, arm=arm, token=int(b.argmax()), text=say(int(b.argmax())), chance=round(float(lb.max().exp()), 6),
                             largest_probability_gap=float((la.exp() - lb.exp()).abs().max()), kl=float((la.exp() * (la - lb)).sum()),
                             token_layers_with_other_picks=int((x != y).any(-1).sum()), of=int(x.shape[0] * x.shape[1]), compared_with=first))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True)
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(MODEL / "tokenizer.json"))
    args = M.ModelArgs(**json.loads((ME / "deepseek/config.json").read_text())); args.max_batch_size, args.max_seq_len = 1, 128
    ids = [tok.encode(f"<｜begin▁of▁sentence｜><｜User｜>{p}<｜Assistant｜></think>", add_special_tokens=False) for p in PROMPTS]
    assert max(map(len, ids)) <= 128
    logits, picks = main(args, ids, tok)
    np.savez(OUT / "logits.npz", **{f"p{p}_{a}": x.cpu().numpy() for (p, a), x in logits.items()})
    np.savez(OUT / "picks.npz", **{f"p{p}_{a}": x.cpu().numpy().astype(np.int16) for (p, a), x in picks.items()})
    rows = report(logits, picks, lambda t: tok.decode([t]))
    (OUT / "report.json").write_text(json.dumps(dict(prompts=PROMPTS, tokens=ids, arms=ARMS, torch=torch.__version__, rows=rows), ensure_ascii=False, indent=1))
    print("CAPTURE DONE", rows[0]["text"], flush=True)
