"""DeepSeek's six GPU kernels (deepseek/kernel.py) in plain PyTorch, in the same order of operations. For any device."""
import math
import torch

FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
ROUND = True  # False leaves out every rounding of values ("noround")


def up2(x):
    """The least power of two at or above x."""
    m, e = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), e - (m == 0.5).int())


def fp4(x):
    a = x.abs()
    return torch.copysign(torch.where(a < 2, torch.round(a * 2) / 2, torch.where(a < 4, torch.round(a), torch.round(a / 2) * 2)), x)


def quantize8(x, block):
    x = x.float().unflatten(-1, (-1, block))
    s = up2(x.abs().amax(-1).clamp_min(1e-4) * (1 / 448))
    return (x / s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn), s


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    assert scale_fmt is not None
    if not ROUND:
        return x if inplace else (x.float(), None)
    q, s = quantize8(x, block_size)
    return x.copy_((q.float() * s[..., None]).flatten(-2)) if inplace else (q.flatten(-2), s.to(scale_dtype))


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace
    if not ROUND:
        return x
    v = x.float().unflatten(-1, (-1, block_size))
    top = v.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        s = (top.clamp_min(6 * 2**-9) / 6).to(torch.float8_e4m3fn).float()
    else:
        s = up2(top.clamp_min(6 * 2**-126) * (1 / 6))
    return x.copy_((fp4((v / s[..., None]).clamp(-6, 6)) * s[..., None]).flatten(-2))


def gemm(a, a_s, b, b_s):
    """a [M, K], b [N, K] float32 without scales, b_s [N, K / 32]. Scaled sums of 32, added up in float32 in order."""
    M, K, N = a.shape[0], a.shape[1], b.shape[0]
    out = torch.zeros(M, N, dtype=torch.float32, device=a.device)
    for k in range(K // 32):
        part = a[:, 32 * k : 32 * k + 32] @ b[:, 32 * k : 32 * k + 32].T
        out += (part if a_s is None else part * a_s[:, k, None]) * b_s[None, :, k]
    return out.to(torch.bfloat16)


def unpack4(b):
    b = b.view(torch.uint8).long()
    return FP4.to(b.device)[torch.stack([b & 15, b >> 4], -1)].flatten(-2)


def run(a, a_s, b, b_s):
    K = a.shape[-1]
    return gemm(a.reshape(-1, K).float(), None if a_s is None else a_s.reshape(-1, K // 32).float(), b, b_s).view(*a.shape[:-1], -1)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=None, block_size=32):
    return run(a, a_s, b.float(), b_s.float().repeat_interleave(32, 0)[: b.shape[0]])


def fp4_gemm(a, a_s, b, b_s, scale_dtype=None, act_block_size=32):
    return run(a, a_s, unpack4(b), b_s.float())


def sparse_attn(q, kv, sink, idxs, scale):
    b, m, h, d = q.shape
    assert b == 1
    out, total = torch.zeros(m, h, d, device=q.device), torch.zeros(m, h, device=q.device)
    top = torch.full((m, h), -1e30, device=q.device)
    for t in range(0, idxs.shape[-1], 64):
        i = idxs[0, :, t : t + 64].long()
        k = torch.where((i >= 0)[..., None], kv[0].float()[i.clamp_min(0)], 0)
        s = (q[0].float() @ k.transpose(1, 2)) * scale
        s = s.masked_fill((i < 0)[:, None], -torch.inf)
        new = torch.maximum(top, s.amax(-1))
        keep, p = torch.exp(top - new), torch.exp(s - new[..., None])
        total, out, top = total * keep + p.sum(-1), out * keep[..., None] + p.to(torch.bfloat16).float() @ k, new
    total = total + torch.exp(sink[None, :h] - top)
    return (out / total[..., None]).to(q.dtype)[None]


def hc_split_sinkhorn(mixes, scale, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    x = mixes.float()
    pre = torch.sigmoid(x[..., :hc_mult] * scale[0] + base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(x[..., hc_mult : 2 * hc_mult] * scale[1] + base[hc_mult : 2 * hc_mult])
    c = (x[..., 2 * hc_mult :] * scale[2] + base[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult))
    c = torch.exp(c - c.amax(-1, keepdim=True))
    c = c / c.sum(-1, keepdim=True) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return pre, post, c


def exact_expert(n, w1, w2, w3, weight, inner, limit, early=False):
    """The function of ../split/rules.py: sums in float64, rounded once. w are (codes [N, K], scales [N, K / 32]).
    inner also rounds h to FP8, as DeepSeek does. early also rounds gate and up to bf16 ahead of the curve, as DeepSeek does. n is the token's input before its rounding."""
    def times(x, w):
        return x.double() @ (unpack4(w[0]).double() * w[1].double().repeat_interleave(32, -1)).T
    def held(x):
        q, s = quantize8(x, 32)
        return (q.double() * s[..., None].double()).flatten(-2)
    n = held(n) if ROUND else n
    gate, up = times(n, w1), times(n, w3)
    if early:
        gate, up = (x.float().to(torch.bfloat16).double() for x in (gate, up))
    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    h = (weight.double() * torch.nn.functional.silu(gate) * up).float().to(torch.bfloat16)
    return times(held(h) if inner and ROUND else h, w2).float().to(torch.bfloat16)
