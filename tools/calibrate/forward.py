"""RFC 0008 §3: the float32 layer-major reference forward, with hooks at every §1 quantity.

STATUS: RUN ON CPU AT TOY SIZE (2026-12-21). `python3 -m tools.calibrate parity` (parity.py) runs
this Driver against transformers 5.19.0's NemotronHForCausalLM on a tiny random model of Ultra's
kinds. Each block's contribution and the logits agree to within about 2e-6 relative in float32,
with transformers' 0.001 step floor off, and each always-fed hook's histogram sums to the values fed.
RFC 0008 test plan 1 proper (Nano's weights on P3, bit for bit) has not run, and nothing has run at
full width.

What it does (§3):
  * one block at a time ("layer-major"): load the block's bf16 weights from the safetensors
    shards, upcast to float32, run every corpus token through it, keep the residual stream on
    the host, update the statistics, move on; no state crosses blocks but the residual;
  * float32 matmuls with TF32 off; the reference Mamba-2 scan in its exact quadratic form (no
    fused kernel); the 0.001 step floor OFF, so the step is measured unclamped (M1, M2);
  * data-parallel ranks: rank r of W takes the texts i with i % W == r and writes its own
    statistics file; `python3 -m tools.calibrate merge` adds them up exactly (stats.py).

NemotronH semantics mirrored (docs/SPEC.md §4.3; tensor names as upstream's converter reads them:
upstream:functions/hybrid/scan_frame.py:18-25 (Mamba), functions/hybrid/experts_frame.py:103-110,
115, 122, 129 (MoE), functions/hybrid/frame.py:26,71,139-141 (embeddings, norms, head)):
  * block:   x <- x + mixer(RMSNorm(x) * norm.weight), eps = layer_norm_epsilon
  * Mamba-2: in_proj -> [z, xBC, dt]; depthwise causal conv (k = conv_kernel, bias) and SiLU on xBC;
             x, B, C = split(xBC); step = softplus(dt + dt_bias); A = -exp(A_log);
             y_i = sum_{j<=i} (C_i . B_j) exp(A (L_i - L_j)) step_j x_j + D x_i, L = cumsum(step);
             g = y * silu(z); gated group RMSNorm over d_inner / n_groups channels, times norm.weight;
             out_proj. Head h reads group h * G // H (as upstream:reference/bf16_mixed.py:124).
  * MoE:     sigmoid router with e_score_correction_bias for the choice, top-k; the unbiased scores of
             the picks renormalised (+1e-20) and times routed_scaling_factor; experts relu2, non-gated,
             in the latent (fc1_latent_proj / fc2_latent_proj; none for Nano); a full-width shared
             expert, relu2, non-gated.
  * attention: NoPE (no rotary), GQA, causal, softmax scale head_dim^-0.5.
Where the pinned modeling_nemotron_h.py differs from this, it wins: the Nano test is there to find out.

Hooks (stats keys; ranges.py names the ranges they measure):
  moe.router_logit (E4, E6), moe.router_margin (§4.6), router agreement (E4/E6),
  moe.routed_a / moe.shared_a with mass a^2 x |down column| (E1, E2, E3),
  mamba.step (M1, M2), mamba.step_low_decay and mamba.step_clamp_effect (M1's rule),
  mamba.decay (M3), mamba.dropped_share (M4), mamba.B_subunit_share / C_subunit_share (M5),
  mamba.g (M6), text.positions (M8); masses mamba.step_under_min (M2), moe.faint_converter_line;
  per MoE layer the converter's weight-side inputs (E3) and the bonus check (E5).

The dry plan (`plan`, `format_plan`) needs no torch and is what the tests run.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

from . import VERSION
from . import ranges as R
from .stats import HIGH, LOW, NBINS, Stats, converter_exponent, converter_power_exponent, topk_disagreement_in_band

try:  # the driver's own dependencies; the package imports without them
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - torch is absent in CI
    torch = None
    F = None

TOOLS = Path(__file__).resolve().parent.parent


def _params_module():
    """tools/nemotron_params.py, loaded by path (tools/ is not a package)."""
    if "nemotron_params" in sys.modules:
        return sys.modules["nemotron_params"]
    spec = importlib.util.spec_from_file_location("nemotron_params", TOOLS / "nemotron_params.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nemotron_params"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------- hooks, torch-free

# hook -> (low end, high end, keeps mass); ends as stats.Accumulator compares them (value < low; value >= high)
HOOKS = {
    "moe.router_logit": (-88.0, 18.0, False),
    "moe.router_margin": (None, None, False),
    "moe.routed_a": (None, None, True),
    "moe.shared_a": (None, None, True),
    "mamba.step": (2.0 ** -40, 2.0 ** 14.5, False),
    "mamba.step_low_decay": (None, None, False),
    "mamba.step_clamp_effect": (None, R.M1_EFFECT_BAR, False),
    "mamba.decay": (2.0 ** -30, 32.0, False),
    "mamba.dropped_share": (None, R.SHARE_BAR, False),
    "mamba.B_subunit_share": (None, R.SHARE_BAR, False),
    "mamba.C_subunit_share": (None, R.SHARE_BAR, False),
    "mamba.g": (None, None, False),
    "text.positions": (None, 8193.0, False),
}
KIND_HOOKS = {
    "M": ["mamba.step", "mamba.step_low_decay", "mamba.step_clamp_effect", "mamba.decay", "mamba.dropped_share",
          "mamba.B_subunit_share", "mamba.C_subunit_share", "mamba.g"],
    "E": ["moe.router_logit", "moe.router_margin", "moe.routed_a", "moe.shared_a"],
    "*": [],
    "-": [],
}
KIND_NAME = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}


def block_plan(cfg: dict) -> list[dict]:
    """The checkpoint's blocks in order: kind, FlashProve layer, hooks and float32 weight bytes."""
    P = _params_module()
    pat = P.pattern(cfg)
    layers = P.flashprove_layers(pat)
    where, i = [], 0
    for li, layer in enumerate(layers):
        for _ in layer:
            where.append(li)
            i += 1
    out, moe = [], 0
    for b, kind in enumerate(pat):
        c = P.Count()
        P.count_block(kind, cfg, c, "")
        out.append({"block": b, "kind": kind, "flashprove_layer": where[b],
                    "moe_index": moe if kind == "E" else None, "hooks": KIND_HOOKS[kind],
                    "params": c.total, "float32_bytes": 4 * c.total})
        moe += kind == "E"
    return out


def plan(cfg: dict, tokens: float = 4.5e6, ranks: int = 8, max_len: int = 8192, card_gb: float = 141.0) -> dict:
    """§3's plan without torch: blocks, hooks and a memory estimate [est]."""
    P = _params_module()
    s = P.sizes(cfg)
    blocks = block_plan(cfg)
    kinds = {k: sum(1 for b in blocks if b["kind"] == k) for k in "ME*-"}
    d, H, L = s["d_model"], s["mamba_heads"], max_len
    biggest = max(blocks, key=lambda b: b["float32_bytes"])
    # Per-rank activation peaks at max_len, float32 unless noted [est]:
    mamba_act = (L * s["mamba_in_proj_rows"] * 4                 # in_proj output
                 + 4 * L * L * 8                                  # one head's L x L: decays (double), weights, |terms|, mask
                 + 3 * L * s["mamba_d_inner"] * 4)                # y, g, normed
    k = s["top_k"]
    width = s["latent"] or d
    moe_act = (L * s["experts"] * 8 * 3                           # logits, scores, table scores (double)
               + L * k * s["expert_hidden"] * (4 + 8)             # every pick's a (float32) and mass weight (double), for one feed
               + L * s["shared_hidden"] * 4 * 2 + L * width * 4 * 2)
    attn_act = L * L * 4 * 2 + 3 * L * s["attn_heads"] * s["head_dim"] * 4   # per head chunk of SDPA's math path
    peak_card = biggest["float32_bytes"] + max(mamba_act, moe_act, attn_act)
    residual = tokens * d * 4
    flops = 2 * 55e9 * tokens  # RFC 0008 §3's active-compute estimate
    return {
        "model": cfg.get("model_type"), "blocks": len(blocks), "kinds": kinds,
        "moe_layers": kinds["E"], "mamba_layers": kinds["M"], "attention_layers": kinds["*"],
        "flashprove_layers": len(P.flashprove_layers(P.pattern(cfg))),
        "hooks": {KIND_NAME[k]: KIND_HOOKS[k] for k in "ME*" if kinds[k]},
        "ranges": [r.id for r in R.RANGES],
        "plan": blocks,
        "estimate": {
            "label": "[est] arithmetic only; nothing here was measured",
            "tokens": tokens, "ranks": ranks, "max_len": max_len,
            "largest_block": {"block": biggest["block"], "kind": biggest["kind"], "float32_gb": biggest["float32_bytes"] / 1e9},
            "activation_peak_gb": max(mamba_act, moe_act, attn_act) / 1e9,
            "card_peak_gb": peak_card / 1e9, "card_gb": card_gb, "fits_one_card": peak_card < card_gb * 1e9,
            "host_residual_gb_total": residual / 1e9, "host_residual_gb_per_rank": residual / ranks / 1e9,
            "weights_read_tb_per_rank": sum(b["params"] for b in blocks) * 2 / 1e12,
            "active_flop": flops,
        },
    }


def format_plan(p: dict) -> str:
    e = p["estimate"]
    lines = [
        f"calibrate plan (RFC 0008 §3), model_type {p['model']}: written, not run",
        f"blocks {p['blocks']}: Mamba {p['mamba_layers']}, MoE {p['moe_layers']}, attention {p['attention_layers']}"
        f"; FlashProve layers {p['flashprove_layers']}",
        "hooks:",
    ]
    for kind, hooks in p["hooks"].items():
        lines.append(f"  {kind:9s} {', '.join(hooks) if hooks else '(none: A1 is not measured by activations)'}")
    lines.append("  text      text.positions")
    lines.append("order (block kind -> FlashProve layer):")
    row = []
    for b in p["plan"]:
        row.append(f"{b['block']}{b['kind']}->{b['flashprove_layer']}")
        if len(row) == 12:
            lines.append("  " + " ".join(row))
            row = []
    if row:
        lines.append("  " + " ".join(row))
    lines += [
        f"estimate {e['label']}:",
        f"  tokens {e['tokens']:.3g} over {e['ranks']} ranks, texts up to {e['max_len']} positions",
        f"  largest block {e['largest_block']['block']} ({e['largest_block']['kind']}): {e['largest_block']['float32_gb']:.1f} GB float32",
        f"  activations at max_len: {e['activation_peak_gb']:.1f} GB; card peak {e['card_peak_gb']:.1f} GB of {e['card_gb']:.0f} GB "
        f"({'fits' if e['fits_one_card'] else 'does NOT fit'} one card)",
        f"  host residual {e['host_residual_gb_total']:.0f} GB in all, {e['host_residual_gb_per_rank']:.1f} GB a rank",
        f"  bf16 weights read per rank: {e['weights_read_tb_per_rank']:.2f} TB; active compute {e['active_flop']:.2g} FLOP",
    ]
    return "\n".join(lines)


def text_digest(tokens: list[int]) -> str:
    """A text's SHA-256: of its token ids, comma-separated, in ASCII."""
    return hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()


def read_corpus(path) -> list[dict]:
    """JSONL: {"id", "slice", "tokens": [ids...], "source"?, "license"?} per line, rendered with the chat
    template upstream uses (RFC 0012 §7) before it gets here."""
    texts = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            t["sha256"] = text_digest(t["tokens"])
            t["positions"] = len(t["tokens"])
            texts.append(t)
    ids = [t["id"] for t in texts]
    if len(ids) != len(set(ids)):
        raise ValueError("corpus text ids repeat")
    return texts


# ---------------------------------------------------------------------------- torch part


def require_torch():
    if torch is None:
        raise SystemExit("calibrate run: torch is not importable here. The driver runs on P1/P3 "
                         "(RFC 0008 §3); `plan` and the --dry mode need no torch.")


class Feeder:
    """Bins a tensor where it lives and hands exact counts to a stats.Accumulator."""

    def __init__(self, stats: Stats):
        self.stats = stats

    def feed(self, layer: int, hook: str, slice_: str, text: str, values, positions=None, weights=None):
        """values: [n, ...] with n positions (or any shape with explicit `positions` of its first dim)."""
        low, high, mass = HOOKS[hook]
        acc = self.stats.accumulator(layer, hook, slice_, low, high, mass)
        v = values.detach().reshape(values.shape[0], -1).double() if values.dim() else values.reshape(1, 1).double()
        if v.numel() == 0:
            return
        cols = v.shape[1]
        if positions is None:
            positions = torch.arange(v.shape[0], device=v.device)
        finite = torch.isfinite(v)
        vz = torch.where(finite, v, torch.zeros_like(v))
        nz = finite & (vz != 0)
        _, ex = torch.frexp(vz.abs())
        idx = (ex.long() - 1 - LOW + 1).clamp(0, NBINS - 1)
        posm, negm = nz & (vz > 0), nz & (vz < 0)
        pos = torch.bincount(idx[posm], minlength=NBINS).tolist()
        neg = torch.bincount(idx[negm], minlength=NBINS).tolist()
        zeros = int((finite & (vz == 0)).sum())
        nonfinite = int((~finite).sum())

        def at(flat):
            return (text, int(positions[flat // cols]))

        def pick(t, mask, largest):
            if not bool(mask.any()):
                return None
            fill = -math.inf if largest else math.inf
            t = torch.where(mask, t, torch.full_like(t, fill)).reshape(-1)
            i = int(t.argmax() if largest else t.argmin())
            return (float(t[i]), at(i))

        extremes = dict(max_val=pick(vz, finite, True), min_val=pick(vz, finite, False),
                        max_abs=pick(vz.abs(), nz, True), min_abs=pick(vz.abs(), nz, False))
        hits_low = int((finite & (vz < low)).sum()) if low is not None else 0
        hits_high = int((finite & (vz >= high)).sum()) if high is not None else 0
        mass_pos = mass_neg = None
        if mass:
            w = weights.detach().reshape(v.shape).double()
            mass_pos = torch.zeros(NBINS, dtype=torch.float64, device=v.device).index_add_(0, idx[posm], w[posm]).tolist()
            mass_neg = torch.zeros(NBINS, dtype=torch.float64, device=v.device).index_add_(0, idx[negm], w[negm]).tolist()
        acc.add_binned(pos=pos, neg=neg, zeros=zeros, nonfinite=nonfinite, hits_low=hits_low, hits_high=hits_high,
                       mass_pos=mass_pos, mass_neg=mass_neg, **extremes)


class ScoreTable:
    """E4's s, from upstream's table (spec/semantics/bf16_mixed.json "score"), as
    upstream:reference/bf16_mixed.py:28-32 and :133 evaluate it, but in float64 rather than in
    integers of 2^-175: ranks can differ from the reference's only where two choices agree to about
    2^-50 relative, far inside E4's band, so such a tie counts as an in-band disagreement at worst."""

    def __init__(self, upstream: Path, device):
        rows = json.loads((Path(upstream) / "spec/semantics/bf16_mixed.json").read_text())["score"]
        cols = list(zip(*rows))
        self.start = torch.tensor(cols[0], dtype=torch.int64, device=device)
        self.a, self.b, self.factor = (torch.tensor(c, dtype=torch.float64, device=device) for c in cols[1:4])
        self.shift = torch.tensor(cols[4], dtype=torch.float64, device=device)

    def __call__(self, x):
        c = torch.floor(8192 * x.double().clamp(-89, 18)).clamp(min=-88 * 8192 - 1).long()
        i = torch.searchsorted(self.start, c, right=True) - 1
        o = (2 * (c - self.start[i])).double()
        return (self.a[i] + o) * (self.b[i] + o) * self.factor[i] * torch.exp2(self.shift[i])


class Checkpoint:
    """Reads tensors by name from a Hugging Face safetensors checkpoint, one block at a time."""

    def __init__(self, folder):
        from safetensors import safe_open  # noqa: F401 - checked here, used in get()
        self.folder = Path(folder)
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            self.where = json.loads(index.read_text())["weight_map"]
        else:
            self.where = None

    def get(self, name: str, device="cpu", dtype=None):
        from safetensors import safe_open
        file = self.folder / (self.where[name] if self.where else "model.safetensors")
        with safe_open(str(file), framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(device)

    def has(self, name: str) -> bool:
        return name in self.where if self.where else True


def weight_side(gain_bf16, sizes, downs, reach) -> dict:
    """The converter's inputs for one gain (upstream:functions/hybrid/experts_frame.py:53-70), so decide.py
    can tell whether the converter itself would take an exponent: sizes_max, reach, usual, faint at each
    e in [-24, 24], and the exponents that lose no bit of the gain."""
    terms = sizes ** 2 * downs
    usual = terms.sort().values[:, : terms.shape[1] * 15 // 16].sum(1).quantile(0.25)
    faint = {str(e): float((terms * (sizes < 2.0 ** e / 2 ** 11)).sum(1).max()) for e in range(-24, 25)}
    lossless = [k for k in range(-24, 25) if torch.equal(gain_bf16 / (x := 2.0 ** k) * x, gain_bf16)]
    e = converter_exponent(float(sizes.max()))
    return {"sizes_max": float(sizes.max()), "reach": float(reach), "usual": float(usual), "faint_by_e": faint,
            "lossless": lossless, "frexp_e": e,
            "converter_e": converter_power_exponent(e, lambda k: int(k) in set(lossless))}


class Driver:
    """§3's layer-major forward. One instance is one rank."""

    def __init__(self, cfg: dict, checkpoint, texts: list[dict], upstream, device="cuda:0",
                 rank: int = 0, world: int = 1, meta: dict | None = None):
        require_torch()
        torch.backends.cuda.matmul.allow_tf32 = False       # float32 matmuls, TF32 off (§3)
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.cfg, self.device = cfg, torch.device(device)
        self.ck = Checkpoint(checkpoint)
        self.texts = [t for i, t in enumerate(texts) if i % world == rank]
        self.table = ScoreTable(Path(upstream), self.device)
        P = _params_module()
        self.sizes = P.sizes(cfg)
        self.blocks = block_plan(cfg)
        self.eps = cfg.get("layer_norm_epsilon", cfg.get("norm_eps", 1e-5))
        self.stats = Stats(dict(meta or {}) | {
            "model": (meta or {}).get("model", cfg.get("model_type")),
            "config": cfg, "ranks": [rank], "world": world,
            "flashprove_layers": len(P.flashprove_layers(P.pattern(cfg))),
            "upstream_pin": R.PIN,
            "texts": [{k: t.get(k) for k in ("id", "slice", "sha256", "source", "license", "positions")} for t in self.texts],
            "tools": {"calibrate": VERSION, "torch": torch.__version__, "cuda": torch.version.cuda,
                      "python": sys.version.split()[0]},
        })
        self.feed = Feeder(self.stats).feed
        self.residual = {}

    # -- weights
    def w(self, b: int, name: str, dtype=torch.float32 if torch else None):
        return self.ck.get(f"backbone.layers.{b}.{name}", self.device, dtype)

    # -- the run
    def run(self, save=None, logits_for=(), logits_out=None):
        emb = self.ck.get("backbone.embeddings.weight", "cpu", torch.float32)
        for t in self.texts:
            self.residual[t["id"]] = emb[torch.tensor(t["tokens"])].clone()
            self.stats.accumulator(-1, "text.positions", t["slice"], *HOOKS["text.positions"]).add(
                float(len(t["tokens"])), (t["id"], 0))
        del emb
        for blk in self.blocks:
            self.block(blk)
            if save:
                self.stats.save(save)   # a stopped run keeps what it measured; resume is by block (TODO, on first run)
        if logits_for:
            self.final_logits(set(logits_for), logits_out)
        return self.stats

    def block(self, blk: dict):
        b, kind = blk["block"], blk["kind"]
        norm = self.w(b, "norm.weight")
        W = {"M": self.mamba_weights, "E": self.moe_weights, "*": self.attention_weights}[kind](b)
        with torch.no_grad():
            for t in self.texts:
                x = self.residual[t["id"]].to(self.device)
                n = self.rmsnorm(x, norm)
                out = {"M": self.mamba, "E": self.moe, "*": self.attention}[kind](b, W, n, t)
                self.residual[t["id"]] = (x + out).cpu()
        del W
        torch.cuda.empty_cache() if self.device.type == "cuda" else None

    def rmsnorm(self, x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight

    def final_logits(self, ids, out):
        norm = self.ck.get("backbone.norm_f.weight", self.device, torch.float32)
        head = self.ck.get("lm_head.weight", self.device, torch.float32)
        saved = {}
        with torch.no_grad():
            for t in self.texts:
                if t["id"] in ids:
                    saved[t["id"]] = (self.rmsnorm(self.residual[t["id"]].to(self.device), norm) @ head.T).cpu()
        torch.save(saved, out)   # under out/, never in git: §5 compares these with ./fp eval's

    # -- attention (NoPE GQA); no §1 range but A1, which is not an activation measure
    def attention_weights(self, b):
        return {k: self.w(b, f"mixer.{k}_proj.weight") for k in "qkvo"}

    def attention(self, b, W, n, t):
        L, s = n.shape[0], self.sizes
        hq, hkv, d = s["attn_heads"], s["kv_heads"], s["head_dim"]
        q = (n @ W["q"].T).view(L, hq, d).transpose(0, 1)
        k = (n @ W["k"].T).view(L, hkv, d).repeat_interleave(hq // hkv, 1).transpose(0, 1)
        v = (n @ W["v"].T).view(L, hkv, d).repeat_interleave(hq // hkv, 1).transpose(0, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=d ** -0.5)
        return o.transpose(0, 1).reshape(L, hq * d) @ W["o"].T

    # -- Mamba-2
    def mamba_weights(self, b):
        names = ("in_proj.weight", "conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "D", "norm.weight", "out_proj.weight")
        return {k: self.w(b, "mixer." + k) for k in names}

    def mamba(self, b, W, n, t):
        s, L = self.sizes, n.shape[0]
        H, P, G, N = s["mamba_heads"], s["mamba_head_dim"], s["mamba_groups"], s["ssm_state"]
        inner, conv = H * P, H * P + 2 * G * N
        sl, tid = t["slice"], t["id"]
        z, xbc, dt = (n @ W["in_proj.weight"].T).split([inner, conv, H], -1)
        xbc = F.conv1d(xbc.T[None], W["conv1d.weight"], W["conv1d.bias"], padding=s["conv_kernel"] - 1, groups=conv)
        xbc = F.silu(xbc[0, :, :L].T)
        x, B, C = xbc.split([inner, G * N, G * N], -1)
        x, B, C = x.view(L, H, P), B.view(L, G, N), C.view(L, G, N)
        step = F.softplus(dt + W["dt_bias"])               # unclamped: Nemotron's 0.001 floor is OFF (M1, M2)
        rate = W["A_log"].double().exp()                    # |A|
        decay = step.double() * rate / math.log(2)          # octaves of decay per position (M3)
        self.feed(b, "mamba.step", sl, tid, step)
        self.feed(b, "mamba.decay", sl, tid, decay)
        self.stats.mass_of(b, "mamba.step_under_min", sl).add(float((step < 0.001).sum()), float(step.numel()), step.numel())
        low = step < 2.0 ** -40
        if bool(low.any()):
            rows, _ = low.nonzero(as_tuple=True)
            self.feed(b, "mamba.step_low_decay", sl, tid, decay[low][:, None], positions=rows)
        for name, M in (("B", B), ("C", C)):                # M5: a row is one position's group
            big = M.abs().amax(-1, keepdim=True)
            small = (M.abs() < big * 2.0 ** -14) & (big > 0)
            share = ((M.pow(2) * small).sum(-1) / M.pow(2).sum(-1).clamp_min(1e-300)).sqrt()
            self.feed(b, f"mamba.{name}_subunit_share", sl, tid, share)
        lam = torch.cumsum(step.double() * rate, 0)        # natural-log decay so far, per head
        octs = decay.clone()
        octs[0] = 0                                         # walk() leaves out the first decay (reference/bf16_mixed.py:61-67)
        jumps = torch.floor(torch.cumsum(octs, 0) / R.BY_ID["M4"].extra["bucket_octaves"])
        causal = torch.ones(L, L, dtype=torch.bool, device=n.device).tril()
        y = torch.empty(L, H, P, device=n.device)
        dropped = torch.empty(L, H, dtype=torch.float64, device=n.device)
        for h in range(H):
            g = h * G // H
            CB = C[:, g] @ B[:, g].T
            seg = (lam[:, h, None] - lam[None, :, h]).masked_fill(~causal, math.inf)
            Mh = CB * torch.exp(-seg).float() * step[None, :, h]
            y[:, h] = Mh @ x[:, h] + W["D"][h] * x[:, h]
            terms = Mh.abs().double() * x[:, h].norm(dim=-1).double()[None, :]
            far = (jumps[:, h, None] - jumps[None, :, h]) >= R.BY_ID["M4"].extra["windows"]
            dropped[:, h] = (terms * far).sum(1) / terms.sum(1).clamp_min(1e-300)
            hit = (step[:, h] < 2.0 ** -40) | (step[:, h] >= 2.0 ** 14.5)
            if bool(hit.any()):                             # M1's rule needs the clamps' output effect
                held = step[:, h].clamp(2.0 ** -40, 2.0 ** 14.5)
                lam_c = torch.cumsum(held.double() * rate[h], 0)
                seg_c = (lam_c[:, None] - lam_c[None, :]).masked_fill(~causal, math.inf)
                y_c = (CB * torch.exp(-seg_c).float() * held[None, :]) @ x[:, h] + W["D"][h] * x[:, h]
                effect = (y_c - y[:, h]).norm(dim=-1) / y[:, h].norm(dim=-1).clamp_min(1e-30)
                self.feed(b, "mamba.step_clamp_effect", sl, tid, effect)
        self.feed(b, "mamba.dropped_share", sl, tid, dropped)
        gated = y.reshape(L, inner) * F.silu(z)             # g, before the norm (M6)
        self.feed(b, "mamba.g", sl, tid, gated)
        grouped = gated.view(L, G, inner // G)
        normed = (grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + self.eps)).reshape(L, inner)
        return (normed * W["norm.weight"]) @ W["out_proj.weight"].T

    # -- MoE
    def moe_weights(self, b):
        s, pre = self.sizes, "mixer."
        W = {"gate": self.w(b, pre + "gate.weight"),
             "bias": self.w(b, pre + "gate.e_score_correction_bias"),
             "shared_up": self.w(b, pre + "shared_experts.up_proj.weight"),
             "shared_down": self.w(b, pre + "shared_experts.down_proj.weight"),
             "up": [self.w(b, f"{pre}experts.{e}.up_proj.weight") for e in range(s["experts"])],
             "down": [self.w(b, f"{pre}experts.{e}.down_proj.weight") for e in range(s["experts"])]}
        if s["latent"]:
            W["fc1"], W["fc2"] = self.w(b, pre + "fc1_latent_proj.weight"), self.w(b, pre + "fc2_latent_proj.weight")
        W["downs"] = torch.stack([d.double().norm(dim=0) for d in W["down"]])          # per expert neuron
        W["shared_downs"] = W["shared_down"].double().norm(dim=0)
        self.record_moe(b, W)
        return W

    def record_moe(self, b, W):
        """E3's weight-side inputs (the converter's, experts_frame.py:122-125) and E5's bonus check."""
        gain_bf16 = self.w(b, "norm.weight", torch.bfloat16)   # the block's norm, as the converter reads it (:122)
        gain = gain_bf16.double()
        info = {"kind": "E", "flashprove_layer": self.blocks[b]["flashprove_layer"],
                "moe_index": self.blocks[b]["moe_index"], "gains": {}}
        if "fc1" in W:
            lines0 = (W["fc1"].double() * gain).norm(dim=1)
            ups = torch.stack([u.double().norm(dim=1) for u in W["up"]])
            info["gains"]["latent"] = weight_side(gain_bf16, ups * lines0.square().mean().sqrt(), W["downs"],
                                                  1.01 * W["fc1"].numel() ** 0.5)
        lines1 = (W["shared_up"].double() * gain).norm(dim=1)
        info["gains"]["shared"] = weight_side(gain_bf16, lines1[None], W["shared_downs"][None], len(gain) ** 0.5)
        info["bonus_bits_under"] = sum(R.bits_under(v, -133) for v in W["bias"].float().cpu().tolist())
        self.stats.layers[b] = info

    def moe(self, b, W, n, t):
        s, L = self.sizes, n.shape[0]
        k, sl, tid = s["top_k"], t["slice"], t["id"]
        logits = n @ W["gate"].T                            # float32 router sums
        self.feed(b, "moe.router_logit", sl, tid, logits)
        scores = torch.sigmoid(logits)
        choice = scores + W["bias"]
        top = choice.topk(k + 1, dim=-1)
        self.feed(b, "moe.router_margin", sl, tid, (top.values[:, k - 1] - top.values[:, k])[:, None])
        picks = top.indices[:, :k]
        fn = (self.table(logits) + W["bias"].double()).topk(k, dim=-1).indices
        agree = (picks.sort(-1).values == fn.sort(-1).values).all(-1)
        router = self.stats.router_of(b, sl)
        bad = (~agree).nonzero(as_tuple=True)[0].tolist()
        in_band, worst = 0, None
        for i in bad:
            ok, excess = topk_disagreement_in_band(choice[i].tolist(), logits[i].tolist(), scores[i].tolist(), k,
                                                   set(picks[i].tolist()), set(fn[i].tolist()))
            in_band += ok
            if not ok and (worst is None or excess > worst[0]):
                worst = (excess, (tid, i))
        router.add_counts(L, L - len(bad), in_band, len(bad) - in_band, worst)
        share = scores.gather(1, picks)
        share = share / (share.sum(-1, keepdim=True) + 1e-20) * self.cfg["routed_scaling_factor"]
        latent = n @ W["fc1"].T if "fc1" in W else n
        y = torch.zeros_like(latent)
        a_all, w_all, rows_all = [], [], []
        for e in picks.unique().tolist():
            rows, slot = (picks == e).nonzero(as_tuple=True)
            a = latent[rows] @ W["up"][e].T
            a_all.append(a)
            w_all.append(a.double().pow(2) * W["downs"][e][None, :])
            rows_all.append(rows)
            y.index_add_(0, rows, share[rows, slot, None] * (F.relu(a).pow(2) @ W["down"][e].T))
        self.feed(b, "moe.routed_a", sl, tid, torch.cat(a_all), positions=torch.cat(rows_all), weights=torch.cat(w_all))
        routed = y @ W["fc2"].T if "fc2" in W else y
        a_s = n @ W["shared_up"].T
        self.feed(b, "moe.shared_a", sl, tid, a_s, weights=a_s.double().pow(2) * W["shared_downs"][None, :])
        return routed + F.relu(a_s).pow(2) @ W["shared_down"].T


def run(args) -> int:
    """`python3 -m tools.calibrate run CONFIG --checkpoint DIR --corpus FILE --upstream DIR --out STATS`."""
    cfg = json.loads(Path(args.config).read_text())
    if args.dry:
        print(format_plan(plan(cfg, tokens=args.tokens, ranks=args.world)))
        return 0
    require_torch()
    texts = read_corpus(args.corpus)
    meta = {"hf_revision": args.hf_revision, "fork_commit": args.fork_commit,
            "corpus_sha256": hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest(),
            "hardware_record": args.hardware_record, "nemoflash_commit": args.nemoflash_commit}
    d = Driver(cfg, args.checkpoint, texts, args.upstream, args.device, args.rank, args.world, meta)
    ids = Path(args.logits_for).read_text().split() if args.logits_for else ()
    d.run(save=args.out, logits_for=ids, logits_out=args.logits_out)
    d.stats.save(args.out)
    print(f"calibrate run: rank {args.rank} of {args.world}: {len(d.texts)} texts, {len(d.blocks)} blocks -> {args.out}")
    return 0
