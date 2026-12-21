"""RFC 0008 test plan 1, on CPU: forward.py's layer-major forward against transformers' own NemotronH.

  python3 -m tools.calibrate parity --upstream PIN [--seed 0] [--lengths 21,40] [--floor] [--tol 1e-4] [--keep DIR]

Test plan 1 asks that the reference forward's hooks match the Hugging Face model's outputs. Its
planned form is Nano's weights on P3. This is the same comparison on a tiny random NemotronH in
Ultra's form, which any machine with torch, transformers and safetensors can run (the writer venv
of `run/writer.txt` has all three):

  1. transformers builds NemotronHForCausalLM from a small config of Ultra's kinds: Mamba-2 with
     several heads a group, latent MoE (fc1/fc2_latent_proj) with a sigmoid router, a correction
     bias, top-k > 1 and a shared expert, and GQA attention without rotary embedding. Every
     parameter is drawn from a seeded normal, so no weight is the library's default (ones, zeros).
  2. `save_pretrained` writes it as safetensors, under the released checkpoint's tensor names
     (backbone.layers.{i}.mixer.experts.{e}.up_proj.weight, ...); forward.py reads that folder.
  3. Both run in float32 on the same token ids. Three things are compared, each as max |a - b|
     over max |b|: each block's contribution (the residual after it less the residual before it),
     which is the stricter test, since a block that adds little would hide in the residual; the
     residual after each block; and the final logits, with the argmax token at each position.

The Mamba step floor. transformers clamps the step at time_step_min (0.001) inside its scan
(modeling_nemotron_h.py: time_step_limit = (time_step_min, inf)); forward.py leaves it unclamped on
purpose, to measure M1 and M2 (RFC 0008 §3). By default the floor is switched off in transformers'
mixers, so that the two forwards compute the same function. `--floor` leaves it on; the comparison
then differs exactly where steps fall under 0.001, and the report counts them.

Test plan 1's other half is checked too: each always-fed hook's histogram must sum to exactly the
number of values that the sizes and token counts say it sees, with none non-finite.

Exit 0 if every block and the logits are within --tol, every argmax agrees and every histogram sums
right; 1 if not; 3 if torch, transformers or safetensors is missing.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

MISSING_EXIT = 3
FLOOR = 0.001  # NemotronH's time_step_min, the floor transformers' scan applies

# Ultra's kinds, in an order that puts each kind after each other kind at least once.
KINDS = ["mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "attention", "mamba"]


def toy_config(kinds: list[str] | None = None, **over) -> dict:
    """NemotronHConfig keywords for a tiny model of Ultra's form (config.json's names)."""
    cfg = {
        "vocab_size": 256, "hidden_size": 64, "layers_block_type": list(kinds or KINDS),
        # Mamba-2: 8 heads of 8 in 2 groups (4 heads a group: B and C shared, as in Ultra's 32 a group)
        "mamba_num_heads": 8, "mamba_head_dim": 8, "n_groups": 2, "ssm_state_size": 16, "conv_kernel": 4,
        "chunk_size": 8, "use_conv_bias": True, "mamba_hidden_act": "silu",
        # attention: GQA 4 query heads over 2 KV heads, no rotary embedding
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        # latent MoE: 8 experts, top 3, latent 32, a shared expert at full width
        "n_routed_experts": 8, "num_experts_per_tok": 3, "moe_intermediate_size": 32,
        "moe_shared_expert_intermediate_size": 48, "moe_latent_size": 32, "n_shared_experts": 1,
        "routed_scaling_factor": 5.0, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
        "mlp_hidden_act": "relu2", "layer_norm_epsilon": 1e-5, "tie_word_embeddings": False,
    }
    cfg.update(over)
    return cfg


def expected_counts(sizes: dict, kinds: str, lengths: list[int]) -> dict[tuple[int, str], int]:
    """How many values each always-fed hook of forward.py sees: test plan 1's "histograms sum to token
    counts". Keys (block, quantity); block -1 is the text-level hook. The conditional hooks
    (mamba.step_low_decay, mamba.step_clamp_effect) are fed only when a step is out of range: not here."""
    T, s = sum(lengths), sizes
    H, G = s["mamba_heads"], s["mamba_groups"]
    out: dict[tuple[int, str], int] = {(-1, "text.positions"): len(lengths)}
    for b, kind in enumerate(kinds):
        if kind == "M":
            out |= {(b, "mamba.step"): T * H, (b, "mamba.decay"): T * H, (b, "mamba.dropped_share"): T * H,
                    (b, "mamba.B_subunit_share"): T * G, (b, "mamba.C_subunit_share"): T * G,
                    (b, "mamba.g"): T * H * s["mamba_head_dim"]}
        elif kind == "E":
            out |= {(b, "moe.router_logit"): T * s["experts"], (b, "moe.router_margin"): T,
                    (b, "moe.routed_a"): T * s["top_k"] * s["expert_hidden"], (b, "moe.shared_a"): T * s["shared_hidden"]}
    return out


def count_problems(expected: dict[tuple[int, str], int], got: dict[tuple[int, str], tuple[int, int, int]]) -> list[str]:
    """got: (block, quantity) -> (histogram total, count fed, non-finite). One line per problem."""
    bad = []
    for key, n in sorted(expected.items()):
        if key not in got:
            bad.append(f"histogram {key[1]} of block {key[0]}: missing, {n} values expected")
            continue
        total, count, nonfinite = got[key]
        if total != n or count != n:
            bad.append(f"histogram {key[1]} of block {key[0]}: sums to {total} (count {count}), {n} values fed")
        if nonfinite:
            bad.append(f"histogram {key[1]} of block {key[0]}: {nonfinite} non-finite values")
    return bad


def verdict(blocks: list[dict], logits: dict, tol: float) -> tuple[bool, list[str]]:
    """(passed, reasons) from per-block and logits comparisons ({'rel': float, ...})."""
    bad = [f"block {b['block']} ({b['kind']}): {b['rel']:.3g} > {tol:g}" for b in blocks if not b["rel"] <= tol]
    if not logits["rel"] <= tol:
        bad.append(f"logits: {logits['rel']:.3g} > {tol:g}")
    if logits["argmax_agree"] != logits["positions"]:
        bad.append(f"argmax: {logits['argmax_agree']} of {logits['positions']} positions agree")
    return not bad, bad


def format_report(rep: dict) -> str:
    lines = [f"parity: transformers {rep['transformers']}, torch {rep['torch']}, float32 on CPU; seed {rep['seed']}; "
             f"texts of {', '.join(map(str, rep['lengths']))} tokens; step floor {'on' if rep['floor'] else 'off'} in transformers"]
    if rep["floor"]:
        lines.append(f"steps under {FLOOR}: {rep['under_floor']} of {rep['steps']}")
    lines.append("  block kind       contribution: max|diff| of max|ref| = rel    residual after it: rel")
    for b in rep["blocks"]:
        c, r = b["contribution"], b["residual"]
        lines.append(f"  {b['block']:5d} {b['kind']:9s}  {c['max_abs']:.3e} of {c['ref_max']:.3e} = {c['rel']:.3e}    {r['rel']:.3e}")
    lg = rep["logits"]
    lines.append(f"  logits           {lg['max_abs']:.3e} of {lg['ref_max']:.3e} = {lg['rel']:.3e}; "
                 f"argmax {lg['argmax_agree']} of {lg['positions']}")
    if "histograms" in rep:
        lines.append(f"  histograms: {rep['histograms']} always-fed hooks, {rep['values']} values; each sums to what was fed"
                     + ("" if not any(r.startswith("histogram") for r in rep["reasons"]) else ": NO"))
    lines += [f"FAIL: {r}" for r in rep["reasons"]]
    lines.append(f"parity: {'PASSED' if rep['passed'] else 'FAILED'} (tolerance {rep['tol']:g}, relative to each output's largest value)")
    return "\n".join(lines)


def _libs():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import safetensors  # noqa: F401
    except ImportError as e:
        return str(e)
    return None


def randomize(model, seed: int) -> None:
    """Every parameter and buffer of the model from a seeded normal, scaled by its role."""
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if not p.is_floating_point():
                continue
            r = torch.randn(p.shape, generator=g, dtype=torch.float32)
            leaf = name.rsplit(".", 1)[-1]
            if "norm" in name and leaf == "weight":
                v = 1 + 0.2 * r                        # gains near one, none equal
            elif leaf == "A_log":
                v = torch.log(1 + 15 * torch.rand(p.shape, generator=g))   # |A| in [1, 16]
            elif leaf == "dt_bias":
                v = 1.5 * r - 2                        # steps from ~1e-3 to ~2: some under the floor
            elif leaf == "D":
                v = r
            elif leaf == "e_score_correction_bias":
                v = 0.05 * r
            elif "conv1d" in name:
                v = 0.5 * r
            elif "embeddings" in name:
                v = r
            else:                                      # a projection: (..., out, in)
                v = r / math.sqrt(p.shape[-1])
            p.copy_(v.to(p.dtype))


def set_floor(model, on: bool) -> int:
    """Turn transformers' step floor on or off in every Mamba mixer; the number of mixers."""
    n = 0
    for mod in model.modules():
        if hasattr(mod, "time_step_limit") and hasattr(mod, "dt_bias"):
            mod.time_step_limit = (FLOOR if on else 0.0, float("inf"))
            n += 1
    return n


def _compare(a, b) -> dict:
    a, b = a.double(), b.double()
    m, ref = float((a - b).abs().max()), float(b.abs().max())
    return {"max_abs": m, "ref_max": ref, "rel": m / ref if ref else (0.0 if m == 0 else math.inf)}


def run(upstream: Path, seed: int = 0, lengths=(21, 40), floor: bool = False, tol: float = 1e-4,
        keep: Path | None = None, cfg_over: dict | None = None) -> dict:
    import torch
    import transformers
    from transformers import NemotronHConfig, NemotronHForCausalLM
    from . import forward as FW
    from .stats import _unkey

    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    model = NemotronHForCausalLM(NemotronHConfig(**toy_config(**(cfg_over or {})))).float().eval()
    randomize(model, seed)
    set_floor(model, floor)

    folder = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="parity-"))
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    cfg = json.loads((folder / "config.json").read_text())

    g = torch.Generator().manual_seed(seed + 1)
    texts = [{"id": f"t{i}", "tokens": torch.randint(0, cfg["vocab_size"], (n,), generator=g).tolist(),
              "slice": "parity", "positions": n} for i, n in enumerate(lengths)]

    # transformers: each block's output (the residual after it), the logits, and the steps the scans saw
    outs, steps = {}, []
    base = model.model if hasattr(model, "model") else model.backbone
    layers = base.layers
    emb_hook = base.embeddings.register_forward_hook(lambda m, i, o: outs.__setitem__(-1, o[0].detach().clone()))
    hooks = [layer.register_forward_hook(lambda m, i, o, b=b: outs.__setitem__(b, (o[0] if isinstance(o, tuple) else o)[0].detach().clone()))
             for b, layer in enumerate(layers)]
    for layer in layers:
        mixer = layer.mixer
        if hasattr(mixer, "dt_bias"):
            H = mixer.num_heads
            hooks.append(mixer.in_proj.register_forward_hook(
                lambda m, i, o, mx=mixer, H=H: steps.append(torch.nn.functional.softplus(o[0, :, -H:] + mx.dt_bias).detach())))
    ref = {}
    with torch.no_grad():
        for t in texts:
            outs.clear()
            logits = model(torch.tensor([t["tokens"]])).logits[0]
            ref[t["id"]] = {"blocks": dict(outs), "logits": logits.detach().clone()}
    for h in hooks + [emb_hook]:
        h.remove()

    # forward.py, on the folder save_pretrained wrote, each block's residual caught as it is stored
    d = FW.Driver(cfg, folder, texts, upstream, device="cpu")
    mine: dict = {t["id"]: {} for t in texts}
    block = d.block

    def caught(blk):
        if blk["block"] == 0:
            for t in texts:
                mine[t["id"]][-1] = d.residual[t["id"]].clone()
        block(blk)
        for t in texts:
            mine[t["id"]][blk["block"]] = d.residual[t["id"]].clone()
    d.block = caught
    logits_file = folder / "logits.pt"
    d.run(logits_for=[t["id"] for t in texts], logits_out=logits_file)
    got = torch.load(logits_file)

    kinds = [b["kind"] for b in FW.block_plan(cfg)]
    blocks = []
    for b, kind in enumerate(kinds):
        c = [_compare(mine[t["id"]][b], ref[t["id"]]["blocks"][b]) for t in texts]
        dc = [_compare(mine[t["id"]][b] - mine[t["id"]][b - 1], ref[t["id"]]["blocks"][b] - ref[t["id"]]["blocks"][b - 1])
              for t in texts]
        worst, dworst = max(c, key=lambda x: x["rel"]), max(dc, key=lambda x: x["rel"])
        blocks.append({"block": b, "kind": {"M": "Mamba", "E": "MoE", "*": "attention"}[kind],
                       "rel": max(worst["rel"], dworst["rel"]), "residual": worst, "contribution": dworst})
    lc = [_compare(got[t["id"]], ref[t["id"]]["logits"]) for t in texts]
    agree = sum(int((got[t["id"]].argmax(-1) == ref[t["id"]]["logits"].argmax(-1)).sum()) for t in texts)
    logits = max(lc, key=lambda x: x["rel"]) | {"argmax_agree": agree, "positions": sum(lengths)}
    passed, reasons = verdict(blocks, logits, tol)
    expected = expected_counts(FW._params_module().sizes(cfg), "".join(kinds), list(lengths))
    got = {(layer, q): (a.histogram_total, a.count, a.nonfinite)
           for (layer, q, _), a in ((S, d.stats.acc[k]) for k in d.stats.acc for S in [_unkey(k)])}
    counted = count_problems(expected, got)
    passed, reasons = passed and not counted, reasons + counted
    all_steps = torch.cat([s.flatten() for s in steps]) if steps else torch.zeros(0)
    return {"transformers": transformers.__version__, "torch": torch.__version__, "seed": seed,
            "lengths": list(lengths), "floor": floor, "tol": tol, "blocks": blocks, "logits": logits,
            "under_floor": int((all_steps < FLOOR).sum()), "steps": int(all_steps.numel()),
            "histograms": len(expected), "values": sum(expected.values()),
            "passed": passed, "reasons": reasons, "folder": str(folder)}


def main(a) -> int:
    missing = _libs()
    if missing:
        print(f"MISSING: {missing} (parity needs torch, transformers and safetensors: the writer venv has them)")
        return MISSING_EXIT
    rep = run(Path(a.upstream), seed=a.seed, lengths=[int(x) for x in a.lengths.split(",")], floor=a.floor,
              tol=a.tol, keep=Path(a.keep) if a.keep else None)
    print(format_report(rep))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep["passed"] else 1
