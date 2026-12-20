#!/usr/bin/env python3
"""Exact parameter and shape model for NemotronH (Nemotron 3) checkpoints.

Reads a Hugging Face `config.json` of model_type `nemotron_h` (either the
`hybrid_override_pattern` form used by Nano/Super, or the `layers_block_type`
list used by Ultra) and prints:

  * the block pattern, in FlashProve's alphabet (M = Mamba-2, E = MoE,
    * = attention, - = dense MLP), and its grouping into FlashProve *layers*
    (one mixer, optionally followed by one half: see upstream spec/MIXED.md §1);
  * an exact parameter count per component, total, and active per token;
  * the widths that FlashProve's bf16 hybrid shape bounds (d_model, Mamba
    heads, latent, expert and shared hidden, longest inner product, ...),
    checked against the limits recorded in configs/flashprove-limits.json.

No third-party dependencies. The router's e_score_correction_bias (FP32) is
counted separately, as Hugging Face's `total_parameters` leaves it out.

Usage:
  python3 tools/nemotron_params.py CONFIG.json            # human-readable report
  python3 tools/nemotron_params.py CONFIG.json --json     # machine-readable
  python3 tools/nemotron_params.py CONFIG.json --check EXPECTED.json
  python3 tools/nemotron_params.py CONFIG.json --overlay fork/ultrawide-limits.json   # proposed bounds
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

LIMITS_FILE = Path(__file__).resolve().parent.parent / "configs" / "flashprove-limits.json"
BLOCK_LETTER = {"mamba": "M", "moe": "E", "attention": "*", "mlp": "-",
                # transformers >= 4.58 renames these in memory; accept both.
                "linear_attention": "M", "full_attention": "*"}


@dataclass
class Count:
    """Parameter counts keyed by component."""
    parts: dict[str, int] = field(default_factory=dict)

    def add(self, key: str, n: int) -> None:
        self.parts[key] = self.parts.get(key, 0) + n

    @property
    def total(self) -> int:
        return sum(self.parts.values())


def pattern(cfg: dict) -> str:
    if "hybrid_override_pattern" in cfg:
        return cfg["hybrid_override_pattern"]
    if "layers_block_type" in cfg:
        return "".join(BLOCK_LETTER[b] for b in cfg["layers_block_type"])
    raise ValueError("config has neither hybrid_override_pattern nor layers_block_type")


def mtp_pattern(cfg: dict) -> str:
    if "mtp_hybrid_override_pattern" in cfg:
        return cfg["mtp_hybrid_override_pattern"]
    if "mtp_layers_block_type" in cfg:
        return "".join(BLOCK_LETTER[b] for b in cfg["mtp_layers_block_type"])
    return ""


def flashprove_layers(pat: str) -> list[str]:
    """Group blocks into FlashProve layers: a mixer (M or *) and, if the next
    block is a half (E or -), that half too. A half with no mixer before it
    forms a layer of its own (a mixer-less layer, kinds = half only)."""
    layers: list[str] = []
    i = 0
    while i < len(pat):
        c = pat[i]
        if c in "M*" and i + 1 < len(pat) and pat[i + 1] in "E-":
            layers.append(pat[i:i + 2])
            i += 2
        else:
            layers.append(c)
            i += 1
    return layers


def sizes(cfg: dict) -> dict[str, int]:
    h = cfg["hidden_size"]
    mh, mhd = cfg["mamba_num_heads"], cfg["mamba_head_dim"]
    d_inner = mh * mhd
    g, n = cfg["n_groups"], cfg["ssm_state_size"]
    latent = cfg.get("moe_latent_size") or 0
    return {
        "d_model": h,
        "vocab": cfg["vocab_size"],
        "attn_heads": cfg["num_attention_heads"],
        "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"],
        "mamba_heads": mh,
        "mamba_head_dim": mhd,
        "mamba_d_inner": d_inner,
        "mamba_groups": g,
        "mamba_heads_per_group": mh // g,
        "mamba_norm_group_width": d_inner // g,
        "ssm_state": n,
        "conv_kernel": cfg["conv_kernel"],
        "mamba_in_proj_rows": 2 * d_inner + 2 * g * n + mh,
        "experts": cfg["n_routed_experts"],
        "top_k": cfg["num_experts_per_tok"],
        "latent": latent,
        "expert_hidden": cfg["moe_intermediate_size"],
        "shared_hidden": cfg["moe_shared_expert_intermediate_size"],
        "shared_experts": cfg["n_shared_experts"],
        "dense_hidden": cfg.get("intermediate_size", 0),
        # Longest inner product (accumulation length) of any matmul.
        "longest_inner_product": max(h, d_inner, cfg["moe_shared_expert_intermediate_size"],
                                     cfg["moe_intermediate_size"], latent or 0,
                                     cfg["num_attention_heads"] * cfg["head_dim"]),
    }


def count_block(kind: str, cfg: dict, c: Count, prefix: str) -> None:
    s = sizes(cfg)
    h = s["d_model"]
    c.add(f"{prefix}norms", h)  # the block's pre-norm
    if kind == "M":
        di, mh = s["mamba_d_inner"], s["mamba_heads"]
        conv_dim = di + 2 * s["mamba_groups"] * s["ssm_state"]
        c.add(f"{prefix}mamba", h * s["mamba_in_proj_rows"])                  # in_proj
        c.add(f"{prefix}mamba", conv_dim * s["conv_kernel"])                 # conv1d weight
        c.add(f"{prefix}mamba", conv_dim if cfg.get("use_conv_bias") else 0)  # conv1d bias
        c.add(f"{prefix}mamba", 3 * mh)                                      # A_log, D, dt_bias
        c.add(f"{prefix}mamba", di)                                          # gated group norm
        c.add(f"{prefix}mamba", di * h)                                      # out_proj
    elif kind == "*":
        q = s["attn_heads"] * s["head_dim"]
        kv = s["kv_heads"] * s["head_dim"]
        c.add(f"{prefix}attention", h * q + 2 * h * kv + q * h)
    elif kind == "E":
        e, lat = s["experts"], s["latent"]
        inner = lat if lat else h
        c.add(f"{prefix}router", e * h)
        c.add(f"{prefix}router_bias_fp32", e)
        if lat:
            c.add(f"{prefix}latent_proj", 2 * h * lat)
        c.add(f"{prefix}routed_experts", e * 2 * inner * s["expert_hidden"])
        c.add(f"{prefix}shared_experts", s["shared_experts"] * 2 * h * s["shared_hidden"])
    elif kind == "-":
        c.add(f"{prefix}dense_mlp", 2 * h * s["dense_hidden"])
    else:
        raise ValueError(f"unknown block {kind!r}")


def count(cfg: dict) -> dict:
    s = sizes(cfg)
    h, v = s["d_model"], s["vocab"]
    c = Count()
    c.add("embedding", v * h)
    for k in pattern(cfg):
        count_block(k, cfg, c, "")
    c.add("norms", h)  # final norm
    c.add("lm_head", 0 if cfg.get("tie_word_embeddings") else v * h)
    mtp = Count()
    mp = mtp_pattern(cfg)
    if mp:
        mtp.add("mtp_proj_and_norms", 2 * h * h + 3 * h)  # eh_proj, enorm, hnorm, final norm
        for k in mp:
            count_block(k, cfg, mtp, "mtp_")
    backbone = c.total
    backbone_no_bias = backbone - c.parts.get("router_bias_fp32", 0)
    stored_no_bias = backbone_no_bias + mtp.total - mtp.parts.get("mtp_router_bias_fp32", 0)
    # Active per token: everything but the routed experts that are not picked,
    # and not the embedding table (a lookup). lm_head counts.
    routed = c.parts.get("routed_experts", 0)
    picked = routed * s["top_k"] // s["experts"] if s["experts"] else 0
    active = backbone_no_bias - c.parts["embedding"] - routed + picked
    pat = pattern(cfg)
    layers = flashprove_layers(pat)
    return {
        "pattern": pat,
        "mtp_pattern": mp,
        "blocks": {"M": pat.count("M"), "E": pat.count("E"), "*": pat.count("*"), "-": pat.count("-"),
                   "total": len(pat)},
        "flashprove_layers": len(layers),
        "flashprove_layer_kinds": {k: layers.count(k) for k in sorted(set(layers))},
        "sizes": s,
        "parts": dict(sorted(c.parts.items())),
        "mtp_parts": dict(sorted(mtp.parts.items())),
        "backbone_params": backbone_no_bias,
        "mtp_params": mtp.total - mtp.parts.get("mtp_router_bias_fp32", 0),
        "stored_params_hf": stored_no_bias,
        "router_bias_fp32": c.parts.get("router_bias_fp32", 0) + mtp.parts.get("mtp_router_bias_fp32", 0),
        "active_params": active,
        "bf16_bytes_backbone": 2 * backbone_no_bias,
        "largest_layer_params": max(
            _layer_params(cfg, layer) for layer in layers),
    }


def _layer_params(cfg: dict, layer: str) -> int:
    c = Count()
    for k in layer:
        count_block(k, cfg, c, "")
    return c.total - c.parts.get("router_bias_fp32", 0)


def check_limits(report: dict, limits: dict) -> list[dict]:
    """Compare sizes against upstream bounds. Each limit: {key, min|max|max_exclusive|equals|multiple_of, where, level}."""
    out = []
    values = dict(report["sizes"])
    values["flashprove_layers"] = report["flashprove_layers"]
    values["largest_layer_params"] = report["largest_layer_params"]
    values["experts_x_max_hidden_latent"] = values["experts"] * max(values["expert_hidden"], values["latent"])
    values["experts_over_8_x_expert_hidden"] = values["experts"] // 8 * values["expert_hidden"]
    for lim in limits["limits"]:
        val = values.get(lim["key"])
        if val is None or (lim["key"] == "latent" and val == 0):
            continue  # unknown, or no latent experts, beside which the latent bounds don't apply
        ok = True
        if "min" in lim and val < lim["min"]:
            ok = False
        if "max" in lim and val > lim["max"]:
            ok = False
        if "max_exclusive" in lim and val >= lim["max_exclusive"]:
            ok = False
        if "equals" in lim and val != lim["equals"]:
            ok = False
        if "multiple_of" in lim and val % lim["multiple_of"]:
            ok = False
        out.append({**lim, "value": val, "ok": ok})
    return out


BOUND_KINDS = ("min", "max", "max_exclusive", "equals", "multiple_of")


def with_overlay(limits: dict, overlay: dict) -> dict:
    """The limits table with an overlay's changes: each change names an entry by key and level, and gives
    the bound kinds that replace the entry's own ("set") or that it drops ("drop"). A change that names no
    entry is refused, so an overlay cannot go stale silently. fork/ultrawide-limits.json is one."""
    out = [dict(lim) for lim in limits["limits"]]
    for change in overlay["changes"]:
        hits = [lim for lim in out if lim["key"] == change["key"] and lim["level"] == change["level"]]
        if len(hits) != 1:
            raise ValueError(f"overlay change {change['key']} [{change['level']}] names {len(hits)} entries, not one")
        lim = hits[0]
        for kind in change.get("drop", []):
            lim.pop(kind)
        lim.update(change.get("set", {}))
        lim["where"] = f"{change['where']} (was: {lim['where']})"
    return {**limits, "limits": out}


def human(report: dict, verdicts: list[dict]) -> str:
    b = 1e9
    lines = [
        f"pattern ({report['blocks']['total']} blocks: M={report['blocks']['M']} E={report['blocks']['E']} "
        f"*={report['blocks']['*']} -={report['blocks']['-']}):",
        f"  {report['pattern']}",
        f"MTP pattern: {report['mtp_pattern'] or '(none)'}",
        f"FlashProve layers (mixer + optional half): {report['flashprove_layers']} "
        f"{report['flashprove_layer_kinds']}",
        "",
        "parameters (backbone):",
    ]
    for k, n in report["parts"].items():
        lines.append(f"  {k:<22} {n:>18,}  {n / b:9.3f} B")
    lines += [
        f"  {'backbone':<22} {report['backbone_params']:>18,}  {report['backbone_params'] / b:9.3f} B",
        f"  {'mtp':<22} {report['mtp_params']:>18,}  {report['mtp_params'] / b:9.3f} B",
        f"  {'stored (HF total)':<22} {report['stored_params_hf']:>18,}  {report['stored_params_hf'] / b:9.3f} B",
        f"  {'active / token':<22} {report['active_params']:>18,}  {report['active_params'] / b:9.3f} B",
        f"  bf16 backbone bytes     {report['bf16_bytes_backbone'] / 1e12:.3f} TB",
        "",
        "sizes:",
    ]
    for k, v in report["sizes"].items():
        lines.append(f"  {k:<26} {v}")
    if verdicts:
        lines += ["", "against FlashProve bounds (configs/flashprove-limits.json):"]
        for v in verdicts:
            mark = "ok  " if v["ok"] else "OVER"
            bound = {k: v[k] for k in BOUND_KINDS if k in v}
            lines.append(f"  {mark} {v['key']:<34} {v['value']:>14,}  {bound}  [{v['level']}] {v['where']}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--limits", type=Path, default=LIMITS_FILE)
    ap.add_argument("--check", type=Path, help="expected JSON: every key given must match the report")
    ap.add_argument("--overlay", type=Path, help="proposed changes to the limits, e.g. fork/ultrawide-limits.json")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if cfg.get("model_type") != "nemotron_h":
        print(f"{args.config}: model_type {cfg.get('model_type')!r} is not nemotron_h", file=sys.stderr)
        return 2
    report = count(cfg)
    limits = json.loads(args.limits.read_text()) if args.limits.exists() else None
    if limits and args.overlay:
        limits = with_overlay(limits, json.loads(args.overlay.read_text()))
    verdicts = check_limits(report, limits) if limits else []
    report["limits"] = verdicts
    if args.check:
        expected = json.loads(args.check.read_text())
        bad = [f"{k}: expected {v!r}, got {report.get(k)!r}" for k, v in expected.items() if report.get(k) != v]
        for line in bad:
            print(line)
        print(f"nemotron_params --check: {len(expected)} keys, {len(bad)} mismatch(es)")
        return 1 if bad else 0
    print(json.dumps(report, indent=2) if args.json else human(report, verdicts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
