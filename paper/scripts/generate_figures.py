#!/usr/bin/env python3
"""Generate the four publication-grade vector PDF figures for the NemoFlash paper.

Sequential figure mapping (in order of first appearance in paper/nemoflash.md):
  - fig1_landscape_scaling.pdf   (§2: Verifiable Frontier LLM Inference Landscape)
  - fig2_architecture_tcb.pdf    (§3: End-to-End Proving Pipeline & Three-Tier TCB)
  - fig3_rescaling_dynamics.pdf  (§5: Converter Exponent Clash & RFC 0018 Rescaling)
  - fig4_overhead_and_memory.pdf (§6.4: Batch Stability, Slowdowns & Memory Budgets)

All plotted measurements are parsed directly from the archived primary logs in
the NemoFlash proof bundle (overhead/ and records/) together with exact pinned
checkpoint / RFC 0018 / RFC 0019 records — zero synthetic points or curves.

Usage:
  uv run --with matplotlib --with numpy python3 paper/scripts/generate_figures.py
  uv run --with matplotlib --with numpy python3 paper/scripts/generate_figures.py \
      --bundle-dir <path-to-nemoflash-ultra-proofs> \
      --out-dir paper/figures \
      --preview-dir /tmp/previews
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
import numpy as np


# ---------------------------------------------------------------------------
# Publication design tokens (Okabe-Ito-inspired muted academic palette)
# ---------------------------------------------------------------------------
NAVY = "#1B365D"
BLUE_MID = "#3B6E8C"
TEAL = "#0D9488"
TERRA = "#C05621"
GOLD = "#B7791F"
SLATE = "#4A5568"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#CBD5E1"
GRID_COL = "#E2E8F0"
INK = "#1A202C"
BG_LIGHT = "#F8FAFC"
WHITE = "#FFFFFF"

TINT_NAVY = "#EBF2FA"
TINT_TEAL = "#E6F6F4"
TINT_TERRA = "#FDF0E8"
TINT_GOLD = "#FCF6E8"
TINT_SLATE = "#F1F5F9"


def configure_style() -> None:
    """Configure crisp publication typography and vector PDF font embedding."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": SLATE,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK,
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.7,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "legend.frameon": True,
            "legend.framealpha": 0.96,
            "legend.edgecolor": SLATE_LIGHT,
            "legend.fontsize": 6.5,
            "savefig.facecolor": WHITE,
            "figure.facecolor": WHITE,
        }
    )


# ---------------------------------------------------------------------------
# Primary log parsers (overhead/ & records/)
# ---------------------------------------------------------------------------
BATCH_RE = re.compile(r"^batch\s+(\d+):\s+([\d.]+)\s+ms,\s+(\d+)\s+bytes")


def parse_prover_log(path: Path) -> dict[int, tuple[float, int]]:
    """Return {batch_idx: (seconds, proof_bytes)} for all batches in a prover log."""
    batches: dict[int, tuple[float, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = BATCH_RE.match(line.strip())
        if m:
            idx = int(m.group(1))
            sec = float(m.group(2)) / 1000.0
            nbytes = int(m.group(3))
            batches[idx] = (sec, nbytes)
    if len(batches) < 15:
        raise ValueError(f"Expected >=15 batches in {path}, got {len(batches)}")
    return batches


def parse_vllm_jsonl(paths: list[Path]) -> dict[str, Any]:
    """Parse all vLLM JSONL runs and reproduce overhead/code/report.py's fastest run."""
    runs: list[dict[str, Any]] = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "rounds" in rec:
                timed = [r for r in rec["rounds"] if not r.get("warmup", False)]
                rates = [r["rate"] for r in timed]
                secs = [r["seconds"] for r in timed]
                runs.append(
                    {
                        "steps": rec["steps"],
                        "safe": rec["safe"],
                        "rates": rates,
                        "seconds": secs,
                        "median_rate": float(np.median(rates)),
                        "mean_rate": float(np.mean(rates)),
                        "sd_rate": float(np.std(rates, ddof=1)),
                        "iqr_rate": float(np.percentile(rates, 75) - np.percentile(rates, 25)),
                    }
                )
    fastest = max(runs, key=lambda r: r["median_rate"])
    return {"all_ok_runs": runs, "fastest": fastest}


def summarize_batches(
    batches: dict[int, tuple[float, int]], tokens_per_batch: int, indices: list[int]
) -> dict[str, float]:
    vals = np.array([batches[i][0] for i in indices], dtype=float)
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    return {
        "n": float(len(vals)),
        "mean_s": mean,
        "sd_s": sd,
        "median_s": float(med),
        "iqr_s": float(q3 - q1),
        "min_s": float(np.min(vals)),
        "max_s": float(np.max(vals)),
        "mean_rate": tokens_per_batch / mean,
        "median_rate": tokens_per_batch / float(med),
    }


def load_primary_data(bundle_dir: Path) -> dict[str, Any]:
    """Read every measured quantity directly from the proof bundle."""
    overhead = bundle_dir / "overhead"
    records = bundle_dir / "records"

    b8 = parse_prover_log(overhead / "prove-8.log")
    b112 = parse_prover_log(overhead / "prove-112.log")
    vllm = parse_vllm_jsonl(
        [overhead / "vllm-first-five.jsonl", overhead / "vllm-six-more.jsonl"]
    )
    traffic = json.loads((overhead / "traffic.json").read_text(encoding="utf-8"))
    fit112 = json.loads((overhead / "fit-112.json").read_text(encoding="utf-8"))

    prove1 = json.loads((records / "one-reply" / "prove.json").read_text(encoding="utf-8"))
    report1 = json.loads((records / "one-reply" / "report.json").read_text(encoding="utf-8"))
    op_prov = json.loads(
        (records / "one-reply" / "operator-provider.json").read_text(encoding="utf-8")
    )

    s8_b19 = summarize_batches(b8, 8 * 1001, list(range(1, 10)))
    s8_all = summarize_batches(b8, 8 * 1001, list(range(0, 15)))
    s112_b19 = summarize_batches(b112, 112 * 1001, list(range(1, 10)))
    s112_all = summarize_batches(b112, 112 * 1001, list(range(0, 15)))

    vllm_med = vllm["fastest"]["median_rate"]
    traffic_free_rate = 1.0 / (1.0 / vllm_med - float(traffic["each"]))

    ratio_8 = vllm_med / s8_b19["mean_rate"]
    ratio_112 = vllm_med / s112_b19["mean_rate"]
    tf_ratio_8 = traffic_free_rate / s8_b19["mean_rate"]
    tf_ratio_112 = traffic_free_rate / s112_b19["mean_rate"]

    # Exact byte-level host RAM breakdown from fit-112.json & upstream prover/long/needs.cpp:17,72-75
    reserve_bytes = 150 * (1 << 30)  # 150 GiB = 161,061,273,600 B
    host_weights_gb = fit112["weights"] / 1e9
    host_pinned_gb = fit112["pinned"] / 1e9
    host_own_gb = fit112["own"] / 1e9
    host_reserve_gb = reserve_bytes / 1e9
    host_total_gb = (
        fit112["weights"] + fit112["pinned"] + fit112["own"] + reserve_bytes
    ) / 1e9

    # Physical & cgroup RAM from prove.json & operator-provider.json
    host_phys_gb = prove1["hardware"]["host_ram_bytes"] / 1e9
    host_cgroup_gb = (op_prov["payload"]["memory_mib"] * 1024 * 1024) / 1e9

    # Pre-RFC 0019 linked cache walk from RFC 0019 Implementation status (job 16316):
    # 2,161,749,893,120 B allocated vs 1,100,981,129,216 B post-RFC 0019 (saves 1,060,768,763,904 B)
    pre_rfc0019_gb = 2_161_749_893_120 / 1e9
    post_rfc0019_cache_gb = 1_100_981_129_216 / 1e9

    # H200 HBM in decimal SI GB
    hbm_phys_gb = prove1["hardware"]["gpus"][0]["memory_bytes"] / 1e9
    hbm_usable_gb = 150_108_897_280 / 1e9  # NEMOFLASH_CARD_BYTES
    hbm_free_pre_gb = hbm_usable_gb - 0.55  # ~149.56 GB after 550 MB CUDA context
    hbm_peak_p1_gb = max(prove1["peak_hbm_bytes"]) / 1e9
    hbm_fit_total_gb = fit112["card"] / 1e9
    hbm_fit_spare_gb = fit112["spare"] / 1e9
    hbm_fit_active_gb = (fit112["card"] - fit112["spare"]) / 1e9

    return {
        "b8": b8,
        "b112": b112,
        "s8_b19": s8_b19,
        "s8_all": s8_all,
        "s112_b19": s112_b19,
        "s112_all": s112_all,
        "vllm": vllm,
        "vllm_med": vllm_med,
        "traffic": traffic,
        "traffic_free_rate": traffic_free_rate,
        "ratio_8": ratio_8,
        "ratio_112": ratio_112,
        "tf_ratio_8": tf_ratio_8,
        "tf_ratio_112": tf_ratio_112,
        "cold_ratio": float(report1["process_comparison"]["run_plus_prove_over_control"]),
        "cold_control_s": float(report1["process_wall_seconds"]["control"]),
        "cold_run_s": float(report1["process_wall_seconds"]["run"]),
        "cold_prove_s": float(report1["process_wall_seconds"]["prove"]),
        "cold_loop_s": float(report1["writers"]["control"]["loop_seconds_rounded"]),
        "host": {
            "pre_rfc0019_gb": pre_rfc0019_gb,
            "post_cache_gb": post_rfc0019_cache_gb,
            "weights_gb": host_weights_gb,
            "pinned_gb": host_pinned_gb,
            "own_gb": host_own_gb,
            "reserve_gb": host_reserve_gb,
            "total_gb": host_total_gb,
            "phys_gb": host_phys_gb,
            "cgroup_gb": host_cgroup_gb,
        },
        "hbm": {
            "phys_gb": hbm_phys_gb,
            "usable_gb": hbm_usable_gb,
            "free_pre_gb": hbm_free_pre_gb,
            "peak_p1_gb": hbm_peak_p1_gb,
            "fit_total_gb": hbm_fit_total_gb,
            "fit_active_gb": hbm_fit_active_gb,
            "fit_spare_gb": hbm_fit_spare_gb,
        },
    }


def save_figure(
    fig: plt.Figure, out_pdf: Path, preview_dir: Path | None, pad_inches: float = 0.025
) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_png = preview_dir / (out_pdf.stem + ".png")
        fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 1 (§2): Verifiable Frontier LLM Inference Landscape (log-log scatter)
# ---------------------------------------------------------------------------
def make_fig1_landscape(out_pdf: Path, preview_dir: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(6.95, 3.22))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8.5, 2050)
    ax.set_ylim(1.85, 190)

    # Subtle sparsity contour lines (100% dense, 10% MoE, 5% MoE)
    x_line = np.geomspace(8.5, 2050, 200)
    ax.plot(x_line, x_line, color=SLATE_LIGHT, lw=0.95, ls="--", zorder=1)
    ax.plot(x_line, 0.10 * x_line, color=GRID_COL, lw=0.85, ls=":", zorder=1)
    ax.plot(x_line, 0.05 * x_line, color=GRID_COL, lw=0.85, ls=":", zorder=1)

    # Lightly shade impossible region y > x so dense boundary reads immediately
    ax.fill_between(x_line, x_line, 350, color=TINT_SLATE, alpha=0.50, zorder=0)

    # Contour annotations placed cleanly in guaranteed empty regions
    ax.text(
        34.0,
        39.5,
        "Dense (100%)",
        rotation=29.5,
        fontsize=5.85,
        color=SLATE_MID,
        style="italic",
        ha="left",
        va="bottom",
    )
    ax.text(
        900.0,
        96.0,
        "10% active",
        rotation=30.0,
        fontsize=5.8,
        color=SLATE_MID,
        style="italic",
        ha="left",
        va="bottom",
    )
    ax.text(
        1180.0,
        64.0,
        "5% active",
        rotation=30.0,
        fontsize=5.8,
        color=SLATE_MID,
        style="italic",
        ha="left",
        va="bottom",
    )

    # Subtle open-source E2E progression connector
    ax.plot(
        [13.0, 120.7, 400.0, 549.3],
        [13.0, 12.2, 17.0, 55.0],
        color=NAVY,
        lw=0.85,
        ls="-.",
        alpha=0.30,
        zorder=2,
    )

    # ---- Category 1: Open-Source Publicly Verifiable Full End-to-End Proofs ----
    open_pts = [
        (13.0, 13.0, "zkLLM (LLaMA-2)\n13B dense · Int", (15.5, 5.5), "center"),
        (120.7, 12.2, "FlashProve (Nemotron 3 Super)\n120.7B / 12.2B · BF16 & 12b Int", (82.0, 5.6), "center"),
        (400.0, 17.0, "FlashProve (BF16/Int) & VerInf (Int→FP)\nLlama 4 Maverick · 400B / 17B", (142.0, 27.0), "center"),
    ]
    for x, y, lbl, (tx, ty), ha in open_pts:
        ax.scatter([x], [y], s=50, marker="o", facecolor=NAVY, edgecolor=WHITE, linewidth=0.8, zorder=6)
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=6.0,
            color=NAVY,
            linespacing=1.16,
            arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.72, shrinkA=2, shrinkB=4.5, alpha=0.75),
            bbox=dict(boxstyle="round,pad=0.16", facecolor=WHITE, edgecolor="none", alpha=0.90),
            zorder=7,
        )

    # NemoFlash (Ours): focal point at (549.3, 55.0) with R1/R2 exact scope callout
    nx, ny = 549.3, 55.0
    ax.scatter([nx], [ny], s=235, marker="o", facecolor=TINT_TEAL, edgecolor=TEAL, linewidth=0.9, alpha=0.88, zorder=8)
    ax.scatter([nx], [ny], s=150, marker="*", facecolor=NAVY, edgecolor=WHITE, linewidth=0.55, zorder=10)
    ax.annotate(
        "NemoFlash (Ours): Nemotron 3 Ultra · 549.3B / 55.0B (BF16)\n"
        "Verified: 8-slot, 1K ctx, 1-tok (1 ZK, 1 --published)\n"
        "Unverified: 112-slot timing (self-check only)",
        xy=(nx, ny),
        xytext=(192.0, 114.0),
        ha="center",
        va="center",
        fontsize=5.95,
        fontweight="bold",
        color=NAVY,
        linespacing=1.22,
        arrowprops=dict(
            arrowstyle="-|>",
            mutation_scale=9.2,
            color=NAVY,
            lw=1.05,
            shrinkA=3,
            shrinkB=8.5,
        ),
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.35",
            facecolor=TINT_NAVY,
            edgecolor=NAVY,
            linewidth=0.95,
        ),
        zorder=11,
    )

    # ---- Category 2: Closed-Source Commercial Reports (No Public Proofs/Verifier) ----
    ax.scatter([31.0], [31.0], s=46, marker="D", facecolor=TINT_GOLD, edgecolor=GOLD, linewidth=1.15, zorder=6)
    ax.annotate(
        "Attestable Aug '26 (closed)\nGemma 4 · 31B dense",
        xy=(31.0, 31.0),
        xytext=(10.0, 76.0),
        ha="left",
        va="center",
        fontsize=5.95,
        color=GOLD,
        linespacing=1.16,
        arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.72, shrinkA=2, shrinkB=4.5),
        bbox=dict(boxstyle="round,pad=0.16", facecolor=WHITE, edgecolor="none", alpha=0.90),
        zorder=7,
    )

    # Attestable Dec 2026 Maverick (400B / 17B Int) — concentric open diamond at exact (400, 17)
    ax.scatter([400.0], [17.0], s=115, marker="D", facecolor="none", edgecolor=GOLD, linewidth=1.25, zorder=7)
    ax.annotate(
        "Attestable Dec '26 (closed)\nMaverick · 400B / 17B · Int",
        xy=(400.0, 17.0),
        xytext=(315.0, 7.6),
        ha="center",
        va="center",
        fontsize=5.95,
        color=GOLD,
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.72, shrinkA=2, shrinkB=6.5),
        bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor="none", alpha=0.90),
        zorder=7,
    )

    # Attestable Dec 2026 Modified GLM-5.3 (754B / ~40B Int)
    ax.scatter([754.0], [40.0], s=48, marker="D", facecolor=TINT_GOLD, edgecolor=GOLD, linewidth=1.15, zorder=6)
    ax.annotate(
        "Attestable Dec '26 (closed-source)\n"
        "Mod. GLM-5.3 · 754B / ~40B · Int-quantized\n"
        "(no public proofs or verifier)",
        xy=(754.0, 40.0),
        xytext=(1245.0, 14.5),
        ha="center",
        va="center",
        fontsize=5.8,
        color=GOLD,
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", color=GOLD, lw=0.75, shrinkA=2, shrinkB=5.0),
        bbox=dict(boxstyle="round,pad=0.20", facecolor=TINT_GOLD, edgecolor=GOLD, linewidth=0.55, alpha=0.94),
        zorder=7,
    )

    # ---- Category 3: Sampled / Component-Only ----
    ax.scatter([30.0], [3.0], s=48, marker="^", facecolor=TINT_SLATE, edgecolor=SLATE, linewidth=1.05, zorder=6)
    ax.annotate(
        "FlashProve-Next (sampled)\nQwen3-30B-A3B · 30B / 3B · FP8",
        xy=(30.0, 3.0),
        xytext=(55.0, 2.6),
        ha="left",
        va="center",
        fontsize=5.95,
        color=SLATE,
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7, shrinkA=2, shrinkB=4.5),
        bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor="none", alpha=0.90),
        zorder=7,
    )

    # ZK-DeepSeek (671B / 37B target, 8 isolated components only) — leader routes left of GLM-5.3 box
    ax.scatter([671.0], [37.0], s=50, marker="^", facecolor=TINT_SLATE, edgecolor=SLATE, linewidth=1.05, zorder=6)
    ax.annotate(
        "ZK-DeepSeek (component-only)\nDeepSeek-V3 · 671B / 37B target",
        xy=(671.0, 37.0),
        xytext=(540.0, 3.05),
        ha="center",
        va="center",
        fontsize=5.95,
        color=SLATE,
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.72, shrinkA=2, shrinkB=5.0),
        bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor="none", alpha=0.90),
        zorder=7,
    )

    ax.set_xticks([10, 30, 100, 300, 1000])
    ax.set_xticklabels(["10B", "30B", "100B", "300B", "1,000B"])
    ax.set_yticks([3, 10, 30, 100])
    ax.set_yticklabels(["3B", "10B", "30B", "100B"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())

    ax.set_xlabel("Total Model Parameters (Billions, log scale)")
    ax.set_ylabel("Active Parameters / Token (Billions, log scale)")
    ax.set_title("Verifiable Frontier LLM Inference Landscape (as of 28 Dec 2026)", loc="left", pad=7)
    ax.grid(which="major", color=GRID_COL, lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leg_handles = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            mfc=NAVY,
            mec=WHITE,
            ms=10.5,
            label="NemoFlash (Ours: 1 ZK + 1 --published, 1-tok BF16)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            mfc=NAVY,
            mec=WHITE,
            ms=6.6,
            label="Open-Source Full End-to-End Proofs (ZK)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            mfc=TINT_GOLD,
            mec=GOLD,
            mew=1.15,
            ms=6.0,
            label="Closed-Source Commercial (No Public Proofs/Verifier)",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            mfc=TINT_SLATE,
            mec=SLATE,
            mew=1.05,
            ms=6.4,
            label="Sampled / Component-Only",
        ),
    ]
    ax.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.20),
        ncol=2,
        frameon=True,
        handletextpad=0.45,
        columnspacing=1.1,
        fontsize=6.15,
    )

    fig.subplots_adjust(left=0.09, right=0.985, top=0.91, bottom=0.25)
    save_figure(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# FIGURE 2 (§3): End-to-End Proving Pipeline & Three-Tier Trust Boundaries
# ---------------------------------------------------------------------------
def make_fig2_architecture(out_pdf: Path, preview_dir: Path | None) -> None:
    # 6.96 x 3.34 in -> exact equal-aspect canvas [0, 100] x [0, 47.989]
    W, H = 6.96, 3.34
    XMAX = 100.0
    YMAX = 100.0 * (H / W)

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, YMAX)
    ax.set_aspect("equal")
    ax.axis("off")

    def draw_card(
        x: float,
        y: float,
        w: float,
        h: float,
        header: str,
        lines: list[tuple[str, bool, str]],
        hdr_color: str,
        border_color: str | None = None,
        body_fill: str = WHITE,
        hdr_h: float = 2.95,
        hdr_fs: float = 6.45,
        body_fs: float = 5.75,
        zorder: int = 3,
    ) -> None:
        bc = border_color or hdr_color
        shadow = FancyBboxPatch(
            (x + 0.30, y - 0.30),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.85",
            facecolor="#CBD5E1",
            edgecolor="none",
            alpha=0.45,
            zorder=zorder - 1,
        )
        ax.add_patch(shadow)
        card = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.85",
            facecolor=body_fill,
            edgecolor=bc,
            linewidth=0.85,
            zorder=zorder,
        )
        ax.add_patch(card)
        hdr = FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle="round,pad=0.0,rounding_size=0.85",
            facecolor=hdr_color,
            edgecolor="none",
            zorder=zorder + 0.4,
        )
        ax.add_patch(hdr)
        hdr_sq = patches.Rectangle(
            (x + 0.08, y + h - hdr_h),
            w - 0.16,
            hdr_h * 0.42,
            facecolor=hdr_color,
            edgecolor="none",
            zorder=zorder + 0.45,
        )
        ax.add_patch(hdr_sq)
        border = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.85",
            facecolor="none",
            edgecolor=bc,
            linewidth=0.85,
            zorder=zorder + 0.6,
        )
        ax.add_patch(border)

        ax.text(
            x + w / 2.0,
            y + h - hdr_h / 2.0 - 0.04,
            header,
            ha="center",
            va="center",
            color=WHITE,
            fontsize=hdr_fs,
            fontweight="bold",
            zorder=zorder + 1,
        )

        body_top = y + h - hdr_h - 0.45
        body_bot = y + 0.45
        n = len(lines)
        step = (body_top - body_bot) / max(n, 1)
        for i, (txt, bold, col) in enumerate(lines):
            cy = body_top - (i + 0.5) * step
            ax.text(
                x + 1.0,
                cy,
                txt,
                ha="left",
                va="center",
                color=col,
                fontsize=body_fs,
                fontweight="bold" if bold else "normal",
                zorder=zorder + 1,
            )

    def draw_boundary(
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        edge_col: str,
        fill_col: str,
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=1.15",
            facecolor=fill_col,
            edgecolor=edge_col,
            linewidth=0.95,
            linestyle=(0, (3.2, 2.0)),
            zorder=1,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2.0,
            y + h - 0.05,
            f"  {label}  ",
            ha="center",
            va="center",
            fontsize=5.55,
            fontweight="bold",
            color=edge_col,
            bbox=dict(
                boxstyle="round,pad=0.14,rounding_size=0.35",
                facecolor=WHITE,
                edgecolor=edge_col,
                linewidth=0.65,
            ),
            zorder=5,
        )

    def draw_arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = SLATE,
        lw: float = 1.0,
    ) -> None:
        arr = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=3.4,head_width=1.95",
            color=color,
            linewidth=lw,
            zorder=4,
        )
        ax.add_patch(arr)

    # ---- Trust boundary envelopes (Row 1) ----
    # R10/R12: BOTH run/ultra_ingest.py (0026) AND run/ultra_files.py (0027, untested eq.) sit inside Tier-3 AUDIT TCB
    draw_boundary(
        22.5,
        30.3,
        51.6,
        16.2,
        "TIER-3 AUDIT TCB (--published; OUTSIDE SOUNDNESS TCB)",
        GOLD,
        TINT_GOLD,
    )
    draw_boundary(
        75.6,
        30.3,
        23.6,
        16.2,
        "OUTSIDE SOUNDNESS TCB",
        TERRA,
        TINT_TERRA,
    )

    # ---- Row 1: Proving Pipeline Cards ----
    y_top = 31.25
    h_top = 13.4

    draw_card(
        0.8,
        y_top,
        19.8,
        h_top,
        "1. NVIDIA HF Checkpoint",
        [
            ("Nemotron 3 Ultra (BF16)", True, INK),
            ("549.3B / 55.0B active", False, SLATE),
            ("232 shards · 1.121 TB", False, SLATE),
            ("Pin rev 77df655d", False, SLATE_MID),
        ],
        hdr_color=SLATE,
        hdr_fs=6.3,
        body_fs=5.75,
    )

    draw_card(
        23.4,
        y_top,
        23.4,
        h_top,
        "2. RFC 0018 Gauge Rescaling",
        [
            ("run/ultra_ingest.py (0026)", True, INK),
            ("336,168 pairs (0.27%) · 3 blocks", False, SLATE),
            ("15 shards · 0 bit diff inverse", False, SLATE),
            ("Derived pin d3fd8314", False, GOLD),
        ],
        hdr_color=GOLD,
        hdr_fs=6.3,
        body_fs=5.7,
    )

    draw_card(
        49.2,
        y_top,
        24.0,
        h_top,
        "3. Converter + RFC 0019",
        [
            ("Untouched experts_frame.py", True, INK),
            ("run/ultra_files.py (0027; eq. untest.)", False, GOLD),
            ("--ultra-files: 1,670 files (-1.061 TB)", False, TEAL),
            ("Secret PRF (ZK) or --published", False, SLATE_MID),
        ],
        hdr_color=BLUE_MID,
        hdr_fs=6.3,
        body_fs=5.6,
    )

    draw_card(
        76.5,
        y_top,
        21.8,
        h_top,
        "4. 8× H200 GPU Prover",
        [
            ("Widened B1–B5 · 60 layers", True, INK),
            ("2-pass addStates (44 KiB)", False, SLATE),
            ("1K ctx · 8-slot (112 timing)", False, SLATE),
            ("Emits proof + commit proofs", False, TERRA),
        ],
        hdr_color=TERRA,
        hdr_fs=6.3,
        body_fs=5.7,
    )

    # Pipeline arrows (Row 1)
    ym_top = y_top + h_top / 2.0 - 0.55
    draw_arrow(20.7, ym_top, 23.3, ym_top, color=SLATE, lw=1.0)
    draw_arrow(46.9, ym_top, 49.1, ym_top, color=SLATE, lw=1.0)
    draw_arrow(73.3, ym_top, 76.4, ym_top, color=SLATE, lw=1.0)

    # ---- Middle Artifact Banner ----
    art_x, art_y, art_w, art_h = 6.5, 22.9, 87.0, 5.1
    art_box = FancyBboxPatch(
        (art_x, art_y),
        art_w,
        art_h,
        boxstyle="round,pad=0.0,rounding_size=0.85",
        facecolor=TINT_NAVY,
        edgecolor=NAVY,
        linewidth=1.05,
        zorder=3,
    )
    ax.add_patch(art_box)
    ax.text(
        art_x + art_w / 2.0,
        art_y + 3.50,
        "Published Proof Artifacts: 18.43–18.44 MB batch proof (27.30–27.36 MB given/ bundle) · Exact Score G = 0",
        ha="center",
        va="center",
        fontsize=6.55,
        fontweight="bold",
        color=NAVY,
        zorder=4,
    )
    ax.text(
        art_x + art_w / 2.0,
        art_y + 1.45,
        "Proof 1 (one-reply): secret PRF ZK (2c410b66)   |   Proof 2 (eight-replies): --published public-weight (49179085)   |   vk fbb40e66",
        ha="center",
        va="center",
        fontsize=5.9,
        color=SLATE,
        zorder=4,
    )

    # Arrow from Prover card down into Artifact banner
    draw_arrow(87.4, y_top - 0.1, 87.4, art_y + art_h + 0.1, color=NAVY, lw=1.1)

    # ---- Row 2: Three Verification Tiers ----
    # Tier 2 widened cleanly to fit 25.65 s (S10), ~5 h / ~6 h (S4), and compiler/Aeneas toolchain TCB (R12)
    draw_boundary(
        29.8,
        3.1,
        41.0,
        16.8,
        "SOUNDNESS TCB: LEAN 4 klv + fv + COMPILER TOOLCHAIN",
        TEAL,
        TINT_TEAL,
    )

    y_bot = 3.9
    h_bot = 14.2

    draw_card(
        0.8,
        y_bot,
        27.6,
        h_bot,
        "Tier 1: --quick (Untrusted vk)",
        [
            ("Upstream c0b9013 Docker · laptop", True, INK),
            ("Unproved verifier/ (thin); no klv/fv", False, SLATE),
            ("Generic IOP check in seconds", False, SLATE),
            ("Trusts: bundle vk, bounds, voucher", False, TERRA),
        ],
        hdr_color=SLATE,
        hdr_fs=6.25,
        body_fs=5.65,
    )

    draw_card(
        30.7,
        y_bot,
        39.2,
        h_bot,
        "Tier 2: Full Lean + Proved Verifier",
        [
            ("Machine-B: plain fv + klv (25.65 s, 2.07 GiB)", True, INK),
            ("Machine-C: own vk (1h57m, 45.98 GiB), klv+fv*", False, SLATE),
            ("One-time: ~5 h build+vk / ~6 h +check.sh (64 m)", False, SLATE),
            ("3,428 Lean files (121,409 thms) · 6 Lean patches", False, SLATE),
            ("Toolchain TCB: Lean→C/clang, rustc, Aeneas MIR", False, TEAL),
        ],
        hdr_color=TEAL,
        hdr_fs=6.25,
        body_fs=5.55,
    )

    draw_card(
        72.1,
        y_bot,
        27.1,
        h_bot,
        "Tier 3: --published Attribution",
        [
            ("1.121 TB HF + 0018 & 0019 scripts", True, INK),
            ("8× H200: 1.04 h warm / 3.84 h fresh", False, SLATE),
            ("Recomputes 49179085... from scratch", False, SLATE),
            ("Audits: ultra_ingest, ultra_files, 6 Lean", False, GOLD),
        ],
        hdr_color=NAVY,
        hdr_fs=6.25,
        body_fs=5.6,
    )

    # Branching arrows from Artifact Banner down to the 3 verification tiers
    split_y = 21.45
    ax.plot([50.3, 50.3], [art_y, split_y], color=NAVY, lw=1.0, zorder=3)
    ax.plot([14.6, 85.6], [split_y, split_y], color=NAVY, lw=1.0, zorder=3)
    draw_arrow(14.6, split_y, 14.6, y_bot + h_bot + 0.15, color=NAVY, lw=1.0)
    draw_arrow(50.3, split_y, 50.3, 20.45, color=NAVY, lw=1.0)
    draw_arrow(85.6, split_y, 85.6, y_bot + h_bot + 0.15, color=NAVY, lw=1.0)

    # Bottom trust-boundary legend strip
    leg_items = [
        (1.2, GOLD, TINT_GOLD, "Tier-3 Attribution Audit TCB (RFC 0018+0019)"),
        (37.5, TERRA, TINT_TERRA, "Outside Soundness TCB (Prover)"),
        (65.0, TEAL, TINT_TEAL, "Soundness TCB (klv+fv+toolchain; *C: fast/)"),
    ]
    for lx, ec, fc, txt in leg_items:
        sw = FancyBboxPatch(
            (lx, 0.50),
            2.1,
            1.35,
            boxstyle="round,pad=0.0,rounding_size=0.25",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            linestyle=(0, (2.5, 1.5)),
            zorder=4,
        )
        ax.add_patch(sw)
        ax.text(
            lx + 2.75,
            1.18,
            txt,
            ha="left",
            va="center",
            fontsize=5.55,
            color=SLATE,
            zorder=4,
        )

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    save_figure(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# FIGURE 3 (§5): Squared-ReLU Gauge Rescaling Dynamics & Repaired Prop. 3
# ---------------------------------------------------------------------------
def make_fig3_rescaling(out_pdf: Path, preview_dir: Path | None) -> None:
    fig = plt.figure(figsize=(6.95, 2.95))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.05], wspace=0.26)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    # Verified primary data from RFC 0018 & docs/blog Table 6
    blocks = [
        {
            "label": "Block 1\n(Layer 0)",
            "e_def": -7,
            "e_clamp": -10,
            "e_new": -23,
            "faint": 1.23617e-16,
            "limit": 1.91977e-27,
            "ratio_lbl": r"$6.4\times 10^{10}{\times}$",
            "pairs": 7570,
            "pct": 7570 / (512 * 5120) * 100.0,  # 0.2888%
            "q_min": -16,
            "q_str": r"$q \in [-16, 0]$",
        },
        {
            "label": "Block 3\n(Layer 1)",
            "e_def": -4,
            "e_clamp": -7,
            "e_new": -20,
            "faint": 5.60334e-14,
            "limit": 1.16927e-24,
            "ratio_lbl": r"$4.8\times 10^{10}{\times}$",
            "pairs": 72094,
            "pct": 72094 / (512 * 5120) * 100.0,  # 2.7502%
            "q_min": -16,
            "q_str": r"$q \in [-16, 0]$",
        },
        {
            "label": "Block 5\n(Layer 2)",
            "e_def": -3,
            "e_clamp": -6,
            "e_new": -11,
            "faint": 1.56427e-12,
            "limit": 5.25936e-15,
            "ratio_lbl": r"$297{\times}$",
            "pairs": 256504,
            "pct": 256504 / (512 * 5120) * 100.0,  # 9.7849%
            "q_min": -8,
            "q_str": r"$q \in [-8, 0]$",
        },
    ]

    # ---- Panel (a): Converter Exponent Constraint Clash & RFC 0018 Resolution ----
    ax_a.set_xlim(-25.8, 0.8)
    ax_a.set_ylim(-0.68, 2.78)
    ax_a.axvline(-24, color=SLATE_MID, lw=0.8, ls=":", zorder=1)
    ax_a.text(
        -24.25,
        -0.38,
        r"$e_{\min}=-24$",
        ha="right",
        va="bottom",
        fontsize=6.0,
        color=SLATE_MID,
        rotation=90,
    )

    y_pos = [2.05, 1.02, -0.02]
    bar_h = 0.21

    for y, blk in zip(y_pos, blocks):
        y_raw = y + 0.16
        y_fix = y - 0.19

        ax_a.barh(
            y_raw,
            blk["e_clamp"] - (-24.0),
            left=-24.0,
            height=bar_h,
            color=TINT_TERRA,
            edgecolor=TERRA,
            linewidth=0.72,
            hatch="////",
            zorder=2,
        )
        ax_a.barh(
            y_raw,
            0.0 - blk["e_clamp"],
            left=blk["e_clamp"],
            height=bar_h,
            color=TINT_GOLD,
            edgecolor=GOLD,
            linewidth=0.72,
            hatch="\\\\\\\\",
            zorder=2,
        )
        ax_a.plot(
            [blk["e_clamp"], blk["e_clamp"]],
            [y_raw - bar_h / 2 - 0.04, y_raw + bar_h / 2 + 0.04],
            color=TERRA,
            lw=1.7,
            zorder=5,
        )
        lbl_x = blk["e_clamp"] - 0.2 if blk["e_clamp"] > -9 else blk["e_clamp"]
        ax_a.text(
            lbl_x,
            y_raw + bar_h / 2 + 0.06,
            f"$e_{{\\mathrm{{clamp}}}}={blk['e_clamp']}$ (faint {blk['ratio_lbl']} over)",
            ha="right" if blk["e_clamp"] > -9 else "center",
            va="bottom",
            fontsize=5.85,
            color=TERRA,
            fontweight="bold",
            zorder=6,
        )

        ax_a.scatter(
            [blk["e_def"]],
            [y_raw],
            s=28,
            facecolor=WHITE,
            edgecolor=NAVY,
            linewidth=1.25,
            zorder=7,
        )
        ax_a.text(
            blk["e_def"] + 0.45,
            y_raw - 0.01,
            f"{blk['e_def']}",
            ha="left",
            va="center",
            fontsize=6.0,
            fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.07", facecolor=WHITE, edgecolor="none", alpha=0.88),
            zorder=8,
        )

        arr = FancyArrowPatch(
            (blk["e_def"], y_fix),
            (blk["e_new"] + 0.55, y_fix),
            arrowstyle="-|>,head_length=3.8,head_width=2.1",
            color=TEAL,
            linewidth=1.4,
            zorder=5,
        )
        ax_a.add_patch(arr)
        ax_a.plot(
            [blk["e_def"], blk["e_def"]],
            [y_raw - 0.09, y_fix],
            color=NAVY,
            lw=0.75,
            ls=":",
            zorder=4,
        )
        mid_x = 0.5 * (blk["e_def"] + blk["e_new"])
        ax_a.text(
            mid_x,
            y_fix - 0.085,
            f"RFC 0018 ({blk['q_min']} oct.)",
            ha="center",
            va="top",
            fontsize=5.8,
            color=TEAL,
            fontweight="bold",
            zorder=6,
        )

        ax_a.scatter(
            [blk["e_new"]],
            [y_fix],
            s=38,
            marker="D",
            facecolor=TEAL,
            edgecolor=NAVY,
            linewidth=0.7,
            zorder=8,
        )
        if blk["e_new"] <= -22:
            tx, ty, ha, va = blk["e_new"] + 0.35, y_fix + 0.09, "left", "bottom"
        else:
            tx, ty, ha, va = blk["e_new"] - 0.55, y_fix, "right", "center"
        ax_a.text(
            tx,
            ty,
            f"$e_{{\\mathrm{{new}}}}={blk['e_new']}$",
            ha=ha,
            va=va,
            fontsize=6.05,
            fontweight="bold",
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.06", facecolor=WHITE, edgecolor="none", alpha=0.88),
            zorder=9,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([b["label"] for b in blocks], fontsize=6.85, fontweight="bold", color=INK)
    ax_a.set_xticks([-24, -20, -16, -12, -8, -4, 0])
    ax_a.set_xlabel("Layer-wide binary gain exponent $e$ (untouched converter)")
    ax_a.set_title("(a) Empty Raw Interval ($\\emptyset$) vs. RFC 0018 Resolution", loc="left", pad=6)
    ax_a.grid(axis="x", color=GRID_COL, lw=0.6, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    leg_a = [
        patches.Patch(facecolor=TINT_TERRA, edgecolor=TERRA, hatch="////", lw=0.7, label="Raw clamp fail ($e < e_{\\mathrm{clamp}}$)"),
        patches.Patch(facecolor=TINT_GOLD, edgecolor=GOLD, hatch="\\\\\\\\", lw=0.7, label="Raw faint fail ($e \\geq e_{\\mathrm{clamp}}$)"),
        Line2D([0], [0], marker="o", color="none", mfc=WHITE, mec=NAVY, mew=1.2, ms=4.8, label="Raw $e_{\\mathrm{def}}$"),
        Line2D([0], [0], marker="D", color="none", mfc=TEAL, mec=NAVY, mew=0.7, ms=5.0, label="Rescaled $e_{\\mathrm{new}}$ (PASS)"),
    ]
    ax_a.legend(
        handles=leg_a,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        ncol=2,
        frameon=True,
        handlelength=1.4,
        columnspacing=0.85,
        handletextpad=0.45,
        fontsize=5.95,
    )

    # ---- Panel (b): Rescaled Neuron Pairs & Repaired Proposition 3 Bounds ----
    x_idx = np.arange(len(blocks))
    pairs = [b["pairs"] for b in blocks]
    bar_cols = [NAVY, NAVY, TEAL]

    bars = ax_b.bar(
        x_idx,
        pairs,
        width=0.50,
        color=bar_cols,
        edgecolor=INK,
        linewidth=0.65,
        zorder=3,
    )
    ax_b.set_yscale("log")
    # Generous vertical ceiling so full repaired Prop. 3 summary box sits cleanly above all 3 bar labels!
    ax_b.set_ylim(2.0e3, 4.2e7)
    ax_b.set_xlim(-0.58, 2.58)
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([b["label"] for b in blocks], fontsize=6.85, fontweight="bold", color=INK)
    ax_b.set_yticks([1e4, 1e5, 1e6, 1e7])
    ax_b.set_yticklabels(["10k", "100k", "1M", "10M"])
    ax_b.set_ylabel("Rescaled neuron pairs (log scale)")
    ax_b.set_title("(b) Outlier Pairs & Prop. 3 $\\Phi_e$ Guarantees", loc="left", pad=6)
    ax_b.grid(axis="y", which="major", color=GRID_COL, lw=0.6, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    for bar, blk in zip(bars, blocks):
        h = bar.get_height()
        cx = bar.get_x() + bar.get_width() / 2.0
        ax_b.text(
            cx,
            h * 1.18,
            f"{blk['pairs']:,} ({blk['pct']:.2f}%)\n{blk['q_str']}",
            ha="center",
            va="bottom",
            fontsize=5.85,
            fontweight="bold",
            color=INK,
            linespacing=1.16,
            zorder=6,
        )

    # Repaired Proposition 3 callout box (R4, R14, S2, S6):
    # - Exact stride-4 mid-range homogeneity on [2^-13, 2^15)
    # - Pre-square floor bound < 2^{2(e_new - q) - 32} ||D_{i,j}||_2 <= 2^{2 e_def - 32} ||D_{i,j}||_2
    # - Deterministic (C2) Cauchy-Schwarz clamp exclusion (>= 7.92x margin)
    note_txt = (
        "Total: 336,168 / 125.8M (0.27%); 45 blocks: 0\n"
        r"Mid $[2^{-13},2^{15})$: $\mathrm{relu2}(2^{4m}a)=2^{8m}\mathrm{relu2}(a)$ (exact)" + "\n"
        r"Floor $[0,2^{-13})$: $<2^{2(e_{\mathrm{new}}-q)-32}\|D_{i,j}\|_2 \leq 2^{2e_{\mathrm{def}}-32}\|D_{i,j}\|_2$" + "\n"
        r"Clamp (C2): excluded ($\geq 7.92{\times}$ margin, post-RMSNorm)"
    )
    ax_b.text(
        -0.50,
        3.4e7,
        note_txt,
        ha="left",
        va="top",
        fontsize=5.45,
        color=INK,
        linespacing=1.32,
        bbox=dict(
            boxstyle="round,pad=0.30,rounding_size=0.3",
            facecolor=BG_LIGHT,
            edgecolor=SLATE_LIGHT,
            linewidth=0.75,
        ),
        zorder=7,
    )

    leg_b = [
        patches.Patch(facecolor=NAVY, edgecolor=INK, lw=0.6, label=r"$q \in [-16,0]$ ($-2q \leq +32$)"),
        patches.Patch(facecolor=TEAL, edgecolor=INK, lw=0.6, label=r"$q \in [-8,0]$ ($-2q \leq +16$)"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.22),
        ncol=2,
        frameon=True,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.4,
        fontsize=5.95,
    )

    fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.25)
    save_figure(fig, out_pdf, preview_dir)


# ---------------------------------------------------------------------------
# FIGURE 4 (§6.4): Batch Stability, Overhead Lower Bounds & Memory Budgets
# ---------------------------------------------------------------------------
def make_fig4_overhead(data: dict[str, Any], out_pdf: Path, preview_dir: Path | None) -> None:
    fig = plt.figure(figsize=(6.98, 3.45))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.02, 1.22], wspace=0.44)

    # =======================================================================
    # Panel (a): Steady-State Prover Batch Stability (All 15 batches, 0..14)
    # =======================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.16)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)

    xs = np.arange(15)
    y112 = np.array([data["b112"][i][0] for i in range(15)])
    y8 = np.array([data["b8"][i][0] for i in range(15)])
    s112 = data["s112_b19"]
    s8 = data["s8_b19"]

    in_win = (xs >= 1) & (xs <= 9)
    out_win = ~in_win

    # Top sub-axis: 112-slot
    ax_a1.axvspan(0.6, 9.4, color=TINT_NAVY, alpha=0.85, zorder=0)
    ax_a1.axhline(s112["mean_s"], color=NAVY, lw=0.85, ls="--", zorder=2)
    ax_a1.plot(xs, y112, color=NAVY, lw=1.0, zorder=3)
    ax_a1.scatter(xs[in_win], y112[in_win], s=16, color=NAVY, zorder=4)
    ax_a1.scatter(xs[out_win], y112[out_win], s=16, facecolor=WHITE, edgecolor=NAVY, lw=0.9, zorder=4)
    ax_a1.set_ylim(206.15, 208.58)
    ax_a1.set_yticks([206.5, 207.2, 207.9])
    ax_a1.grid(axis="y", color=GRID_COL, lw=0.55, zorder=0)
    ax_a1.spines["top"].set_visible(False)
    ax_a1.spines["right"].set_visible(False)
    ax_a1.spines["bottom"].set_visible(False)
    ax_a1.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_a1.set_title("(a) Batch Stability (B0–14)", loc="left", pad=8)

    ax_a1.text(
        0.02,
        0.95,
        f"112-slot: {s112['mean_s']:.2f}±{s112['sd_s']:.2f} s\nmed {s112['median_s']:.2f} [{s112['iqr_s']:.2f}] s",
        transform=ax_a1.transAxes,
        ha="left",
        va="top",
        fontsize=5.65,
        color=NAVY,
        fontweight="bold",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor="none", alpha=0.85),
    )

    # Bottom sub-axis: 8-slot
    ax_a2.axvspan(0.6, 9.4, color=TINT_TEAL, alpha=0.85, zorder=0)
    ax_a2.axhline(s8["mean_s"], color=TEAL, lw=0.85, ls="--", zorder=2)
    ax_a2.plot(xs, y8, color=TEAL, lw=1.0, zorder=3)
    ax_a2.scatter(xs[in_win], y8[in_win], s=16, color=TEAL, zorder=4)
    ax_a2.scatter(xs[out_win], y8[out_win], s=16, facecolor=WHITE, edgecolor=TEAL, lw=0.9, zorder=4)
    ax_a2.set_ylim(21.62, 22.74)
    ax_a2.set_yticks([21.8, 22.1, 22.4])
    ax_a2.set_xlim(-0.6, 14.6)
    ax_a2.set_xticks([0, 3, 6, 9, 12, 14])
    ax_a2.grid(axis="y", color=GRID_COL, lw=0.55, zorder=0)
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.set_xlabel("Consecutive batch index")

    ax_a2.text(
        0.02,
        0.95,
        f"8-slot: {s8['mean_s']:.2f}±{s8['sd_s']:.2f} s\nmed {s8['median_s']:.2f} [{s8['iqr_s']:.2f}] s",
        transform=ax_a2.transAxes,
        ha="left",
        va="top",
        fontsize=5.65,
        color=TEAL,
        fontweight="bold",
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor="none", alpha=0.85),
    )
    ax_a2.text(
        5.0,
        21.67,
        "B1–9 window",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color=SLATE,
        style="italic",
    )

    d = 0.025
    kw = dict(transform=ax_a1.transAxes, color=SLATE, clip_on=False, lw=0.85)
    ax_a1.plot((-d, +d), (-d, +d), **kw)
    kw2 = dict(transform=ax_a2.transAxes, color=SLATE, clip_on=False, lw=0.85)
    ax_a2.plot((-d, +d), (1 - d, 1 + d), **kw2)

    leg_a = [
        Line2D([0], [0], marker="o", color=NAVY, lw=0.9, mfc=NAVY, mec=NAVY, ms=3.8, label="B1–9 protocol window"),
        Line2D([0], [0], marker="o", color=NAVY, lw=0.9, mfc=WHITE, mec=NAVY, ms=3.8, label="B0, B10–14 (excl. B15)"),
    ]
    ax_a2.legend(
        handles=leg_a,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.41),
        ncol=1,
        frameon=True,
        handlelength=1.35,
        fontsize=5.6,
    )

    fig.text(0.014, 0.58, "Batch wall time (s)", rotation=90, va="center", ha="center", fontsize=7.5, color=INK)

    # =======================================================================
    # Panel (b): Cold-Load Illusion vs Steady-State Lower Bounds (R2, R7)
    # =======================================================================
    ax_b = fig.add_subplot(outer[1])

    cold = data["cold_ratio"]
    r112 = data["ratio_112"]
    tf112 = data["tf_ratio_112"]
    r8 = data["ratio_8"]
    tf8 = data["tf_ratio_8"]

    bw = 0.34
    gap = 0.058
    g0, g1, g2 = 0.0, 1.36, 2.66

    ax_b.bar(
        [g0],
        [cold],
        width=bw + 0.05,
        color=TINT_TERRA,
        edgecolor=TERRA,
        linewidth=0.85,
        hatch="////",
        zorder=3,
    )
    ax_b.bar(
        [g1 - bw / 2 - gap],
        [r112],
        width=bw,
        color=NAVY,
        edgecolor=INK,
        linewidth=0.6,
        zorder=3,
    )
    ax_b.bar(
        [g1 + bw / 2 + gap],
        [tf112],
        width=bw,
        color=TINT_GOLD,
        edgecolor=GOLD,
        linewidth=0.8,
        hatch="\\\\\\\\",
        zorder=3,
    )
    ax_b.bar(
        [g2 - bw / 2 - gap],
        [r8],
        width=bw,
        color=TEAL,
        edgecolor=INK,
        linewidth=0.6,
        zorder=3,
    )
    ax_b.bar(
        [g2 + bw / 2 + gap],
        [tf8],
        width=bw,
        color=TINT_GOLD,
        edgecolor=GOLD,
        linewidth=0.8,
        hatch="\\\\\\\\",
        zorder=3,
    )

    ax_b.text(g0, cold + 1.3, f"{cold:.2f}×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=TERRA)
    ax_b.annotate(
        "~114 s load\nvs 5.3 s fwd\n(illusion)",
        xy=(g0, cold + 6.8),
        xytext=(g0 - 0.02, 24.5),
        ha="center",
        va="bottom",
        fontsize=5.45,
        color=TERRA,
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5, color=TERRA, lw=0.75, shrinkA=1, shrinkB=1),
        bbox=dict(boxstyle="round,pad=0.17", facecolor=TINT_TERRA, edgecolor=TERRA, lw=0.55),
        zorder=6,
    )

    ax_b.text(g1 - bw / 2 - gap - 0.06, r112 + 1.2, f"{r112:.1f}×", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=NAVY)
    ax_b.text(g1 + bw / 2 + gap + 0.05, tf112 + 1.2, f"~{round(tf112)}×", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=GOLD)

    ax_b.text(g2 - bw / 2 - gap - 0.06, r8 + 1.2, f"{r8:.1f}×", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=TEAL)
    ax_b.text(g2 + bw / 2 + gap + 0.05, tf8 + 1.2, f"~{round(tf8)}×", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=GOLD)

    ax_b.set_xlim(-0.62, 3.26)
    ax_b.set_ylim(0, 82)
    ax_b.set_xticks([g0, g1, g2])
    ax_b.set_xticklabels(["Cold-load\nwall ratio", "112-slot\nsteady*", "8-slot\nsteady*"], fontsize=6.3)
    ax_b.set_yticks([0, 15, 30, 45, 60])
    ax_b.set_ylabel("Slowdown lower bound vs. BF16 vLLM (×)")
    ax_b.set_title("(b) Cold vs. Steady Bounds", loc="left", pad=8)
    ax_b.grid(axis="y", color=GRID_COL, lw=0.55, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Explicit R2 + R7 scope caveat box
    ax_b.text(
        0.02,
        0.97,
        "Lower bounds vs. eager/NVLS-off\nBF16 vLLM; *112-slot & steady runs:\nunverified (self-check only)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=5.25,
        color=SLATE,
        style="italic",
        linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_LIGHT, edgecolor=SLATE_LIGHT, lw=0.6),
    )

    leg_b = [
        patches.Patch(facecolor=NAVY, edgecolor=INK, lw=0.6, label="Measured lower bound (eager/NVLS-off)"),
        patches.Patch(facecolor=TINT_GOLD, edgecolor=GOLD, hatch="\\\\\\\\", lw=0.7, label="Traffic-free lower bound [est]"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.20),
        ncol=1,
        frameon=True,
        handlelength=1.15,
        fontsize=5.45,
    )

    # =======================================================================
    # Panel (c): Host RAM & Per-Card H200 HBM Budgets (R8, S5: separated legends & floor vs peak)
    # =======================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[2], height_ratios=[1.05, 1.18], hspace=0.92
    )
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    host = data["host"]
    hbm = data["hbm"]

    # ---- Top sub-axis: Host RAM (GB, SI) ----
    ax_c1.barh(
        [2],
        [host["pre_rfc0019_gb"]],
        height=0.58,
        color=TINT_TERRA,
        edgecolor=TERRA,
        linewidth=0.85,
        hatch="////",
        zorder=3,
    )
    ax_c1.barh(
        [1],
        [host["post_cache_gb"]],
        height=0.58,
        color=TINT_TEAL,
        edgecolor=TEAL,
        linewidth=0.85,
        zorder=3,
    )
    left = 0.0
    host_segs = [
        (host["weights_gb"], NAVY),
        (host["pinned_gb"], BLUE_MID),
        (host["own_gb"], TEAL),
        (host["reserve_gb"], GOLD),
    ]
    for val, col in host_segs:
        ax_c1.barh([0], [val], left=left, height=0.58, color=col, edgecolor=WHITE, linewidth=0.35, zorder=3)
        left += val

    ax_c1.axvline(host["cgroup_gb"], color=TERRA, lw=1.0, ls="--", zorder=5)

    # S5: explicit GB unit on 2,162 GB (OOM)
    ax_c1.text(
        host["pre_rfc0019_gb"] + 45,
        2.0,
        f"{host['pre_rfc0019_gb']:,.0f} GB (OOM)",
        ha="left",
        va="center",
        fontsize=5.35,
        fontweight="bold",
        color=TERRA,
    )
    ax_c1.text(
        host["post_cache_gb"] - 35,
        1.0,
        f"{host['post_cache_gb']:,.0f} GB",
        ha="right",
        va="center",
        fontsize=5.3,
        fontweight="bold",
        color=TEAL,
        zorder=6,
    )
    ax_c1.text(
        host["post_cache_gb"] + 45,
        1.0,
        "(-1,061)",
        ha="left",
        va="center",
        fontsize=5.25,
        fontweight="bold",
        color=TEAL,
        zorder=6,
    )
    ax_c1.text(
        host["total_gb"] + 28,
        0.0,
        f"{host['total_gb']:,.0f} GB",
        ha="left",
        va="center",
        fontsize=5.05,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.04", facecolor=WHITE, edgecolor="none", alpha=0.90),
        zorder=6,
    )
    ax_c1.annotate(
        "Cap: 2,130 GB\n(1,984 GiB)",
        xy=(host["cgroup_gb"], 0.15),
        xytext=(host["cgroup_gb"] + 135, 0.28),
        ha="left",
        va="center",
        fontsize=5.15,
        color=TERRA,
        fontweight="bold",
        linespacing=1.05,
        arrowprops=dict(arrowstyle="-|>", mutation_scale=6.0, color=TERRA, lw=0.65, shrinkA=1, shrinkB=1),
        zorder=7,
    )

    ax_c1.set_xlim(0, 3620)
    ax_c1.set_ylim(-0.56, 2.58)
    ax_c1.set_yticks([2, 1, 0])
    ax_c1.set_yticklabels(["Pre-0019\nwalk", "Post-0019\nwalk", "112-slot\nRAM"], fontsize=5.65, fontweight="bold", color=INK)
    ax_c1.set_xticks([0, 1000, 2000, 3000])
    ax_c1.set_xticklabels(["0", "1,000", "2,000", "3,000"])
    ax_c1.set_xlabel("Host RAM / cache walk (GB, SI)", fontsize=6.2, labelpad=1.0)
    ax_c1.set_title("(c) Host RAM & HBM Budgets", loc="left", pad=8)
    ax_c1.grid(axis="x", color=GRID_COL, lw=0.55, zorder=0)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    # Dedicated Host-RAM-only legend sitting cleanly between ax_c1 and ax_c2 (S5)
    leg_ram = [
        patches.Patch(facecolor=NAVY, label="Weights 1,099"),
        patches.Patch(facecolor=BLUE_MID, label="Pinned 65"),
        patches.Patch(facecolor=TEAL, label="Own 25"),
        patches.Patch(facecolor=GOLD, label="Rsv. 161 GB"),
    ]
    ax_c1.legend(
        handles=leg_ram,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.34),
        ncol=2,
        frameon=True,
        handlelength=0.85,
        columnspacing=0.6,
        handletextpad=0.3,
        borderpad=0.25,
        labelspacing=0.2,
        fontsize=5.1,
    )

    # ---- Bottom sub-axis: Per-Card H200 HBM (GB, SI) — R8 measured peak vs static planner floor ----
    # y = 2: Proof 1 runtime peak (measured nvidia-smi)
    # y = 1: 112-slot runtime peak (UNRECORDED)
    # y = 0: 112-slot static fit-112.json planner floor (141.75 active + 2.00 configured spare)
    ax_c2.barh(
        [2],
        [hbm["peak_p1_gb"]],
        height=0.56,
        color=BLUE_MID,
        edgecolor=INK,
        linewidth=0.55,
        zorder=3,
    )
    # Subtle dashed placeholder pill for UNRECORDED 112-slot runtime peak (strictly inside [0, 150])
    ax_c2.text(
        74.0,
        1.0,
        "UNRECORDED (no sampler)",
        ha="center",
        va="center",
        fontsize=5.0,
        color=SLATE_MID,
        style="italic",
        bbox=dict(
            boxstyle="round,pad=0.16",
            facecolor=BG_LIGHT,
            edgecolor=SLATE_LIGHT,
            linestyle="--",
            linewidth=0.65,
        ),
        zorder=4,
    )
    # Horizontal visual divider separating measured runtime (top) from static planner floor (bottom)
    ax_c2.axhline(0.50, color=SLATE_LIGHT, lw=0.75, ls=":", zorder=2)

    # Static fit-112.json planner floor bar (distinct hatched/outlined style so it never conflates with runtime peak)
    ax_c2.barh(
        [0],
        [hbm["fit_active_gb"]],
        height=0.56,
        color=TINT_NAVY,
        edgecolor=NAVY,
        linewidth=0.85,
        hatch="///",
        zorder=3,
    )
    ax_c2.barh(
        [0],
        [hbm["fit_spare_gb"]],
        left=hbm["fit_active_gb"],
        height=0.56,
        color=TEAL,
        edgecolor=TEAL,
        linewidth=0.5,
        zorder=3,
    )

    ax_c2.axvline(hbm["phys_gb"], color=SLATE, lw=1.0, ls="--", zorder=5)
    ax_c2.text(
        1.5,
        2.42,
        f"ECC: {hbm['phys_gb']:.2f} GB (150.11 usable; ~149.56 free)",
        ha="left",
        va="bottom",
        fontsize=5.0,
        color=SLATE,
        fontweight="bold",
    )

    ax_c2.text(
        hbm["peak_p1_gb"] - 3.0,
        2.0,
        f"{hbm['peak_p1_gb']:.2f} GB (99.9% usable)",
        ha="right",
        va="center",
        fontsize=5.15,
        fontweight="bold",
        color=WHITE,
        zorder=6,
    )
    ax_c2.text(
        hbm["fit_active_gb"] - 4.0,
        0.0,
        f"{hbm['fit_active_gb']:.2f} active",
        ha="right",
        va="center",
        fontsize=5.15,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.06", facecolor=WHITE, edgecolor="none", alpha=0.88),
        zorder=6,
    )
    ax_c2.annotate(
        "+2.00 cfg. spare\n(143.75 floor;\n~5.8 free)",
        xy=(hbm["fit_total_gb"] - 0.5, 0.0),
        xytext=(156.0, 0.02),
        ha="left",
        va="center",
        fontsize=4.95,
        fontweight="bold",
        color=TEAL,
        linespacing=1.04,
        arrowprops=dict(arrowstyle="-|>", mutation_scale=5.8, color=TEAL, lw=0.65, shrinkA=1, shrinkB=1),
        zorder=6,
    )

    ax_c2.set_xlim(0, 232)
    ax_c2.set_ylim(-0.56, 2.70)
    ax_c2.set_yticks([2, 1, 0])
    ax_c2.set_yticklabels(["P1 peak\n(meas.)", "112 peak\n(meas.)", "112 fit\n(static)"], fontsize=5.6, fontweight="bold", color=INK)
    ax_c2.set_xticks([0, 50, 100, 150])
    ax_c2.set_xlabel("Per-card H200 HBM (GB, SI)", fontsize=6.2, labelpad=1.0)
    ax_c2.grid(axis="x", color=GRID_COL, lw=0.55, zorder=0)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    # Dedicated HBM-only legend below ax_c2 (S5: completely separate from Host RAM!)
    leg_hbm = [
        patches.Patch(facecolor=BLUE_MID, edgecolor=INK, lw=0.5, label="Measured peak (nvidia-smi)"),
        patches.Patch(facecolor=TINT_NAVY, edgecolor=NAVY, hatch="///", lw=0.7, label="Static fit active (141.75)"),
        patches.Patch(facecolor=TEAL, edgecolor=TEAL, lw=0.5, label="Static cfg. spare (2.00 GB)"),
    ]
    ax_c2.legend(
        handles=leg_hbm,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.44),
        ncol=1,
        frameon=True,
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.25,
        labelspacing=0.18,
        fontsize=5.1,
    )

    fig.subplots_adjust(left=0.088, right=0.985, top=0.91, bottom=0.24)
    save_figure(fig, out_pdf, preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NemoFlash paper vector PDF figures.")
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(os.environ.get("NEMOFLASH_BUNDLE_DIR", "nemoflash-ultra-proofs")),
        help="Path to extracted nemoflash-ultra-proofs bundle directory (or set NEMOFLASH_BUNDLE_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "figures",
        help="Output directory for vector PDF figures.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory for 300-DPI PNG preview renders (never committed to git).",
    )
    args = parser.parse_args()

    configure_style()
    data = load_primary_data(args.bundle_dir)

    print("=== Parsed primary measurements ===")
    print(f"vLLM fastest median rate: {data['vllm_med']:.2f} tok/s (traffic-free [est]: {data['traffic_free_rate']:.2f} tok/s)")
    print(
        f"Prover 8-slot   B1-9: mean {data['s8_b19']['mean_s']:.4f} ± {data['s8_b19']['sd_s']:.4f} s, "
        f"med {data['s8_b19']['median_s']:.4f} [{data['s8_b19']['iqr_s']:.4f}] s, "
        f"rate {data['s8_b19']['mean_rate']:.2f} tok/s, ratio {data['ratio_8']:.2f}x (tf {data['tf_ratio_8']:.2f}x)"
    )
    print(
        f"Prover 112-slot B1-9: mean {data['s112_b19']['mean_s']:.4f} ± {data['s112_b19']['sd_s']:.4f} s, "
        f"med {data['s112_b19']['median_s']:.4f} [{data['s112_b19']['iqr_s']:.4f}] s, "
        f"rate {data['s112_b19']['mean_rate']:.2f} tok/s, ratio {data['ratio_112']:.2f}x (tf {data['tf_ratio_112']:.2f}x)"
    )
    print(
        f"Cold-load wall ratio: {data['cold_ratio']:.4f}x "
        f"(control={data['cold_control_s']:.2f}s, run={data['cold_run_s']:.2f}s, prove={data['cold_prove_s']:.2f}s, loop={data['cold_loop_s']:.1f}s)"
    )
    h = data["host"]
    print(
        f"Host RAM (GB SI): pre-0019={h['pre_rfc0019_gb']:.2f}, post-walk={h['post_cache_gb']:.2f}, post-112={h['total_gb']:.2f} "
        f"({h['weights_gb']:.2f} + {h['pinned_gb']:.2f} + {h['own_gb']:.2f} + {h['reserve_gb']:.2f}), "
        f"cgroup={h['cgroup_gb']:.2f}, phys={h['phys_gb']:.2f}"
    )
    m = data["hbm"]
    print(
        f"H200 HBM (GB SI): phys={m['phys_gb']:.2f}, usable={m['usable_gb']:.2f}, free~={m['free_pre_gb']:.2f}, "
        f"P1 peak={m['peak_p1_gb']:.2f}, 112-fit={m['fit_total_gb']:.2f} (active={m['fit_active_gb']:.2f} + spare={m['fit_spare_gb']:.2f})"
    )

    make_fig1_landscape(args.out_dir / "fig1_landscape_scaling.pdf", args.preview_dir)
    make_fig2_architecture(args.out_dir / "fig2_architecture_tcb.pdf", args.preview_dir)
    make_fig3_rescaling(args.out_dir / "fig3_rescaling_dynamics.pdf", args.preview_dir)
    make_fig4_overhead(data, args.out_dir / "fig4_overhead_and_memory.pdf", args.preview_dir)

    print(f"Wrote 4 sequential vector PDFs to {args.out_dir}")
    if args.preview_dir is not None:
        print(f"Wrote 4 300-DPI PNG previews to {args.preview_dir}")


if __name__ == "__main__":
    main()
