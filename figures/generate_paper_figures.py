#!/usr/bin/env python3
"""Publication-grade figure generator for LuckySpec (300 DPI PDF + PNG).

Consumes real verified Blackwell RTX PRO 6000 (SM120) JSON outputs:
  - results_g4/qwen125b/summary_125b.json
  - results_g4/stacking/summary_kmcp_v5_paper1.json (for Hard-4K D=5.5)
  - results_g4/multimodel/summary_multimodel.json & results_g4/cross_engine/telemetry_*.json (Fig. 5)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from cospec_moe.window_pruner import coupon_collector_expected_unique  # noqa: E402

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_DARK = "#222222"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "grid.alpha": 0.28,
        "savefig.bbox": "tight",
    }
)


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def fig1_pareto_125b(d: dict[str, Any], out_dir: Path) -> None:
    """Fig. 1: 3-panel Per-Task Accuracy vs Decode Throughput on Full GSM8K-1319, HumanEval-164, MATH-500."""
    specs = [
        ("plain_ar", "Plain AR (T=1)", C_GRAY, "s", 70),
        ("L1_lossless", "Unpruned Spec", C_SKY, "o", 80),
        ("R2_safe", "LuckySpec-Prune", C_GREEN, "*", 180),
        ("R2_balanced", "LuckySpec-Full (D=3.0)", C_BLUE, "D", 88),
        ("R2_turbo", "LuckySpec-Full (D=5.5)", C_PURPLE, "^", 98),
        ("B_moespec_B19", "MoE-Spec (trunc., B=19)", "#8C564B", "P", 85),
        ("B_moespec_B16", "MoE-Spec (trunc., B=16)", "#B07AA1", "p", 85),
        ("B_judi_kl20", "Target log-ratio (unsh.)", "#7F7F7F", "d", 80),
        ("B_fsd_unshielded", "Target prob-floor (unsh.)", C_RED, "X", 115),
    ]

    panels = [
        ("gsm8k", "Full GSM8K (n=1,319)", "GSM8K Exact Match (%)", (79.0, 89.2), (145, 775)),
        ("humaneval", "Full HumanEval (n=164)", "HumanEval pass@1 (%)", (89.1, 96.6), (145, 825)),
        ("math500", "Full MATH-500 (n=500)", "MATH-500 Exact Match (%)", (69.4, 76.9), (145, 785)),
    ]

    ann_pos: dict[str, dict[str, tuple[float, float, str]]] = {
        "gsm8k": {
            "plain_ar": (85.2, 215, "right"),
            "L1_lossless": (85.0, 455, "right"),
            "R2_safe": (84.5, 535, "right"),
            "R2_balanced": (82.4, 650, "right"),
            "R2_turbo": (82.4, 732, "right"),
            "B_moespec_B19": (89.0, 626, "right"),
            "B_moespec_B16": (79.2, 558, "left"),
            "B_judi_kl20": (89.0, 682, "right"),
            "B_fsd_unshielded": (86.2, 748, "center"),
        },
        "humaneval": {
            "plain_ar": (93.3, 215, "left"),
            "L1_lossless": (92.1, 515, "right"),
            "R2_safe": (94.3, 585, "left"),
            "R2_balanced": (96.4, 648, "right"),
            "R2_turbo": (92.55, 620, "center"),
            "B_moespec_B19": (93.7, 795, "center"),
            "B_moespec_B16": (96.4, 748, "right"),
            "B_judi_kl20": (91.1, 650, "right"),
            "B_fsd_unshielded": (90.5, 792, "center"),
        },
        "math500": {
            "plain_ar": (72.9, 215, "right"),
            "L1_lossless": (72.9, 465, "right"),
            "R2_safe": (72.9, 540, "right"),
            "R2_balanced": (71.5, 595, "right"),
            "R2_turbo": (76.6, 725, "right"),
            "B_moespec_B19": (76.7, 555, "right"),
            "B_moespec_B16": (76.7, 635, "right"),
            "B_judi_kl20": (69.6, 668, "left"),
            "B_fsd_unshielded": (71.9, 755, "center"),
        },
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    for ax, (bench, title, xlabel, xlim, ylim) in zip(axes, panels):
        ours_keys = ["L1_lossless", "R2_safe", "R2_balanced", "R2_turbo"]
        def exact_acc(rec: dict[str, Any]) -> float:
            return (100.0 * rec["pass"] / rec["n"]) if ("pass" in rec and rec.get("n")) else rec["acc_pct"]

        xs_o = [exact_acc(d[f"{k}__{bench}"]) for k in ours_keys]
        ys_o = [d[f"{k}__{bench}"]["dec_tps"] for k in ours_keys]
        ax.plot(xs_o, ys_o, "--", color=C_BLUE, alpha=0.55, lw=1.6, zorder=1)

        loss_acc = exact_acc(d[f"L1_lossless__{bench}"])
        loss_tps = d[f"L1_lossless__{bench}"]["dec_tps"]
        ax.axvline(loss_acc, color=C_SKY, ls=":", lw=1.1, alpha=0.85, zorder=0)
        ax.axhline(loss_tps, color=C_SKY, ls=":", lw=1.1, alpha=0.85, zorder=0)

        for key, label, col, mk, sz in specs:
            rec = d[f"{key}__{bench}"]
            xv, yv = exact_acc(rec), rec["dec_tps"]
            ax.scatter([xv], [yv], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=3)
            tx, ty, ha = ann_pos[bench][key]
            bold = key in ("R2_safe", "R2_balanced", "R2_turbo", "B_fsd_unshielded")
            ax.annotate(
                f"{label}\n{xv:.1f}%, {yv:.0f}",
                (xv, yv),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=6.5,
                fontweight="bold" if bold else "normal",
                color=C_RED if key == "B_fsd_unshielded" else (C_GREEN if key == "R2_safe" else (C_BLUE if key in ("R2_balanced", "R2_turbo") else C_DARK)),
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#dddddd", "lw": 0.4, "alpha": 0.90},
                arrowprops={"arrowstyle": "->", "color": C_RED if key == "B_fsd_unshielded" else "#777777", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True)

    axes[0].set_ylabel("Single-GPU 125B Decode Throughput (tok/s)")
    fig.suptitle(
        "Qwen3.8-125B (512E Top-10) on Single RTX PRO 6000 (SM120): Per-Task Accuracy vs. Decode Throughput (1,983 Items)",
        fontsize=11.3,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig1_pareto_125b.{ext}", dpi=300)
    plt.close(fig)


def fig2_coupon_collector_wall(d: dict[str, Any], out_dir: Path) -> None:
    """Fig. 2: Expert-Union Growth, 48-Layer |U_l| Profile, and Profiled Throughput vs T_max."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.15))

    Ts = [1, 4, 8, 12, 16]
    u_unif = [coupon_collector_expected_unique(512, 10, t) for t in Ts]
    t_caps = [4, 8, 12, 16]
    raw_u = [10.0] + [d[f"tcurve_T{t}_lossless"]["telemetry"]["moe_raw_uniq"] for t in t_caps]
    safe_u = [10.0] + [d[f"tcurve_T{t}_safe"]["telemetry"]["moe_kept_uniq"] for t in t_caps]
    bal_u = [10.0] + [d[f"tcurve_T{t}_balanced"]["telemetry"]["moe_kept_uniq"] for t in t_caps]
    ms_u = [10.0] + [d[f"tcurve_T{t}_moespec_B36"]["telemetry"]["moe_kept_uniq"] for t in t_caps]

    ax1.plot(Ts, u_unif, ":", color=C_GRAY, lw=1.6, label="Fixed $T=T_{\\max}$ i.i.d. Ref. (Prop. 1)")
    ax1.plot(Ts, raw_u, "-o", color=C_RED, lw=2.0, ms=5.5, label="Measured Unpruned |U(T)|")
    ax1.plot(Ts, ms_u, "-^", color="#8C564B", lw=1.5, ms=4.5, label="MoE-Spec (trunc., B=36)")
    ax1.plot(Ts, safe_u, "-*", color=C_GREEN, lw=2.0, ms=7.5, label="LuckySpec-Prune (18.8 @ T=8)")
    ax1.plot(Ts, bal_u, "-D", color=C_BLUE, lw=2.0, ms=5.0, label="LuckySpec-Full (D=3.0, 15.7 @ T=8)")
    ax1.set_title("(a) Distinct Experts Loaded / Layer (Traffic Proxy)", fontweight="bold")
    ax1.set_xlabel("Max Verification Window Size $T_{\\max}$")
    ax1.set_ylabel("Mean Distinct Experts $|\\mathcal{U}|$ / Layer")
    ax1.set_xticks(Ts)
    ax1.set_ylim(0, 148)
    ax1.legend(loc="upper left", fontsize=7.2)
    ax1.grid(True)

    def parse_per_layer(key: str) -> tuple[list[float], list[float]]:
        s = d[key]["telemetry"]["moe_per_layer_last"]
        kept, raw = [], []
        for pair in s.split(","):
            a, b = pair.split("/")
            kept.append(float(a))
            raw.append(float(b))
        return kept, raw

    _, raw_l = parse_per_layer("tcurve_T8_lossless")
    safe_l, _ = parse_per_layer("tcurve_T8_safe")
    bal_l, _ = parse_per_layer("tcurve_T8_balanced")
    layers = np.arange(len(raw_l))

    ax2.plot(layers, raw_l, "-", color=C_RED, lw=1.8, label="Unpruned (mean 34.8)")
    ax2.plot(layers, safe_l, "-", color=C_GREEN, lw=1.8, label="LuckySpec-Prune (protect 2/2, mean 18.8)")
    ax2.plot(layers, bal_l, "-", color=C_BLUE, lw=1.6, label="LuckySpec-Full (protect 1/1, mean 15.7)")
    ax2.fill_between(layers, safe_l, raw_l, color=C_GREEN, alpha=0.14)
    ax2.axvspan(-0.5, 1.5, color=C_ORANGE, alpha=0.18, label="Protected Boundary Layers")
    ax2.axvspan(45.5, 47.5, color=C_ORANGE, alpha=0.18)
    ax2.set_title("(b) Measured 48-Layer $|U_\\ell|$ Profile ($T_{\\max}=8$)", fontweight="bold")
    ax2.set_xlabel("MoE Layer Index $\\ell \\in [0, 47]$")
    ax2.set_ylabel("Distinct Experts Loaded per Window")
    ax2.set_xlim(-0.5, 47.5)
    ax2.set_ylim(0, 49)
    ax2.legend(loc="upper center", fontsize=7.0, ncol=1)
    ax2.grid(True)

    tps_loss = [d[f"tcurve_T{t}_lossless"]["dec_tps"] for t in t_caps]
    tps_safe = [d[f"tcurve_T{t}_safe"]["dec_tps"] for t in t_caps]
    tps_bal = [d[f"tcurve_T{t}_balanced"]["dec_tps"] for t in t_caps]
    tps_ms = [d[f"tcurve_T{t}_moespec_B36"]["dec_tps"] for t in t_caps]

    ax3.plot(t_caps, tps_bal, "-D", color=C_BLUE, lw=2.1, ms=5.5, label="LuckySpec-Full (D=3.0)")
    ax3.plot(t_caps, tps_safe, "-*", color=C_GREEN, lw=2.1, ms=8.0, label="LuckySpec-Prune")
    ax3.plot(t_caps, tps_ms, "-^", color="#8C564B", lw=1.5, ms=4.5, label="MoE-Spec (trunc., B=36)")
    ax3.plot(t_caps, tps_loss, "-o", color=C_RED, lw=2.0, ms=5.5, label="Unpruned Spec")

    for t, y in zip(t_caps, tps_loss):
        ax3.text(t, y - 18, f"{y:.0f}", ha="center", va="top", fontsize=7.8, color=C_RED, fontweight="bold")
    for t, y in zip(t_caps, tps_bal):
        ax3.text(t, y + 10, f"{y:.0f}", ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")

    ax3.annotate(
        "Throughput Turnover\n(-23 tok/s)",
        xy=(12, tps_loss[2]),
        xytext=(10.2, 345),
        color=C_RED,
        fontsize=7.8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.1},
    )
    ax3.set_title("(c) Profiled Throughput vs. $T_{\\max}$ (Bilingual-14)", fontweight="bold")
    ax3.set_xlabel("Max Verification Window Size $T_{\\max}$")
    ax3.set_ylabel("Profiled Decode Throughput (tok/s)")
    ax3.set_xticks(t_caps)
    ax3.set_ylim(310, 645)
    ax3.legend(loc="lower left", fontsize=7.3)
    ax3.grid(True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_coupon_collector_wall.{ext}", dpi=300)
    plt.close(fig)


def fig3_synergy_ablation(d: dict[str, Any], out_dir: Path) -> None:
    """Fig. 3: Component Ablations (GSM8K-200 / HE-164) & Profiled Throughput Interaction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.35), gridspec_kw={"width_ratios": [1.08, 1.12]})

    ab_specs = [
        ("ab_lossless", "Unpruned\n(34.8 exp)"),
        ("ab_m5_safe_p2", "LuckySpec-Prune\n(18.8 exp)"),
        ("ab_m8_no_core_reuse", "w/o Free\nReuse"),
        ("ab_m5_safe_p0", "w/o Boundary\nProtect"),
        ("ab_m7_no_l1", "w/o Weight\nRenorm"),
        ("ab_moespec_B19", "MoE-Spec\n(trunc., B=19)"),
    ]
    x = np.arange(len(ab_specs))
    w = 0.34
    gsm_v = [d[f"{k}__gsm8k_200"]["acc_pct"] for k, _ in ab_specs]
    he_v = [d[f"{k}__humaneval"]["acc_pct"] for k, _ in ab_specs]

    b1 = ax1.bar(x - w / 2, gsm_v, w, label="GSM8K-200 Accuracy (%)", color=C_BLUE, edgecolor="black", lw=0.6)
    b2 = ax1.bar(x + w / 2, he_v, w, label="Full HumanEval-164 (%)", color=C_GREEN, edgecolor="black", lw=0.6)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax1.annotate(
        "-6.5pp", xy=(4 - w / 2, gsm_v[4]), xytext=(3.82, 76.6), ha="center", color=C_RED, fontsize=7.9, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": C_RED, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.0},
    )
    ax1.annotate(
        "-7.0pp", xy=(5 - w / 2, gsm_v[5]), xytext=(4.82, 76.6), ha="center", color=C_RED, fontsize=7.9, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": C_RED, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.0},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ab_specs], fontsize=7.7)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(73, 100.5)
    ax1.set_title("(a) CoPrune Component Ablation (~18.5 Distinct Experts)", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.0)
    ax1.grid(True, axis="y")

    syn_specs = [
        ("ab_lossless", "Unpruned\n(8.72 ms)"),
        ("ab_dg_only", "DriftGuard\nOnly (9.25 ms)"),
        ("ab_m5_safe_p2", "LuckySpec-Prune\n(k_min=4)"),
        ("ab_prune_k3_only", "CoPrune Only\n(k_min=3)"),
        ("ab_balanced_full", "LuckySpec-Full\n(D=3.0)"),
    ]
    xs = np.arange(len(syn_specs))
    ws = 0.25
    all_v = [d[f"{k}__bilingual14"]["dec_tps"] for k, _ in syn_specs]
    en_v = [d[f"{k}__bilingual14"]["en11_tps"] for k, _ in syn_specs]
    zh_v = [d[f"{k}__bilingual14"]["zh_tps"] for k, _ in syn_specs]

    s1 = ax2.bar(xs - ws, all_v, ws, label="All-14", color=C_BLUE, edgecolor="black", lw=0.6)
    s2 = ax2.bar(xs, en_v, ws, label="English-11", color=C_SKY, edgecolor="black", lw=0.6)
    s3 = ax2.bar(xs + ws, zh_v, ws, label="Chinese-3", color=C_ORANGE, edgecolor="black", lw=0.6)
    for bars in (s1, s2, s3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 6, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax2.annotate(
        "Interaction (Single-Run Est.):\nZH-3 +47.5 / All-14 +2.5 tok/s",
        xy=(4 + ws, zh_v[4]),
        xytext=(2.9, 688),
        ha="center",
        color=C_RED,
        fontsize=7.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": C_RED, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.1},
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in syn_specs], fontsize=7.8)
    ax2.set_ylabel("Profiled Decode Throughput (tok/s)")
    ax2.set_ylim(0, 785)
    ax2.set_title("(b) Profiled Throughput Interaction (Bilingual-14)", fontweight="bold")
    ax2.legend(loc="upper left", ncol=3, fontsize=7.8)
    ax2.grid(True, axis="y")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_synergy_ablation.{ext}", dpi=300)
    plt.close(fig)


def fig4_driftguard_anatomy(d: dict[str, Any], out_dir: Path) -> None:
    """Fig. 4: Long-Horizon Stress Test (4,096-Token Cap) & Gate Interception Anatomy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.35), gridspec_kw={"width_ratios": [1.06, 1.12]})

    arms_4k: list[tuple[str, str, str]] = [
        ("L1_lossless", "Unpruned\n(Ref.)", C_SKY),
        ("R2_safe", "LuckySpec\nPrune", C_GREEN),
        ("R2_balanced", "LuckySpec-Full\nD=3.0\n(4K L=2.99)", C_BLUE),
    ]
    if "R2_turbo__math_hard_4k" in d:
        ml = d["R2_turbo__math_hard_4k"].get("telemetry", {}).get("dg_max_L", 5.33)
        arms_4k.append(("R2_turbo", f"LuckySpec-Full\nD=5.5\n(4K L={ml:.2f})", C_PURPLE))
    arms_4k.extend(
        [
            ("B_judi_kl20", "Log-ratio\n(unsh.)\n(4K L=3.87)", C_GRAY),
            ("B_fsd_unshielded", "Prob-floor\n(unsh.)\n(4K L=7.66)", C_RED),
        ]
    )

    x = np.arange(len(arms_4k))
    accs = [d[f"{k}__math_hard_4k"]["acc_pct"] for k, _, _ in arms_4k]
    tpss = [d[f"{k}__math_hard_4k"]["dec_tps"] for k, _, _ in arms_4k]
    cols = [c for _, _, c in arms_4k]

    bars = ax1.bar(x, accs, width=0.52, color=cols, edgecolor="black", lw=0.7)
    for bar, acc, tps in zip(bars, accs, tpss):
        ax1.text(bar.get_x() + bar.get_width() / 2, acc + 0.4, f"{acc:.0f}/100\n({tps:.0f} t/s)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    fsd_idx = len(arms_4k) - 1
    ax1.annotate(
        "-8 items vs. Unpruned\n(4K maxL=7.66)",
        xy=(fsd_idx, accs[fsd_idx]),
        xytext=(fsd_idx - 0.95, 74.8),
        ha="center",
        color=C_RED,
        fontsize=7.7,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": C_RED, "lw": 0.6, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.2},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms_4k], fontsize=7.5)
    ax1.set_ylabel("MATH-Hard-4K Solved (/100) [4K Cap]")
    ax1.set_ylim(72, 93.8)
    ax1.set_title("(a) Long-Horizon Stress Test (100-Item MATH-500 Subset)", fontweight="bold")
    ax1.grid(True, axis="y")

    gate_arms = [
        ("R2_balanced", "LuckySpec-Full\n(D=3.0)\nHE 94.5%, M 72.6%"),
        ("R2_turbo", "LuckySpec-Full\n(D=5.5)\nHE 92.7%, M 73.8%"),
        ("B_judi_kl20", "Target log-ratio\n(unsh., +CoPrune)\nHE 92.1%, M 71.8%"),
        ("B_fsd_unshielded", "Target prob-floor\n(unsh., +CoPrune)\nHE 90.9%, M 72.0%"),
    ]
    benches_sum = ["humaneval", "gsm8k", "math500"]
    red_v, sharp_v, prob_v, rel_v = [], [], [], []
    for k, _ in gate_arms:
        red_v.append(sum(d[f"{k}__{b}"]["telemetry"].get("dg_blk_red", 0) for b in benches_sum) / 1000.0)
        sharp_v.append(sum(d[f"{k}__{b}"]["telemetry"].get("dg_blk_sharp", 0) for b in benches_sum) / 1000.0)
        prob_v.append(sum(d[f"{k}__{b}"]["telemetry"].get("dg_blk_prob", 0) for b in benches_sum) / 1000.0)
        rel_v.append(sum(d[f"{k}__{b}"]["telemetry"].get("dg_relaxed", 0) for b in benches_sum) / 1000.0)

    xg = np.arange(len(gate_arms))
    ax2.bar(xg, red_v, width=0.50, label="Gate 1: Red-Zone Mask Blocks", color=C_RED, edgecolor="black", lw=0.6)
    ax2.bar(xg, sharp_v, width=0.50, bottom=red_v, label="Gate 2: Sharpness Guard Blocks", color=C_ORANGE, edgecolor="black", lw=0.6)
    b2 = [r + s for r, s in zip(red_v, sharp_v)]
    ax2.bar(xg, prob_v, width=0.50, bottom=b2, label="Gate 3: Ratio / Floor / Rank Rejects", color=C_SKY, edgecolor="black", lw=0.6)
    b3 = [b + p for b, p in zip(b2, prob_v)]
    ax2.bar(xg, rel_v, width=0.50, bottom=b3, label="Relaxed Accepted Tokens", color=C_GREEN, edgecolor="black", lw=0.6)

    for i in range(len(gate_arms)):
        tot = b3[i] + rel_v[i]
        ax2.text(
            i, tot + 1.8,
            f"Red-Blk: {red_v[i]:.1f}K\nRelaxed: {rel_v[i]:.1f}K",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            color=C_RED if red_v[i] < 2.0 else C_DARK,
        )

    ax2.set_xticks(xg)
    ax2.set_xticklabels([lbl for _, lbl in gate_arms], fontsize=7.4)
    ax2.set_ylabel("Mismatch Events across 1,983 Items (Thousands)")
    ax2.set_ylim(0, 120)
    ax2.set_title("(b) DriftGuard Interception Anatomy (Full HE+GSM8K+MATH500)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.4)
    ax2.grid(True, axis="y")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig4_driftguard_anatomy.{ext}", dpi=300)
    plt.close(fig)


def fig5_cross_model_engine(
    d_mm: dict[str, Any],
    tel_30b: dict[str, Any],
    tel_35b: dict[str, Any],
    out_dir: Path,
) -> None:
    """Fig. 5: End-to-End 35B Basalt, PyTorch FFN Microbenchmark, and Unmodified vLLM Control."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.5), gridspec_kw={"width_ratios": [1.30, 1.0, 0.95]})

    arm_specs = [
        ("b35_plain_ar", "AR\n(272)"),
        ("b35_lossless", "Unpruned\n(487)"),
        ("b35_safe", "LuckySpec\nPrune (584)"),
        ("b35_moespec_B16", "MoE-Spec\ntrunc. (607)"),
        ("b35_balanced", "LuckySpec\nFull (620)"),
        ("b35_judi_kl20", "Log-ratio\nunsh. (625)"),
        ("b35_fsd_unshielded", "Prob-floor\nunsh. (654)"),
    ]
    x = np.arange(len(arm_specs))
    w = 0.26
    he_v = [d_mm[f"{k}__humaneval"]["acc_pct"] for k, _ in arm_specs]
    gsm_v = [d_mm[f"{k}__gsm8k"]["acc_pct"] for k, _ in arm_specs]
    mth_v = [d_mm[f"{k}__math500"]["acc_pct"] for k, _ in arm_specs]

    b1 = ax1.bar(x - w, he_v, w, label="HumanEval-164", color=C_GREEN, edgecolor="black", lw=0.55)
    b2 = ax1.bar(x, gsm_v, w, label="GSM8K-500", color=C_BLUE, edgecolor="black", lw=0.55)
    b3 = ax1.bar(x + w, mth_v, w, label="MATH-200", color=C_ORANGE, edgecolor="black", lw=0.55)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                rotation=90,
            )

    ax1.annotate(
        "+1.8pp HE @ +20%\n(-1.0 GSM, -0.5 MATH)",
        xy=(2 - w, he_v[2] + 5.8),
        xytext=(1.85, 108.2),
        ha="center",
        color=C_GREEN,
        fontsize=6.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": C_GREEN, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
    )
    ax1.annotate(
        "-9.8 / -9.4 / -12.0pp\n(Unshielded Proxy)",
        xy=(6, gsm_v[6] + 6.0),
        xytext=(5.35, 108.2),
        ha="center",
        color=C_RED,
        fontsize=7.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": C_RED, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.0},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arm_specs], fontsize=7.2)
    ax1.set_xlabel("Basalt SM120 Method (HumanEval Decode tok/s)")
    ax1.set_ylabel("Benchmark Accuracy (%)")
    ax1.set_ylim(54, 115.5)
    ax1.set_title("(a) Basalt Qwen3.8-35B-A3B (256E): End-to-End", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.3, ncol=3)
    ax1.grid(True, axis="y")

    Ts = [1, 4, 8, 12, 16]
    u35_raw = [tel_35b["scaling"][f"T{t}"]["empirical_raw_U"] for t in Ts]
    u35_m5 = [tel_35b["scaling"][f"T{t}"]["mode5_safe_U"] for t in Ts]
    u30_raw = [tel_30b["scaling"][f"T{t}"]["empirical_raw_U"] for t in Ts]
    u30_m5 = [tel_30b["scaling"][f"T{t}"]["mode5_safe_U"] for t in Ts]

    ax2.plot(Ts, u35_raw, "-o", color=C_RED, lw=2.0, ms=5.0, label="Qwen3.5-35B (256E) Raw")
    ax2.plot(Ts, u35_m5, "--*", color=C_RED, lw=1.8, ms=7.0, label="Qwen3.5-35B CoPrune (87.5% mass)")
    ax2.plot(Ts, u30_raw, "-s", color=C_BLUE, lw=2.0, ms=4.8, label="Qwen3-30B (128E) Raw")
    ax2.plot(Ts, u30_m5, "--D", color=C_BLUE, lw=1.8, ms=4.8, label="Qwen3-30B CoPrune (89.9% mass)")
    ax2.fill_between(Ts, u35_m5, u35_raw, color=C_RED, alpha=0.09)
    ax2.fill_between(Ts, u30_m5, u30_raw, color=C_BLUE, alpha=0.09)

    ax2.annotate(
        "PyTorch FFN Microbench @ T=8:\n2.63x (256E) / 1.39x (128E)",
        xy=(8, u35_m5[2]),
        xytext=(9.4, 9.2),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f7fbff", "edgecolor": C_BLUE, "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.0},
    )
    ax2.text(16.4, u35_raw[-1], f"{u35_raw[-1]:.1f}", fontsize=7.4, color=C_RED, fontweight="bold", va="center")
    ax2.text(16.4, u30_raw[-1], f"{u30_raw[-1]:.1f}", fontsize=7.4, color=C_BLUE, fontweight="bold", va="center")
    ax2.text(16.4, u35_m5[-1], f"{u35_m5[-1]:.1f}", fontsize=7.4, color=C_RED, va="center")
    ax2.text(16.4, u30_m5[-1], f"{u30_m5[-1]:.1f}", fontsize=7.4, color=C_BLUE, va="center")

    ax2.set_xticks(Ts)
    ax2.set_xlim(0.5, 18.2)
    ax2.set_ylim(0, 56)
    ax2.set_xlabel("Verification Window Size $T$")
    ax2.set_ylabel("Mean Distinct Experts $|\\mathcal{U}(T)|$ / Layer")
    ax2.set_title("(b) PyTorch FFN Microbenchmark (128E & 256E)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.9)
    ax2.grid(True)

    vbenches = [
        ("bilingual14", "Biling.-14"),
        ("gsm8k", "GSM8K\n(n=200)"),
        ("math500", "MATH\n(n=100)"),
        ("humaneval", "HE-164\n(Code)"),
    ]
    xv = np.arange(len(vbenches))
    wv = 0.34
    ar_v = [d_mm[f"vllm_30b_ar__{b}"]["wall_tps"] for b, _ in vbenches]
    ng_v = [d_mm[f"vllm_30b_ngram__{b}"]["wall_tps"] for b, _ in vbenches]

    ax3.bar(xv - wv / 2, ar_v, wv, label="vLLM Plain AR (T=1)", color=C_GRAY, edgecolor="black", lw=0.6)
    ax3.bar(
        xv + wv / 2,
        ng_v,
        wv,
        label="vLLM N-gram Spec (T=6)",
        color=[C_RED, C_RED, C_RED, C_GREEN],
        edgecolor="black",
        lw=0.6,
    )
    for i, (a, n) in enumerate(zip(ar_v, ng_v)):
        pct = (n / a - 1.0) * 100.0
        ax3.text(i - wv / 2, a + 2.5, f"{a:.0f}", ha="center", va="bottom", fontsize=7.4, color=C_DARK)
        ax3.text(
            i + wv / 2,
            n + 2.5,
            f"{n:.0f}\n({pct:+.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=C_RED if pct < 0 else C_GREEN,
        )

    ax3.set_xticks(xv)
    ax3.set_xticklabels([lbl for _, lbl in vbenches], fontsize=7.8)
    ax3.set_ylabel("vLLM 0.34.0 Wall Throughput (tok/s)")
    ax3.set_ylim(0, 198)
    ax3.set_title("(c) Unmodified vLLM 0.34.0 N-gram Control", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.3)
    ax3.grid(True, axis="y")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig5_cross_model_engine.{ext}", dpi=300)
    plt.close(fig)


def fig6_l4_qwen4_strata(d_l4: dict[str, Any], out_dir: Path) -> None:
    """Fig. 6: Second Engine & Low-Bandwidth GPU — Qwen4-35B-A3B (256E) in Strata on NVIDIA L4 (SM89)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.55), gridspec_kw={"width_ratios": [1.08, 1.32, 0.96]})

    s1 = d_l4["stage1_baselines"]
    s5e = d_l4["stage5e_luckyspec_stacking"]
    s5_nat = s5e["standalone_native_n2"]
    s5_cln = s5e["b14_clean"]
    s5_prf = s5e["b14_profiled"]
    s5_q = s5e["quality_he_gsm_math"]
    s5_er = d_l4["stage5_quality"]
    champ_tps = d_l4["stage1_champion"]["best_dec_tps"]

    # Panel (a): Bilingual-14 Decode Throughput Across Draft Regimes on L4 (SM89)
    b14_bars = [
        ("Plain AR (T=1)", s1["strata_ar"]["dec_tps"], C_GRAY, "1.00x"),
        ("Native MTP N=7", s1["native_mtp_248k_N7"]["dec_tps"], C_RED, "< AR!"),
        ("Native MTP N=2", s1["native_mtp_248k_N2"]["dec_tps"], C_SKY, "1.58x"),
        ("Native + LS-Full (3.0)", s5_nat["native_n2_ls_full_d30"]["dec_tps"], C_BLUE, "+8.4%"),
        ("LLR-32K N=4 (Unpr.)", champ_tps, "#4C78A8", "1.96x"),
        ("LLR-32K + ER + Prune", s5_cln["llr32k_er_bal_plus_ls_prune"]["dec_tps"], C_GREEN, "+3.0%"),
        ("LLR-32K + LS-Full (3.0)", s5_cln["llr32k_ls_full_d30"]["dec_tps"], C_BLUE, "+10.3%"),
        ("LLR-32K + ER + Full (3.0)", s5_cln["llr32k_er_bal_plus_ls_full_d30"]["dec_tps"], C_ORANGE, "+11.1%"),
        ("LLR-32K + LS-Full (5.5)", s5_cln["llr32k_ls_full_d55"]["dec_tps"], C_PURPLE, "+18.8%"),
    ]
    y_pos = np.arange(len(b14_bars))
    vals = [v for _, v, _, _ in b14_bars]
    cols = [c for _, _, c, _ in b14_bars]
    bars = ax1.barh(y_pos, vals, height=0.66, color=cols, edgecolor="black", lw=0.6)
    ax1.axvline(s1["strata_ar"]["dec_tps"], color=C_GRAY, ls=":", lw=1.1, alpha=0.8)
    for idx, (bar, (_, v, _, tag)) in enumerate(zip(bars, b14_bars)):
        tc = C_RED if idx == 1 else (C_PURPLE if idx == 8 else C_DARK)
        ax1.text(v + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f} ({tag})", va="center", ha="left", fontsize=7.1, fontweight="bold" if idx in (1, 3, 6, 8) else "normal", color=tc)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for lbl, _, _, _ in b14_bars], fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 198)
    ax1.set_xlabel("Bilingual-14 Decode Throughput (tok/s)")
    ax1.set_title("(a) L4 Draft Regimes & Stacking (Bilingual-14)", fontweight="bold")
    ax1.grid(True, axis="x")

    # Panel (b): Full 6-Arm Quality vs Speed Matrix on LLR-MTP-32K (N=4, 364 Graded Items)
    def parse_pct(s: str) -> float:
        a, b = s.split("/")
        return 100.0 * int(a) / int(b)

    q_specs = [
        ("llr32k_unpruned", "Unpruned\n(137 HE)", s5_q["llr32k_unpruned"]["humaneval_pct"], parse_pct(s5_er["stage1_llr_mtp_32k_lossless"]["gsm8k_acc"]), parse_pct(s5_q["llr32k_unpruned"]["math100_acc"])),
        ("llr32k_ls_prune", "LuckySpec\nPrune (147)", s5_q["llr32k_ls_prune"]["humaneval_pct"], parse_pct(s5_q["llr32k_ls_prune"]["gsm8k_acc"]), parse_pct(s5_q["llr32k_ls_prune"]["math100_acc"])),
        ("llr32k_moespec_B14", "MoE-Spec\nB=14 (143)", s5_q["llr32k_moespec_B14"]["humaneval_pct"], parse_pct(s5_q["llr32k_moespec_B14"]["gsm8k_acc"]), parse_pct(s5_q["llr32k_moespec_B14"]["math100_acc"])),
        ("llr32k_ls_full_d30", "LS-Full\nD=3.0 (152)", s5_q["llr32k_ls_full_d30"]["humaneval_pct"], parse_pct(s5_q["llr32k_ls_full_d30"]["gsm8k_acc"]), parse_pct(s5_q["llr32k_ls_full_d30"]["math100_acc"])),
        ("llr32k_er_bal_plus_ls_full_d30", "ER+Full\nD=3.0 (148)", s5_q["llr32k_er_bal_plus_ls_full_d30"]["humaneval_pct"], parse_pct(s5_q["llr32k_er_bal_plus_ls_full_d30"]["gsm8k_acc"]), parse_pct(s5_q["llr32k_er_bal_plus_ls_full_d30"]["math100_acc"])),
        ("llr32k_ls_full_d55", "LS-Full\nD=5.5 (154)", s5_q["llr32k_ls_full_d55"]["humaneval_pct"], parse_pct(s5_q["llr32k_ls_full_d55"]["gsm8k_acc"]), parse_pct(s5_q["llr32k_ls_full_d55"]["math100_acc"])),
    ]
    xq = np.arange(len(q_specs))
    wq = 0.26
    he_q = [r[2] for r in q_specs]
    gsm_q = [r[3] for r in q_specs]
    mth_q = [r[4] for r in q_specs]

    qb1 = ax2.bar(xq - wq, he_q, wq, label="HumanEval-164", color=C_GREEN, edgecolor="black", lw=0.55)
    qb2 = ax2.bar(xq, gsm_q, wq, label="GSM8K-100", color=C_BLUE, edgecolor="black", lw=0.55)
    qb3 = ax2.bar(xq + wq, mth_q, wq, label="MATH-100", color=C_ORANGE, edgecolor="black", lw=0.55)
    for bars_g in (qb1, qb2, qb3):
        for bar in bars_g:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")

    ax2.annotate(
        "+3.7pp HE / +4.0pp GSM\nvs. MoE-Spec B=14 (0% starved)",
        xy=(1, gsm_q[1] + 4.5),
        xytext=(1.75, 108.5),
        ha="center",
        color=C_GREEN,
        fontsize=6.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": C_GREEN, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.9},
    )
    ax2.annotate(
        "$k_{\\min}{=}2$ trade-off\n($\\max L_t \\leq D_{\\max}$)",
        xy=(5, gsm_q[5] + 4.5),
        xytext=(4.55, 108.5),
        ha="center",
        color=C_RED,
        fontsize=6.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": C_RED, "lw": 0.6, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.9},
    )
    ax2.set_xticks(xq)
    ax2.set_xticklabels([r[1] for r in q_specs], fontsize=7.2)
    ax2.set_xlabel("Strata SM89 LLR-MTP-32K (N=4) Method (HE Decode tok/s)")
    ax2.set_ylabel("Benchmark Accuracy (%)")
    ax2.set_ylim(50, 116)
    ax2.set_title("(b) L4 Quality Matrix on LLR-MTP-32K (364 Items)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.2, ncol=3)
    ax2.grid(True, axis="y")

    # Panel (c): 40-Layer Distinct Experts |U_kept| & DriftGuard Bound (N=4, Profiled)
    u_specs = [
        ("Unpruned", s5_prf["llr32k_unpruned_prof"]["luckyspec_stats"]["moe"]["kept_uniq"], C_RED, "100%"),
        ("MoE-Spec\nB=14", s5_prf["llr32k_moespec_B14_prof"]["luckyspec_stats"]["moe"]["kept_uniq"], "#8C564B", "58.9%"),
        ("LuckySpec\nPrune", s5_prf["llr32k_ls_prune_prof"]["luckyspec_stats"]["moe"]["kept_uniq"], C_GREEN, "56.8%\n0% stv"),
        ("ER +\nPrune", s5_prf["llr32k_er_bal_plus_ls_prune_prof"]["luckyspec_stats"]["moe"]["kept_uniq"], "#2CA02C", "60.6%\n21.7 raw"),
        ("LS-Full\nD=3.0", s5_prf["llr32k_ls_full_d30_prof"]["luckyspec_stats"]["moe"]["kept_uniq"], C_BLUE, "45.4%\n$L\\leq 2.90$"),
        ("LS-Full\nD=5.5", s5_prf["llr32k_ls_full_d55_prof"]["luckyspec_stats"]["moe"]["kept_uniq"], C_PURPLE, "40.4%\n$L\\leq 5.49$"),
    ]
    xu = np.arange(len(u_specs))
    uv = [r[1] for r in u_specs]
    uc = [r[2] for r in u_specs]
    ub = ax3.bar(xu, uv, width=0.56, color=uc, edgecolor="black", lw=0.6)
    for bar, (_, v, _, note) in zip(ub, u_specs):
        ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}\n{note}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax3.set_xticks(xu)
    ax3.set_xticklabels([r[0] for r in u_specs], fontsize=7.2)
    ax3.set_ylabel("Mean Distinct Experts $|\\mathcal{U}_{\\mathrm{kept}}|$ / Layer (40L)")
    ax3.set_ylim(0, 29.8)
    ax3.set_title("(c) L4 40-Layer $|\\mathcal{U}|$ & Ledger Bound (N=4)", fontweight="bold")
    ax3.grid(True, axis="y")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig6_l4_qwen4_strata.{ext}", dpi=300)
    plt.close(fig)


def fig7_luckyspec_v2(d_v2: dict[str, Any], out_dir: Path) -> None:
    """Fig. 7: Zero-Training LuckySpec v2 Extensions on NVIDIA L4 (SM89) — CoPrune+, DriftGuard+, CoPrune-Cost, Batch-CoPrune+."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.9, 4.65), gridspec_kw={"width_ratios": [1.15, 1.07, 1.04]})

    s1 = d_v2["stage1_core_v2"]
    s2 = d_v2["stage2_offload_cost"]
    s3 = d_v2["stage3_batch_coprune"]

    # Panel (a): Progressive Zero-Training Ablation Ladder (B14 Decode tok/s, L4 SM89, Native MTP Q4 + 32K)
    u0 = s1["micro_unpruned_N4_prof"]["dec_tps"]
    v2_bars = [
        ("Unpruned (N=4)", u0, C_GRAY, "1.00x"),
        ("CoPrune v1", s1["micro_prune_v1_N4_prof"]["dec_tps"], C_SKY, f"+{100*(s1['micro_prune_v1_N4_prof']['dec_tps']/u0-1):.1f}%"),
        ("CoPrune+ (k_anc=8)", s1["micro_prune_v2_N4_prof"]["dec_tps"], C_GREEN, f"+{100*(s1['micro_prune_v2_N4_prof']['dec_tps']/u0-1):.1f}%"),
        ("Full v1 (1MB CPU)", s1["micro_full_v1_cpu_probe"]["dec_tps"], "#8C564B", f"+{100*(s1['micro_full_v1_cpu_probe']['dec_tps']/u0-1):.1f}%"),
        ("Full v1 (16B GPU)", s1["micro_full_v1_gpu_probe"]["dec_tps"], C_BLUE, f"+{100*(s1['micro_full_v1_gpu_probe']['dec_tps']/u0-1):.1f}%"),
        ("CoPrune+ + DG+", s1["micro_full_v2_N4_prof"]["dec_tps"], C_PURPLE, f"+{100*(s1['micro_full_v2_N4_prof']['dec_tps']/u0-1):.1f}%"),
        ("CoPrune+ (N=2, T=3)", s1["micro_prune_v2_N2_prof"]["dec_tps"], "#2CA02C", "w_min(T)"),
    ]
    yp = np.arange(len(v2_bars))
    vals = [r[1] for r in v2_bars]
    cols = [r[2] for r in v2_bars]
    bars = ax1.barh(yp, vals, height=0.64, color=cols, edgecolor="black", lw=0.6)
    ax1.axvline(u0, color=C_GRAY, ls=":", lw=1.1, alpha=0.8)
    for idx, (bar, (_, v, _, tag)) in enumerate(zip(bars, v2_bars)):
        tc = C_PURPLE if idx == 5 else (C_BLUE if idx == 4 else (C_GREEN if idx == 2 else C_DARK))
        extra = " (+5.6%)" if idx == 4 else ""
        ax1.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f} ({tag}){extra}",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if idx in (2, 4, 5, 6) else "normal",
            color=tc,
        )
    ax1.set_yticks(yp)
    ax1.set_yticklabels([r[0] for r in v2_bars], fontsize=7.5)
    ax1.set_ylim(7.95, -0.55)
    ax1.set_xlim(0, 152)
    ax1.set_xlabel("Bilingual-14 Decode Throughput (tok/s, Profiled)")
    ax1.set_title("(a) CoPrune+ & 16B GPU Probe Ladder (L4 SM89)", fontweight="bold")
    ax1.grid(True, axis="x")
    ax1.text(
        76.0, 7.22,
        "364-item graded (profiler off, zero-train drafter):\nFull v2 cfg: 93% GSM, 89.0% HE, 76.8% CPU-only",
        ha="center", va="center",
        fontsize=6.5,
        fontweight="bold",
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f7fbff", "edgecolor": C_BLUE, "lw": 0.65, "alpha": 0.96},
    )

    # Panel (b): CoPrune-Cost under Restricted 5,120-Slot Expert Cache on 24GB L4
    off_pts = [
        ("offload_unpruned_N4", "Unpruned ref.\n(1.20 PCIe/L)", C_GRAY, "o", 72, (83.8, 93.8), "center"),
        ("offload_strata_tailskip", "Strata TailSkip\n(1.22 PCIe/L)", C_SKY, "s", 74, (87.8, 98.7), "left"),
        ("offload_moespec_B14", "MoE-Spec B=14\n(0.43 PCIe/L)", "#8C564B", "P", 88, (90.7, 91.6), "left"),
        ("offload_coprune_uniform", "Uniform c_res=1.0\n(0.33 PCIe/L)", C_RED, "X", 108, (91.2, 85.2), "right"),
        ("offload_coprune_cost_bal", "Balanced c_res=0.65\n(0.62 PCIe/L)", C_ORANGE, "^", 92, (89.3, 87.8), "right"),
        ("offload_coprune_cost", "CoPrune-Cost (c=0)\n0.30 (-75% vs ref)", C_GREEN, "D", 88, (86.8, 91.6), "center"),
        ("offload_coprune_cost_hi", "CoPrune-Cost-Hi (c=0)\n96%, 0.24 (-86% in/-80% ref)", C_BLUE, "*", 210, (90.9, 96.0), "left"),
    ]
    ax2.axhline(96.0, color=C_GRAY, ls=":", lw=1.1, alpha=0.75, zorder=0)

    # Cost-flip trajectory: c=1.0 -> c=0.65 -> c=0.0
    traj_keys = ["offload_coprune_uniform", "offload_coprune_cost_bal", "offload_coprune_cost", "offload_coprune_cost_hi"]
    txs = [s2[f"{k}__bilingual14"]["dec_tps"] for k in traj_keys]
    tys = [s2[f"{k}__gsm8k"]["acc_pct"] for k in traj_keys]
    ax2.plot(txs, tys, "--", color=C_BLUE, alpha=0.55, lw=1.5, zorder=1)
    ax2.text(91.7, 93.6, "+10pp GSM\n(c_res: 1→0)", fontsize=6.5, color=C_BLUE, fontweight="bold", ha="center", va="center")

    for key, lbl, col, mk, sz, (ax_x, ax_y), ha in off_pts:
        xv = s2[f"{key}__bilingual14"]["dec_tps"]
        yv = s2[f"{key}__gsm8k"]["acc_pct"]
        ax2.scatter([xv], [yv], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=3)
        bold = key in ("offload_coprune_cost", "offload_coprune_cost_hi", "offload_coprune_uniform")
        ax2.annotate(
            lbl,
            (xv, yv),
            xytext=(ax_x, ax_y),
            ha=ha,
            va="center",
            fontsize=6.4,
            fontweight="bold" if bold else "normal",
            color=C_BLUE if key == "offload_coprune_cost_hi" else (C_GREEN if key == "offload_coprune_cost" else (C_RED if key == "offload_coprune_uniform" else C_DARK)),
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#cccccc", "lw": 0.45, "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
        )

    ax2.set_xlim(82.0, 98.2)
    ax2.set_ylim(83.8, 100.4)
    ax2.set_xlabel("Offload Bilingual-14 Decode Throughput (tok/s)")
    ax2.set_ylabel("Offload GSM8K-100 Accuracy (%)")
    ax2.set_title("(b) CoPrune-Cost: 5,120-Slot Cache (24GB L4)", fontweight="bold")
    ax2.grid(True)

    # Panel (c): Small-Batch Batch-CoPrune+ (B=4 & B=8 Concurrent --batch-mtp, first 4/8 B14 prompts, 1x run)
    groups = ["B=4 (First 4 B14;\nGSM8K-16)", "B=8 (First 8 B14;\nGSM8K-24)"]
    xg = np.arange(len(groups))
    wb = 0.19
    ar_vals = [s3["batch_ar_B4"]["agg_dec_tps"], s3["batch_ar_B8"]["agg_dec_tps"]]
    un_vals = [s3["batch_unpruned_B4"]["agg_dec_tps"], s3["batch_unpruned_B8"]["agg_dec_tps"]]
    ms_vals = [s3["batch_moespec_B4"]["agg_dec_tps"], s3["batch_moespec_B8"]["agg_dec_tps"]]
    cp_vals = [s3["batch_coprune_exact_anc_B4"]["agg_dec_tps"], s3["batch_coprune_plus_B8"]["agg_dec_tps"]]

    ar_g = [s3["batch_ar_B4"]["gsm_acc_pct"], s3["batch_ar_B8"]["gsm_acc_pct"]]
    un_g = [s3["batch_unpruned_B4"]["gsm_acc_pct"], s3["batch_unpruned_B8"]["gsm_acc_pct"]]
    ms_g = [s3["batch_moespec_B4"]["gsm_acc_pct"], s3["batch_moespec_B8"]["gsm_acc_pct"]]
    cp_g = [s3["batch_coprune_exact_anc_B4"]["gsm_acc_pct"], s3["batch_coprune_plus_B8"]["gsm_acc_pct"]]

    b_ar = ax3.bar(xg - 1.5 * wb, ar_vals, wb, label="Batch AR", color=C_GRAY, edgecolor="black", lw=0.6)
    b_un = ax3.bar(xg - 0.5 * wb, un_vals, wb, label="Unpruned Spec", color=C_RED, edgecolor="black", lw=0.6)
    b_ms = ax3.bar(xg + 0.5 * wb, ms_vals, wb, label="Batch-MoE-Spec", color="#8C564B", edgecolor="black", lw=0.6)
    b_cp = ax3.bar(xg + 1.5 * wb, cp_vals, wb, label="Batch-CoPrune+", color=C_GREEN, edgecolor="black", lw=0.6)

    for bars_g, gs, is_ours, is_un in [
        (b_ar, ar_g, False, False),
        (b_un, un_g, False, True),
        (b_ms, ms_g, False, False),
        (b_cp, cp_g, True, False),
    ]:
        for idx, (bar, gacc) in enumerate(zip(bars_g, gs)):
            h = bar.get_height()
            pct_vs_ar = 100.0 * (h / ar_vals[idx] - 1.0)
            sub = f"{pct_vs_ar:+.1f}%" if is_un else f"{gacc:.0f}%G"
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                h + 3.0,
                f"{h:.0f}\n{sub}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if (is_ours or is_un) else "normal",
                color=C_GREEN if is_ours else (C_RED if is_un else C_DARK),
            )

    ax3.annotate(
        "+7.1% vs AR / +20.1% vs Unpr.\n(95.8% GSM, 0% starved)",
        xy=(1 + 1.5 * wb, cp_vals[1] + 27),
        xytext=(0.98, 266),
        ha="center",
        color=C_GREEN,
        fontsize=6.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": C_GREEN, "lw": 0.7, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.0},
    )
    ax3.set_xticks(xg)
    ax3.set_xticklabels(groups, fontsize=8.0)
    ax3.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax3.set_ylim(0, 298)
    ax3.set_title("(c) Small-Batch Serving (1x Run, First 4/8 B14)", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=6.5, ncol=1)
    ax3.grid(True, axis="y")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig7_luckyspec_v2.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    default_125b = REPO_ROOT / "results_g4" / "qwen125b" / "summary_125b.json"
    default_extra_125b = REPO_ROOT / "results_g4" / "stacking" / "summary_kmcp_v5_paper1.json"
    default_mm = REPO_ROOT / "results_g4" / "multimodel" / "summary_multimodel.json"
    default_t30 = REPO_ROOT / "results_g4" / "cross_engine" / "telemetry_qwen3_30b_a3b.json"
    default_t35 = REPO_ROOT / "results_g4" / "cross_engine" / "telemetry_qwen35_35b_a3b.json"
    default_l4 = REPO_ROOT / "results" / "l4_qwen4_35b_strata_handoff" / "STRATA_QWEN4_L4_PLANB_RESULTS.json"
    default_l4_v2 = REPO_ROOT / "results" / "l4_luckyspec_v2" / "summary_l4_luckyspec_v2.json"
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-125b", type=Path, default=default_125b)
    ap.add_argument("--extra-125b", type=Path, default=default_extra_125b, help="Optional extra JSON merged into 125B summary")
    ap.add_argument("--summary-mm", type=Path, default=default_mm)
    ap.add_argument("--tel-30b", type=Path, default=default_t30)
    ap.add_argument("--tel-35b", type=Path, default=default_t35)
    ap.add_argument("--summary-l4", type=Path, default=default_l4)
    ap.add_argument("--summary-l4-v2", type=Path, default=default_l4_v2)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "out")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    d125 = load_json(args.summary_125b)
    if args.extra_125b and args.extra_125b.exists():
        d125.update(load_json(args.extra_125b))
    fig1_pareto_125b(d125, args.out_dir)
    fig2_coupon_collector_wall(d125, args.out_dir)
    fig3_synergy_ablation(d125, args.out_dir)
    fig4_driftguard_anatomy(d125, args.out_dir)
    n_figs = 4
    if args.summary_mm.exists() and args.tel_30b.exists() and args.tel_35b.exists():
        fig5_cross_model_engine(
            load_json(args.summary_mm),
            load_json(args.tel_30b),
            load_json(args.tel_35b),
            args.out_dir,
        )
        n_figs = 5
    if args.summary_l4.exists():
        fig6_l4_qwen4_strata(load_json(args.summary_l4), args.out_dir)
        n_figs = 6
    if args.summary_l4_v2.exists():
        fig7_luckyspec_v2(load_json(args.summary_l4_v2), args.out_dir)
        n_figs = 7
    print(f"[OK] Generated Revised LuckySpec Figures 1-{n_figs} (PDF + PNG) in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
