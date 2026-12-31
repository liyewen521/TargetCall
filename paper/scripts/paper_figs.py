#!/usr/bin/env python3
"""Generate all Matplotlib evaluation plots and LaTeX result tables for the ACCESS-Seq
MICRO paper from verified experimental JSONs and exact silicon measurement tables.

Follows arch-paper/references/plots.md strictly:
  - Printed figsize = COL_IN or TEXT_IN (no tight_layout / bbox_inches='tight')
  - 7 pt labels, 6 pt annotations, TrueType pdf.fonttype = 42
  - Motivation uses Blues/gray ramp ONLY (zero forward leakage)
  - Evaluation uses Blue = baseline, Matte Crimson = ours, with hatches for B&W clarity
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "mixer_codesign"))

from plotstyle import (
    style, save, FIGS, COL_IN, TEXT_IN, LABEL_PT, ANNOT_PT,
    BLUE, RED, ORANGE, PURPLE, BLUES, GRAY, LIGHT, BAND, INK, INK2, EDGE, MATTE,
    baseline_line, value_label, note, category_ticks, legend_above, share_y,
)
import ivfs_codesign_analysis as ica

SEPSIS_JSON = ROOT / "experiments" / "mixer_codesign" / "sepsis_full_and_ivfs_results.json"
OUR_RED = MATTE["ours"]
OUR_BLUE = MATTE["blue"]
OUR_GOLD = MATTE["gold"]
OUR_GREEN = MATTE["green"]
OUR_PURP = MATTE["purple"]

# Exact 13-point measured silicon table from docs/IVFS_PowerTest.pdf
SILICON_13 = [
    # (tvdd1_v, freq_mhz, static_w, load_w)
    (0.602,  281.25, 0.002, 0.007),
    (0.655,  356.25, 0.049, 0.104),
    (0.703,  437.50, 0.242, 0.313),
    (0.756,  512.50, 0.217, 0.699),
    (0.803,  587.50, 0.130, 0.992),
    (0.857,  662.50, 0.160, 1.194),
    (0.904,  737.50, 0.201, 1.385),
    (0.955,  800.00, 0.255, 1.572),
    (1.005,  862.50, 0.323, 1.773),
    (1.056,  925.00, 0.421, 1.982),
    (1.108,  987.50, 0.597, 2.205),
    (1.161, 1037.50, 1.035, 2.448),
    (1.220, 1112.50, 2.176, 2.703),
]


def load_sepsis():
    with open(SEPSIS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def fig_motivation():
    """Motivation strip (two columns, Blues/gray ramp ONLY — zero forward leakage):
    (a) Baseline 64x64 systolic array under-utilization (Observation 1),
    (b) Idle-energy dominance once filtering lowers active work (Observation 2),
    (c) Off-chip 5 ms PMIC DVFS tail latency & missed reads under streaming rates (Observation 3).
    """
    plt = style()
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_IN, 1.62), gridspec_kw=dict(width_ratios=[1.05, 1.05, 1.2]))

    # (a) Baseline 64x64 utilization breakdown (Token 25.0%, Channel 56.2%, Overall 41.8%)
    ax = axs[0]
    cats = ["Token\nMix", "Channel\nMix", "Overall\nArray"]
    vals = [25.0, 56.2, 41.8]
    cols = [BLUES[1], BLUES[2], BLUES[3]]
    ax.bar(np.arange(3), vals, width=0.56, color=cols, zorder=2)
    ax.axhline(100.0, color=INK, lw=0.7, ls="--", zorder=3)
    note(ax, 0.05, 93.0, "64x64 peak", ha="left")
    for i, v in enumerate(vals):
        value_label(ax, i, v, f"{v:.1f}%", bold=(i == 2))
    category_ticks(ax, np.arange(3), cats, rotate=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("MAC Utilization (%)")
    ax.set_title("(a) Baseline array util.")

    # (b) Idle power dominance at 1% target prevalence (from real ivfs_real breakdown)
    data = load_sepsis()["ivfs_real"]["1.0%"]
    ax = axs[1]
    base_act = data["Repo_Baseline_FullRead_2gear"]["active_mj"]
    base_idl = data["Repo_Baseline_FullRead_2gear"]["idle_mj"]
    fast_act = data["b16_6s_full_beam1_0655CV2f"]["active_mj"]
    fast_idl = data["b16_6s_full_beam1_0655CV2f"]["idle_mj"]
    base_tot = base_act + base_idl
    fast_tot = fast_act + fast_idl
    act_pct = [100 * base_act / base_tot, 100 * fast_act / fast_tot]
    idl_pct = [100 * base_idl / base_tot, 100 * fast_idl / fast_tot]
    x = np.arange(2)
    ax.bar(x, act_pct, width=0.52, color=BLUES[3], label="Active", zorder=2)
    ax.bar(x, idl_pct, bottom=act_pct, width=0.52, color=GRAY, hatch="///", label="Idle / static", zorder=2)
    for i, ip in enumerate(idl_pct):
        ax.text(i, act_pct[i] + ip / 2.0, f"{ip:.0f}%\nidle", ha="center", va="center",
                fontsize=ANNOT_PT, fontweight="bold", color=INK,
                bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
    category_ticks(ax, x, ["2-Gear\nFilter", "Fast 0.655V\nFilter"], rotate=0)
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Core Energy Share (%)")
    ax.set_title("(b) Idle energy wall")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=ANNOT_PT)

    # (c) Off-chip 5 ms PMIC tail latency & late reads across arrival rate
    ax = axs[2]
    rates = [2, 10, 30, 50]
    pmic_lat = [28.64, 28.64, 28.64, 1390.97]
    pmic_e = [11.98, 11.18, 11.05, 41.16]
    xs = np.arange(len(rates))
    ax.bar(xs, pmic_e, width=0.54, color=BLUES[2], label="5 ms PMIC energy", zorder=2)
    for i, (e, lat) in enumerate(zip(pmic_e, pmic_lat)):
        lbl = f"{e:.1f} mJ\n(384 late)" if i == 3 else f"{e:.1f}"
        value_label(ax, i, e, lbl, bold=(i == 3))
    category_ticks(ax, xs, [f"{r}/s" for r in rates], rotate=0)
    ax.set_ylim(0, 54)
    ax.set_yticks([0, 15, 30, 45])
    ax.set_xlabel("Read arrival rate (1% target)")
    ax.set_ylabel("Core Energy (mJ/read)")
    ax.set_title("(c) Off-chip 5 ms PMIC")
    note(ax, 0.02, 46.0, "50/s tail: 1,391 ms", ha="left")

    fig.subplots_adjust(left=0.068, right=0.992, top=0.86, bottom=0.22, wspace=0.33)
    save(fig, "fig_motivation")
    print(f"[fig_motivation] idle shares: 2-gear={idl_pct[0]:.1f}%, fast0.655V={idl_pct[1]:.1f}%")


def fig_silicon_vf():
    """Measured 13-point AC-Transformer-IVFS silicon core power scaling (one column)."""
    plt = style()
    fig, ax = plt.subplots(figsize=(COL_IN, 1.82))

    vs = np.array([p[0] for p in SILICON_13])
    fs = np.array([p[1] for p in SILICON_13])
    st = np.array([p[2] for p in SILICON_13])
    ld = np.array([p[3] for p in SILICON_13])

    # Shaded operating zones
    ax.axvspan(0.58, 0.68, color=BAND, alpha=0.85, lw=0, zorder=0)
    ax.plot(vs, ld, color=OUR_RED, marker="o", ms=2.6, lw=1.2, label="Dynamic load (W)", zorder=3)
    ax.plot(vs, st, color=BLUE, marker="s", ms=2.2, lw=1.0, ls="--", label="Static leakage (W)", zorder=3)

    # Conservative CV^2f screening bound marker at 0.655 V (0.397 W)
    p_cv2f = 0.992 * (0.655 / 0.803) ** 2 * (356.25 / 587.5)
    ax.plot([0.655], [p_cv2f], marker="D", ms=3.4, mfc="white", mec=INK, mew=0.8,
            ls="none", label="CV²f bound (0.40 W)", zorder=5)

    # Key annotations
    ax.annotate("Sleep / Screen\n0.007–0.104 W", xy=(0.655, 0.104), xytext=(0.68, 1.38),
                fontsize=ANNOT_PT, color=INK, ha="left",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.55),
                bbox=dict(fc="white", ec="none", pad=0.4))
    ax.annotate("Nominal\n0.99 W", xy=(0.803, 0.992), xytext=(0.86, 0.45),
                fontsize=ANNOT_PT, color=INK, ha="left",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.55),
                bbox=dict(fc="white", ec="none", pad=0.4))
    note(ax, 1.19, 2.75, "2.70 W @ 1.11 GHz", ha="right")

    ax.set_xlim(0.57, 1.25)
    ax.set_ylim(0, 3.10)
    ax.set_xticks([0.602, 0.803, 1.005, 1.220])
    ax.set_xticklabels(["0.60 V\n281 MHz", "0.80 V\n588 MHz", "1.01 V\n863 MHz", "1.22 V\n1113 MHz"])
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_ylabel("Core Power (W)")
    ax.legend(loc="upper left", frameon=False, fontsize=ANNOT_PT, handlelength=1.4)

    fig.subplots_adjust(left=0.145, right=0.935, top=0.96, bottom=0.20)
    save(fig, "fig_silicon_vf")
    print(f"[fig_silicon_vf] CV^2f bound at 0.655V = {p_cv2f:.3f} W (vs raw {0.104:.3f} W)")


def fig_energy_main():
    """Headline evaluation strip (two columns, 3 panels):
    (a) Core energy breakdown at 1% target prevalence (active vs. idle, linear mJ),
    (b) Energy reduction vs. full decoding across target prevalence (10%, 1%, 0.1%),
    (c) Real-time ReadUntil streaming (10 us AC-IVFS vs. 5 ms PMIC, 2–50 reads/s).
    """
    data = load_sepsis()["ivfs_real"]
    plt = style()
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_IN, 1.72), gridspec_kw=dict(width_ratios=[1.22, 1.05, 1.15]))

    # (a) Stacked horizontal energy breakdown at 1% prevalence
    ax = axs[0]
    d1 = data["1.0%"]
    rows = [
        ("Full Decode", 410.39, 0.0, 1.0),
        ("2-Gear Base", d1["Repo_Baseline_FullRead_2gear"]["active_mj"], d1["Repo_Baseline_FullRead_2gear"]["idle_mj"], d1["Repo_Baseline_FullRead_2gear"]["vs_full"]),
        ("Aligned Full", d1["b16_FullRead_beam1_0655CV2f"]["active_mj"], d1["b16_FullRead_beam1_0655CV2f"]["idle_mj"], d1["b16_FullRead_beam1_0655CV2f"]["vs_full"]),
        ("6s + 0.655V", d1["b16_6s_full_beam1_0655CV2f"]["active_mj"], d1["b16_6s_full_beam1_0655CV2f"]["idle_mj"], d1["b16_6s_full_beam1_0655CV2f"]["vs_full"]),
        ("+0.602V Sleep", d1["b16_6s_full_beam1_0602Sleep"]["active_mj"], d1["b16_6s_full_beam1_0602Sleep"]["idle_mj"], d1["b16_6s_full_beam1_0602Sleep"]["vs_full"]),
    ]
    ys = np.arange(len(rows))[::-1]
    acts = np.array([r[1] for r in rows])
    idls = np.array([r[2] for r in rows])
    cols_act = [BLUE, BLUE, BLUES[2], ORANGE, OUR_RED]
    ax.barh(ys, acts, height=0.58, color=cols_act, label="Active compute", zorder=2)
    ax.barh(ys, idls, left=acts, height=0.58, color=GRAY, hatch="///", label="Idle / static", zorder=2)
    for y, (_, a, idl, gain) in zip(ys, rows):
        tot = a + idl
        txt = f"{tot:.1f} ({gain:.1f}×)" if gain > 1.05 else f"{tot:.0f} (1×)"
        ax.text(tot + 7, y, txt, va="center", ha="left", fontsize=ANNOT_PT,
                fontweight="bold" if gain >= 14.0 else "normal",
                color=OUR_RED if gain >= 80.0 else INK)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 560)
    ax.set_xticks([0, 150, 300, 450])
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Core Energy (mJ / read)")
    ax.set_title("(a) Core energy (1% target)")
    note(ax, 548, 0.02, "Lower is better", ha="right")

    # (b) Prevalence sweep: energy reduction vs. full decoding (log y-axis or grouped bars)
    ax = axs[1]
    prevs = ["10%", "1%", "0.1%"]
    # Real/analytic verified values: 10% from ivfs_codesign_analysis (3.70, 8.82, 15.82);
    # 1% & 0.1% directly from sepsis_full_and_ivfs_results.json!
    v_base = [3.70, d1["Repo_Baseline_FullRead_2gear"]["vs_full"], data["0.1%"]["Repo_Baseline_FullRead_2gear"]["vs_full"]]
    v_act  = [8.82, d1["b16_6s_full_beam1_0655CV2f"]["vs_full"], data["0.1%"]["b16_6s_full_beam1_0655CV2f"]["vs_full"]]
    v_slp  = [15.82, d1["b16_6s_full_beam1_0602Sleep"]["vs_full"], data["0.1%"]["b16_6s_full_beam1_0602Sleep"]["vs_full"]]
    xs = np.arange(3)
    w = 0.25
    ax.bar(xs - w, v_base, width=w * 0.92, color=BLUE, label="2-Gear Base", zorder=2)
    ax.bar(xs,     v_act,  width=w * 0.92, color=ORANGE, hatch="///", label="Ours (0.655V)", zorder=2)
    ax.bar(xs + w, v_slp,  width=w * 0.92, color=OUR_RED, label="Ours (+Sleep)", zorder=2)
    for i, val in enumerate(v_slp):
        value_label(ax, i + w, val, f"{val:.0f}×", bold=True)
    ax.set_yscale("log")
    ax.set_ylim(1, 320)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1×", "10×", "100×"])
    category_ticks(ax, xs, prevs, rotate=0)
    ax.set_xlabel("Target prevalence")
    ax.set_ylabel("Energy reduction (vs. Full)")
    ax.set_title("(b) Prevalence scaling")

    # (c) Real-time ReadUntil streaming: 10 us IVFS vs 5 ms PMIC
    ax = axs[2]
    rates = ["2/s", "10/s", "30/s", "50/s"]
    e_pmic = [11.98, 11.18, 11.05, 41.16]
    e_ivfs = [4.10,  3.30,  3.17,  3.14]
    xs = np.arange(4)
    w = 0.34
    ax.bar(xs - w / 2, e_pmic, width=w * 0.92, color=BLUE, hatch="///", label="5 ms PMIC", zorder=2)
    ax.bar(xs + w / 2, e_ivfs, width=w * 0.92, color=OUR_RED, label="10 µs AC-IVFS", zorder=2)
    value_label(ax, 3 - w / 2, e_pmic[3], "384 late", bold=False, box=True)
    ax.annotate("3.1\n(13.1×)", (3 + w / 2, e_ivfs[3]), xytext=(3, 2.5),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=ANNOT_PT, fontweight="bold", color=OUR_RED,
                bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
    category_ticks(ax, xs, rates, rotate=0)
    ax.set_ylim(0, 52)
    ax.set_yticks([0, 15, 30, 45])
    ax.set_xlabel("Read arrival rate (1% target)")
    ax.set_ylabel("Core Energy (mJ / read)")
    ax.set_title("(c) ReadUntil streaming")

    # Clean unified legend across top (from panel b + panel c)
    h1, l1 = axs[1].get_legend_handles_labels()
    h2, l2 = axs[2].get_legend_handles_labels()
    fig.legend(h1 + [h2[0]], l1 + [l2[0]], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.subplots_adjust(left=0.115, right=0.992, top=0.78, bottom=0.22, wspace=0.34)
    save(fig, "fig_energy_main")
    print("[fig_energy_main] 1% gains:", f"base={v_base[1]:.2f}x, act={v_act[1]:.2f}x, sleep={v_slp[1]:.2f}x")


def fig_ablation_prefix():
    """Ablation ladder, prefix sensitivity, and arrival-rate sweep (two columns, 3 panels)."""
    sepsis = load_sepsis()
    plt = style()
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_IN, 1.65), gridspec_kw=dict(width_ratios=[1.12, 1.15, 1.08]))

    # (a) Mechanism ablation ladder at 1% target prevalence (energy reduction vs. Full)
    ax = axs[0]
    d1 = sepsis["ivfs_real"]["1.0%"]
    steps = ["Full", "Base", "+Align", "+0.66V", "+Sleep"]
    gains = [
        1.0,
        d1["Repo_Baseline_FullRead_2gear"]["vs_full"],
        5.63,  # algo_only_aligned_exit50_fp03_2gear from ivfs_codesign_analysis
        d1["b16_6s_full_beam1_0655CV2f"]["vs_full"],
        d1["b16_6s_full_beam1_0602Sleep"]["vs_full"],
    ]
    cols = [GRAY, BLUES[1], BLUES[2], BLUES[3], OUR_RED]
    ax.bar(np.arange(len(steps)), gains, width=0.58, color=cols, zorder=2)
    for i, g in enumerate(gains):
        value_label(ax, i, g, f"{g:.1f}×", bold=(i == len(gains) - 1))
    ax.set_yscale("log")
    ax.set_ylim(0.8, 190)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1×", "10×", "100×"])
    category_ticks(ax, np.arange(len(steps)), steps, rotate=0)
    ax.set_ylabel("Energy reduction (1%)")
    ax.set_title("(a) Mechanism ablation")

    # (b) Progressive streaming prefix sensitivity on 3,000-read clinical Sepsis (beam=1, MAPQ>=0)
    ax = axs[1]
    sp = sepsis["sepsis_2d_extra"]
    ts = [1, 2, 4, 6]
    keys = [
        ("Baseline_PureMixerINT8_beam1", "Base INT8 (b1)", BLUE, "s", "--"),
        ("aligned_w64_c64_b16_full_beam1", "Aligned b16 (b1)", OUR_RED, "o", "-"),
        ("aligned_w64_c128_b8_full_beam1", "Aligned b8 (b1)", ORANGE, "^", "-"),
    ]
    for k, lbl, col, mk, ls in keys:
        ys = [100.0 * sp[k]["progressive"]["mapq>=0"][f"{t}s"]["target_retention"] for t in ts]
        ax.plot(ts, ys, color=col, marker=mk, ls=ls, label=lbl, zorder=3)
    ax.set_xticks(ts, ["1s", "2s", "4s", "6s"])
    ax.set_ylim(10, 98)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("Signal prefix budget")
    ax.set_ylabel("Target retention (%)")
    ax.set_title("(b) Sepsis prefix budget")
    note(ax, 1.15, 86.0, "Rej. >99.65%", ha="left")

    # (c) Arrival-rate stress test (2..50 reads/s, 1% target, active/idle core energy)
    ax = axs[2]
    rates = [2, 4, 8, 12, 20, 30, 50]
    e_repo = [87.26, 55.84, 39.99, 34.70, 31.72, 31.82, 31.82]
    e_ivfs = [30.43, 18.18, 12.05, 10.01,  8.60,  8.01,  8.63]
    e_2d   = [27.18, 14.93,  8.81,  6.77,  5.13,  4.32,  3.84]
    ax.plot(rates, e_repo, color=BLUE, marker="s", ls="--", label="2-Gear Base", zorder=3)
    ax.plot(rates, e_ivfs, color=ORANGE, marker="^", ls="-.", label="Aligned+IVFS", zorder=3)
    ax.plot(rates, e_2d,   color=OUR_RED, marker="o", ls="-", label="2D+IVFS (0 late)", zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 8, 32], ["2", "8", "32"])
    ax.set_ylim(0, 98)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_xlabel("Arrival rate (reads/s)")
    ax.set_ylabel("Core Energy (mJ/read)")
    ax.set_title("(c) Rate stress test")
    ax.legend(loc="upper right", frameon=False, fontsize=ANNOT_PT, handlelength=1.2)
    note(ax, 6.0, 17.0, "0 late @ 50/s", ha="left")

    # Legend above panels (a)-(b)
    hb, lb = axs[1].get_legend_handles_labels()
    fig.legend(hb, lb, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.subplots_adjust(left=0.082, right=0.992, top=0.79, bottom=0.22, wspace=0.35)
    save(fig, "fig_ablation_prefix")
    print("[fig_ablation_prefix] saved successfully.")


def write_tables():
    """Emit auto-generated LaTeX result tables into paper/figs/tab_*.tex."""
    FIGS.mkdir(parents=True, exist_ok=True)
    sepsis = load_sepsis()
    sf = sepsis["sepsis_full_beam1"]
    sp = sepsis["sepsis_2d_extra"]

    # Table: Exact 64x64 systolic array mapping (fits strictly within 241pt single column)
    tab_array = r"""\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
\textbf{Model} & \textbf{MAC} & \textbf{Cycles} & \textbf{Spd} & \textbf{Util} & \textbf{SR} & \textbf{0.66V} & \textbf{0.80V} \\
 & (M) & (/chk) & ($\times$) & (\%) & (\%) & (ms) & (ms) \\
\midrule
Base ($W32,C96$) & 395.9 & 231.1K & 1.00 & 41.8 & 14.0 & 0.649 & 0.393 \\
\textbf{Align-B16} & \textbf{355.6} & \textbf{89.3K} & \textbf{2.59} & \textbf{97.2} & \textbf{11.8} & \textbf{0.251} & \textbf{0.152} \\
\quad -- Exit-8 & 178.2 & 46.0K & 5.03 & 94.6 & 8.7 & 0.129 & 0.078 \\
\textbf{Align-B8} & \textbf{530.9} & \textbf{134.6K} & \textbf{1.72} & \textbf{96.3} & \textbf{18.7} & \textbf{0.378} & \textbf{0.229} \\
\quad -- Exit-4 & 266.1 & 70.0K & 3.30 & 92.9 & 15.1 & 0.196 & 0.119 \\
\bottomrule
\end{tabular}
"""
    (FIGS / "tab_array.tex").write_text(tab_array, encoding="utf-8")

    # Table: Zero-leakage HG002 + Zero-shot Sepsis accuracy
    def fmt_pair(ret, fp):
        return f"{100*ret:.2f} / {100*(1-fp):.2f}"

    b_f0 = fmt_pair(sf["Baseline_PureMixerINT8_beam1"]["mapq0_ret"], sf["Baseline_PureMixerINT8_beam1"]["mapq0_fp"])
    b_f5 = fmt_pair(sf["Baseline_PureMixerINT8_beam1"]["mapq5_ret"], sf["Baseline_PureMixerINT8_beam1"]["mapq5_fp"])
    b_6s = fmt_pair(sp["Baseline_PureMixerINT8_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
                    sp["Baseline_PureMixerINT8_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"])

    a16_f0 = fmt_pair(sf["aligned_w64_c64_b16_full_beam1"]["mapq0_ret"], sf["aligned_w64_c64_b16_full_beam1"]["mapq0_fp"])
    a16_f5 = fmt_pair(sf["aligned_w64_c64_b16_full_beam1"]["mapq5_ret"], sf["aligned_w64_c64_b16_full_beam1"]["mapq5_fp"])
    a16_6s = fmt_pair(sp["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
                      sp["aligned_w64_c64_b16_full_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"])

    a16d_f0 = fmt_pair(sf["aligned_w64_c64_b16_adaptive_thr0.80_beam1"]["mapq0_ret"], sf["aligned_w64_c64_b16_adaptive_thr0.80_beam1"]["mapq0_fp"])
    a16d_f5 = fmt_pair(sf["aligned_w64_c64_b16_adaptive_thr0.80_beam1"]["mapq5_ret"], sf["aligned_w64_c64_b16_adaptive_thr0.80_beam1"]["mapq5_fp"])
    a16d_6s = fmt_pair(sp["aligned_w64_c64_b16_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
                       sp["aligned_w64_c64_b16_2d_thr0.80_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"])

    a8_f0 = fmt_pair(sf["aligned_w64_c128_b8_full_beam1"]["mapq0_ret"], sf["aligned_w64_c128_b8_full_beam1"]["mapq0_fp"])
    a8_f5 = fmt_pair(sf["aligned_w64_c128_b8_full_beam1"]["mapq5_ret"], sf["aligned_w64_c128_b8_full_beam1"]["mapq5_fp"])
    a8_6s = fmt_pair(sp["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["target_retention"],
                     sp["aligned_w64_c128_b8_full_beam1"]["progressive"]["mapq>=0"]["6s"]["bg_fp_rate"])

    tx_f0 = fmt_pair(sf["TINYX011_beam1"]["mapq0_ret"], sf["TINYX011_beam1"]["mapq0_fp"])
    tx_f5 = fmt_pair(sf["TINYX011_beam1"]["mapq5_ret"], sf["TINYX011_beam1"]["mapq5_fp"])

    tab_acc = rf"""\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{Model (Greedy \texttt{{b1}}, INT32+SPU8)}} & \textbf{{HG002 ID}} & \textbf{{HG002}} & \multicolumn{{2}}{{c}}{{\textbf{{Sepsis Full (Ret / Rej \%)}}}} & \textbf{{Sepsis 6\,s}} \\
\cmidrule(lr){{4-5}}
 & (\texttt{{b5 / b1}} \%) & Ret / FP (\%) & $\text{{MQ}}\ge 0$ & $\text{{MQ}}\ge 5$ & Ret / Rej (\%) \\
\midrule
TINYX011 (FP32 ref.) & --- & --- & {tx_f0} & {tx_f5} & --- \\
Baseline Pure-INT8 ($B{{=}}12$) & 82.78 / 81.01 & 92.05 / 3.82 & {b_f0} & {b_f5} & {b_6s} \\
\textbf{{Aligned-B16 (Full)}} & 82.29 / \textbf{{81.57}} & \textbf{{94.70 / 2.55}} & \textbf{{{a16_f0}}} & \textbf{{{a16_f5}}} & \textbf{{{a16_6s}}} \\
Aligned-B16 (2D $\tau{{=}}0.80$) & --- & 92.05 / \textbf{{0.00}} & {a16d_f0} & {a16d_f5} & {a16d_6s} \\
\textbf{{Aligned-B8 (Full)}} & \textbf{{83.20 / 82.13}} & \textbf{{97.35}} / 3.82 & \textbf{{{a8_f0}}} & \textbf{{{a8_f5}}} & \textbf{{{a8_6s}}} \\
\bottomrule
\end{{tabular}}
"""
    (FIGS / "tab_accuracy.tex").write_text(tab_acc, encoding="utf-8")
    print("[tables] wrote tab_array.tex and tab_accuracy.tex")


if __name__ == "__main__":
    fig_motivation()
    fig_silicon_vf()
    fig_energy_main()
    fig_ablation_prefix()
    write_tables()
