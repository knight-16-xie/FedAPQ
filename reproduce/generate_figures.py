"""Render Figures 2, 3 and S6 from the included simulation results."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import sem, t

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "results"
AUDIT_DIR = DATA_DIR / "audits"
OUT_FIGS = HERE.parent / "paper" / "figures"


def configure_sci_boxed_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.85,
        "grid.linewidth": 0.45,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def style_boxed_ax(ax, grid="both"):
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#222222")
        ax.spines[spine].set_linewidth(0.85)
    ax.tick_params(direction="in", which="both", top=True, right=True, length=3.2, width=0.75, color="#222222")
    if grid:
        ax.grid(True, axis=grid, linestyle="--", alpha=0.32, color="#8A94A6", linewidth=0.5)
        ax.set_axisbelow(True)


def save_figure(fig, stem: str):
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIGS / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"Saved {stem}.png", flush=True)


def generate_round_start_w2():
    configure_sci_boxed_style()
    pair = pd.read_csv(AUDIT_DIR / "W2_C_minus_U.csv")
    sim = pd.read_csv(AUDIT_DIR / "sim.csv")
    d = sim[(sim["batch"] != "disjoint") & (sim["environment"] == "W2")]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.38), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.87, wspace=0.35)

    specs = [
        (axes[0], "own_NUM", "(a) W2 own-target NUM (C - U)", "#0072B2", "-6.55 pp (20/20)"),
        (axes[1], "nominal_NUM", "(b) W2 nominal NUM (C - U)", "#D55E00", "+0.14 pp (n.s.)"),
    ]
    for ax, col, title, color, ann in specs:
        style_boxed_ax(ax, grid="both")
        vals = np.sort(pair[col].values * 100.0)
        avg = float(vals.mean())
        hw = float(t.ppf(0.975, len(vals) - 1) * sem(vals))
        ax.axvline(0.0, color="#666666", ls="--", lw=0.9, zorder=1)
        ax.scatter(vals, np.arange(1, len(vals) + 1), s=15, color=color, edgecolors="white", linewidths=0.35, zorder=3)
        ax.errorbar(avg, -1.8, xerr=hw, fmt="D", ms=4.5, color="#153346", ecolor="#153346", capsize=2.8, lw=1.3, zorder=4)
        ax.set_yticks([-1.8, 1, 10, 20])
        ax.set_yticklabels(["Mean", "1", "10", "20"])
        ax.set_ylim(-3.6, 21.8)
        ax.set_xlabel("Paired difference (pp)")
        ax.set_title(title, loc="left", pad=6.0)
        ax.text(
            0.05, 0.94, ann, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.0, fontweight="bold", color=color,
            bbox=dict(facecolor="white", edgecolor="#DDDDDD", linewidth=0.5, pad=1.8, alpha=0.94),
        )
    axes[0].set_ylabel("Cohort rank")

    ax = axes[2]
    style_boxed_ax(ax, grid="both")
    ax.set_title("(c) Continuous duration $d$", loc="left", pad=6.0)
    xx = np.arange(3)
    for arm, color, marker in [("C", "#0072B2", "o"), ("U", "#009E73", "s")]:
        g = d[d["arm"] == arm].groupby("duration")
        ax.plot(xx, g["own_NUM"].mean().values * 100.0, f"-{marker}", color=color, ms=4.3, label=f"{arm} own")
        ax.plot(xx, g["nominal_NUM"].mean().values * 100.0, f"--{marker}", color=color, ms=4.3, mfc="white", label=f"{arm} nom.")
    ax.set_xticks(xx)
    ax.set_xticklabels(["100", "200", "400"])
    ax.set_xlabel("Required continuous time $d$ (s)")
    ax.set_ylabel("Unmet mass (%)")
    ax.set_ylim(37.5, 61.5)
    leg = ax.legend(
        loc="upper left", ncol=2, fontsize=6.6, frameon=True,
        facecolor="white", edgecolor="#CCCCCC", framealpha=0.94,
        columnspacing=0.9, handlelength=1.7, borderpad=0.3,
    )
    leg.get_frame().set_linewidth(0.6)

    save_figure(fig, "fig2_round_start")


def generate_ablations():
    configure_sci_boxed_style()
    df_po = pd.read_csv(DATA_DIR / "phase2_partial_obs.csv")
    df_sens = pd.read_csv(DATA_DIR / "phase2_sensitivity.csv")
    df_qh = pd.read_csv(DATA_DIR / "phase2_queue_handling.csv")
    clock = pd.read_csv(AUDIT_DIR / "clock.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.95))
    fig.subplots_adjust(left=0.088, right=0.935, bottom=0.105, top=0.93, wspace=0.33, hspace=0.36)

    # Panel (a): Check-in retention probability q (retention & known-q rescaling)
    ax = axes[0, 0]
    ax.set_title("(a) Check-in retention sensitivity (FLASH main)", loc="left", pad=6.5)
    style_boxed_ax(ax, grid="both")
    sub_plug = df_po[(df_po["batch"] == "main") & (df_po["mode"] == "checkin_drop_plugin")].sort_values("param", ascending=False)
    sub_deb = df_po[(df_po["batch"] == "main") & (df_po["mode"] == "checkin_drop_debiased")].sort_values("param", ascending=False)
    q1 = sub_plug[sub_plug["param"] == 1.0]
    sub_deb_full = pd.concat([q1, sub_deb], ignore_index=True).sort_values("param", ascending=False)

    ax.errorbar(sub_plug["param"], sub_plug["B_T_mean"], yerr=sub_plug["B_T_ci95"],
                fmt="o-", color="#0072B2", capsize=2.5, label=r"Standard plug-in ($B_T$)")
    ax.errorbar(sub_deb_full["param"], sub_deb_full["B_T_mean"], yerr=sub_deb_full["B_T_ci95"],
                fmt="s--", color="#009E73", capsize=2.5, label=r"Known-$q$ rescaled ($B_T$)")
    ax.set_xlabel(r"Check-in retention prob. $q$")
    ax.set_ylabel(r"Terminal backlog $B_T$")
    ax.set_xticks([1.0, 0.9, 0.7, 0.5])
    ax.set_xlim(1.05, 0.45)
    ax.set_ylim(0, 42)
    ax_r = ax.twinx()
    ax_r.plot(sub_plug["param"], sub_plug["retention_mean"] * 100, "^:", color="#D55E00", lw=1.2, ms=4.2, label="Retention (plug-in)")
    ax_r.plot(sub_deb_full["param"], sub_deb_full["retention_mean"] * 100, "v:", color="#8064A2", lw=1.2, ms=4.2, label=r"Retention (known-$q$)")
    ax_r.set_ylabel("Retention $R$ (%)", color="#4A5568")
    ax_r.set_ylim(45, 96)
    ax_r.tick_params(direction="in", length=3.0, width=0.7, labelsize=8.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.93)
    leg.get_frame().set_linewidth(0.6)

    # Panel (b): Warm-up W sweep (common window 145–200) on FLASH main
    ax = axes[0, 1]
    ax.set_title("(b) Warm-up window " + r"$W$" + " (rounds 145\u2013200)", loc="left", pad=6.5)
    style_boxed_ax(ax, grid="both")
    sub_w = df_sens[(df_sens["batch"] == "main") & (df_sens["param_name"] == "W") & (df_sens["window"] == "common_145_200")].sort_values("param_val")
    ax.errorbar(sub_w["param_val"], sub_w["own_NUM_mean"], yerr=sub_w["own_NUM_ci95"],
                fmt="o-", color="#0072B2", capsize=2.5, label=r"Own-target NUM")
    ax.errorbar(sub_w["param_val"], sub_w["nominal_NUM_mean"], yerr=sub_w["nominal_NUM_ci95"],
                fmt="s--", color="#757575", capsize=2.5, label=r"Nominal NUM")
    ax.set_xlabel(r"Warm-up freeze round $W$")
    ax.set_ylabel("Normalized unmet mass (NUM)")
    ax.set_xticks([20, 40, 72, 144])
    ax.set_ylim(0.18, 0.64)
    ax_w2 = ax.twinx()
    ax_w2.errorbar(sub_w["param_val"], sub_w["retention_mean"] * 100, yerr=sub_w["retention_ci95"] * 100,
                   fmt="D:", color="#D55E00", capsize=2.2, lw=1.2, label="Retention $R$ (%)")
    ax_w2.set_ylabel("Retention $R$ (%)")
    ax_w2.set_ylim(44, 88)
    ax_w2.tick_params(direction="in", length=3.0, width=0.7, labelsize=8.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_w2.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.93)
    leg.get_frame().set_linewidth(0.6)

    # Panel (c): Marginal cap beta sweep + W-queue handling modes
    ax = axes[1, 0]
    ax.set_title(r"(c) Cap factor $\beta$ and queue handling at $W$", loc="left", pad=6.5)
    style_boxed_ax(ax, grid="both")
    sub_b = df_sens[(df_sens["batch"] == "main") & (df_sens["param_name"] == "beta") & (df_sens["window"] == "own")].sort_values("param_val")
    ax.errorbar(sub_b["param_val"], sub_b["B_T_mean"], yerr=sub_b["B_T_ci95"],
                fmt="o-", color="#0072B2", capsize=2.5, label=r"Retain ($\beta$ sweep)")
    q_reset = df_qh[(df_qh["batch"] == "main") & (df_qh["queue_mode"] == "reset")].iloc[0]
    q_resc = df_qh[(df_qh["batch"] == "main") & (df_qh["queue_mode"] == "rescale")].iloc[0]
    ax.errorbar([0.90], [q_resc["B_T_mean"]], yerr=[q_resc["B_T_ci95"]], fmt="s", color="#009E73", capsize=2.5, ms=5.5, label="Rescale at $W$")
    ax.errorbar([0.90], [q_reset["B_T_mean"]], yerr=[q_reset["B_T_ci95"]], fmt="^", color="#CC79A7", capsize=2.5, ms=5.5, label="Reset at $W$")
    ax.set_xlabel(r"Marginal cap multiplier $\beta$")
    ax.set_ylabel(r"Terminal backlog $B_T$")
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0, 36)
    ax_b2 = ax.twinx()
    ax_b2.plot(sub_b["param_val"], sub_b["retention_mean"] * 100, "D:", color="#D55E00", lw=1.2, ms=4.0, label="Retention $R$ (%)")
    ax_b2.set_ylabel("Retention $R$ (%)")
    ax_b2.set_ylim(50, 85)
    ax_b2.tick_params(direction="in", length=3.0, width=0.7, labelsize=8.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.93)
    leg.get_frame().set_linewidth(0.6)

    # Panel (d): Elapsed 24-hour readiness profile (W0 vs round-start) across 20 cohorts
    ax = axes[1, 1]
    ax.set_title("(d) Elapsed 24-hour readiness profile (20 cohorts)", loc="left", pad=6.5)
    style_boxed_ax(ax, grid="both")
    for elig, col, sty, lab in [
        ("window", "#0072B2", "-", "W0 window (12.3 \u2192 11.0)"),
        ("start", "#009E73", "--", "Round-start (10.6 \u2192 9.7)"),
    ]:
        sub_c = clock[(clock["clock"] == "elapsed") & (clock["period"] == "all") & (clock["eligibility"] == elig)]
        g = sub_c.groupby("hour")["mean_per_100"]
        mu = g.mean()
        ci = g.sem() * t.ppf(0.975, 19)
        ax.plot(mu.index, mu.values, ls=sty, color=col, lw=1.45, label=lab)
        ax.fill_between(mu.index, mu.values - ci.values, mu.values + ci.values, color=col, alpha=0.14, linewidth=0)
    ax.axvspan(0, 13.3, color="#FDEBD0", alpha=0.35, zorder=0, label="Warm-up $t\\leq 40$ (13.3 h)")
    ax.set_xlabel("Elapsed hour modulo 24 (72 rounds = 24 h)")
    ax.set_ylabel("Active clients per round ($N=100$)")
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_ylim(6.0, 17.8)
    leg = ax.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.92)
    leg.get_frame().set_linewidth(0.6)

    save_figure(fig, "figS6_ablations")


if __name__ == "__main__":
    if __package__:
        from .run_stability import plot_stability
    else:
        from run_stability import plot_stability

    # Each plot has its own typography and axis styling.
    with plt.rc_context():
        generate_round_start_w2()
    with plt.rc_context(), np.load(DATA_DIR / "stability_trajectories.npz", allow_pickle=False) as curves:
        plot_stability(curves)
    with plt.rc_context():
        generate_ablations()
