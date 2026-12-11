#!/usr/bin/env python3
"""Stage 2 publication figure & Table 4 generator for revised_20261210.

- Computes new Table 4 (per-class cumulative selection rates + within-seed Max/Min ratio)
  from audited fig2_seed_values.csv.
- Generates alternative compact boxed Cleveland dot-and-95%-CI plot (alt_fig2_dotplot.pdf/png).
- Regenerates all experimental figures (fig3..fig7 -> manuscript Fig. 2..Fig. 6) with:
  * Full 4-spine closed black frames (0.8 pt, #111111) matching SCI reference style
  * Framed white legends (frameon=True, edgecolor=#CCCCCC, framealpha=0.92) with zero data overlap
  * Times New Roman text + Computer Modern ('cm') math glyphs matching IEEEtran + amsmath
  * TrueType/Type-42 vector font embedding (pdf.fonttype = 42)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy import stats

REPRO_DIR = Path(__file__).resolve().parent
ROOT = REPRO_DIR.parent
EVIDENCE_DIR = REPRO_DIR / "data"
OCT_DATA_DIR = REPRO_DIR / "data"
OUT_FIGS = REPRO_DIR / "figures"
OUT_TEX_FIGS = ROOT / "paper" / "figures"
OUT_DATA = REPRO_DIR / "data"

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W = 40
COLORS = {
    "Random-K": "#757575",
    "Deficit-Queue": "#D55E00",
    "FedAPQ": "#0072B2",
    "Loss-K": "#E69F00",
    "AoI-K": "#56B4E9",
    "F3AST": "#CC79A7",
    "CS-UCB-Q": "#009E73",
    "Deficit-K": "#55688A",
    "Oracle Markov": "#E69F00",
    "Deficit + oracle": "#9B6B43",
}


def mean_ci(values, axis=0):
    a = np.asarray(values, dtype=float)
    n = a.shape[axis]
    mean = a.mean(axis=axis)
    hw = stats.t.ppf(0.975, n - 1) * a.std(axis=axis, ddof=1) / np.sqrt(n)
    return mean, hw


def configure_sci_boxed_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#111111",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "lines.linewidth": 1.45,
        "lines.markersize": 5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.axisbelow": True,
        "grid.color": "#E1E5EA",
        "grid.linewidth": 0.5,
        "savefig.dpi": 600,
        "path.simplify": True,
    })


def style_boxed_ax(ax, grid="y"):
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_edgecolor("#111111")
    if grid:
        ax.grid(True, axis=grid, alpha=0.75)
    else:
        ax.grid(False)
    ax.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        length=3.0,
        width=0.7,
        colors="#111111",
    )


def save_all(fig, stem: str, sync_tex: bool = True):
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    OUT_TEX_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT_FIGS / f"{stem}.{ext}", dpi=600)
    if sync_tex:
        shutil.copy2(OUT_FIGS / f"{stem}.pdf", OUT_TEX_FIGS / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {stem} (PDF/SVG/PNG).")


def build_table4_and_alt_dotplot():
    df = pd.read_csv(EVIDENCE_DIR / "fig2_seed_values.csv")
    arms = ["Random-K", "Deficit-Queue", "FedAPQ"]
    rows = []
    per_seed_rows = []
    for arm in arms:
        sub = df[df["arm"] == arm]
        mat = []
        ratios = []
        for s in SEEDS:
            s_sub = sub[sub["seed"] == s].sort_values("cluster")
            vals = s_sub["mean_cumulative_selection_rate_last10"].to_numpy()
            assert len(vals) == 3
            ratio = float(vals.max() / vals.min())
            mat.append(vals)
            ratios.append(ratio)
            per_seed_rows.append({
                "arm": arm,
                "seed": s,
                "stable_rate": vals[0],
                "intermittent_rate": vals[1],
                "sporadic_rate": vals[2],
                "max_min_ratio": ratio,
            })
        mat = np.asarray(mat)
        m, h = mean_ci(mat, axis=0)
        rm, rh = mean_ci(ratios, axis=0)
        ratio_of_means = float(m.max() / m.min())
        rows.append({
            "arm": arm,
            "stable_mean": m[0], "stable_ci95": h[0],
            "intermittent_mean": m[1], "intermittent_ci95": h[1],
            "sporadic_mean": m[2], "sporadic_ci95": h[2],
            "within_seed_max_min_ratio_mean": float(rm),
            "within_seed_max_min_ratio_ci95": float(rh),
            "ratio_of_class_means": ratio_of_means,
            "n_seeds": len(SEEDS),
        })

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(rows)
    seed_df = pd.DataFrame(per_seed_rows)
    summary_df.to_csv(OUT_DATA / "table4_class_selection_summary.csv", index=False, float_format="%.15g")
    seed_df.to_csv(OUT_DATA / "table4_class_selection_per_seed.csv", index=False, float_format="%.15g")
    summary_df.to_csv(EVIDENCE_DIR / "table4_class_selection_summary.csv", index=False, float_format="%.15g")
    seed_df.to_csv(EVIDENCE_DIR / "table4_class_selection_per_seed.csv", index=False, float_format="%.15g")
    print("Table 4 summary:")
    for r in rows:
        print(
            f"  {r['arm']:14s}: Stable={r['stable_mean']:.4f}±{r['stable_ci95']:.4f}, "
            f"Interm={r['intermittent_mean']:.4f}±{r['intermittent_ci95']:.4f}, "
            f"Sporad={r['sporadic_mean']:.4f}±{r['sporadic_ci95']:.4f}, "
            f"Within-seed Max/Min={r['within_seed_max_min_ratio_mean']:.2f}±{r['within_seed_max_min_ratio_ci95']:.2f} "
            f"(ratio of class means={r['ratio_of_class_means']:.2f}x)"
        )

    # Alternative compact single-column Cleveland horizontal dot-and-95%-CI plot (3.45 x 1.85 in)
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    fig.subplots_adjust(left=0.28, right=0.97, bottom=0.22, top=0.73)
    style_boxed_ax(ax, grid="x")

    y_base = np.arange(3)
    offsets = [-0.18, 0.0, 0.18]
    markers = ["s", "o", "D"]
    ax.axvline(0.10, color="#4A5568", linestyle="--", linewidth=0.85, zorder=1, label="Uniform ref. (10%)")

    for r, off, mk in zip(rows, offsets, markers):
        arm = r["arm"]
        means = [r["stable_mean"], r["intermittent_mean"], r["sporadic_mean"]]
        cis = [r["stable_ci95"], r["intermittent_ci95"], r["sporadic_ci95"]]
        ax.errorbar(
            means,
            y_base + off,
            xerr=cis,
            fmt=mk,
            color=COLORS[arm],
            markersize=4.4,
            elinewidth=0.9,
            capsize=2.3,
            label=arm,
            zorder=3,
        )

    ax.set_yticks(y_base, [
        "Stable\n" + r"($\rho=0.875$)",
        "Intermittent\n" + r"($\rho=0.500$)",
        "Sporadic\n" + r"($\rho=0.500$)",
    ])
    ax.invert_yaxis()
    ax.set_xlim(0.065, 0.155)
    ax.set_xticks([0.075, 0.10, 0.125, 0.15])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("Mean cumulative selection rate")
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.62, 0.995),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.92,
        fontsize=7.1,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    save_all(fig, "fig2_cluster_selection", sync_tex=True)
    for ext in ("pdf", "svg", "png"):
        shutil.copy2(OUT_FIGS / f"fig2_cluster_selection.{ext}", OUT_FIGS / f"alt_fig2_dotplot.{ext}")


def plot_fig3_as_new_fig2():
    summary = pd.read_csv(EVIDENCE_DIR / "fig3_summary.csv")
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(7.16, 3.45), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.subplots_adjust(left=0.078, right=0.985, bottom=0.30, top=0.88, wspace=0.25)

    ax.set_title("(a) Accuracy and participation uniformity", loc="left", pad=7)
    zoom.set_title("(b) Utility-weight sensitivity", loc="left", pad=7)
    style_boxed_ax(ax, grid="both")
    style_boxed_ax(zoom, grid="both")

    base_rows = summary[summary["V"].isna()].to_dict("records")
    vrows = summary[summary["V"].notna()].sort_values("V").to_dict("records")
    markers = ["s", "D", "^", "o", "v", "P"]
    for row, marker in zip(base_rows, markers):
        arm = row["arm"]
        ax.errorbar(
            row["jain_mean"],
            row["accuracy_mean"] * 100,
            xerr=row["jain_ci95"],
            yerr=row["accuracy_ci95"] * 100,
            fmt=marker,
            color=COLORS[arm],
            ms=4.8,
            capsize=2.2,
            elinewidth=0.8,
            label=arm,
        )
    nominal = next(r for r in vrows if abs(r["V"] - 0.1) < 1e-9)
    ax.errorbar(
        nominal["jain_mean"],
        nominal["accuracy_mean"] * 100,
        xerr=nominal["jain_ci95"],
        yerr=nominal["accuracy_ci95"] * 100,
        fmt="o",
        color=COLORS["FedAPQ"],
        ms=5.5,
        elinewidth=0.9,
        capsize=2.4,
        label=r"FedAPQ ($V=0.1$)",
    )
    ax.set_xlabel("Selection-rate Jain index")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlim(0.17, 1.02)
    ax.set_ylim(48.0, 58.8)

    vy = [r["accuracy_mean"] * 100 for r in vrows]
    zoom.errorbar(
        [r["V"] for r in vrows],
        vy,
        yerr=[r["accuracy_ci95"] * 100 for r in vrows],
        fmt="o-",
        color=COLORS["FedAPQ"],
        ms=4.5,
        lw=1.35,
        elinewidth=0.85,
        capsize=3.0,
    )
    zoom.set_xlabel(r"Utility weight $V$")
    zoom.set_ylabel("Test accuracy (%)")
    zoom.set_xticks([0, 0.05, 0.1, 0.2, 0.5], ["0", "0.05", "0.1", "0.2", "0.5"])
    zoom.set_xlim(-0.03, 0.53)
    zoom.set_ylim(
        min(r["accuracy_mean"] - r["accuracy_ci95"] for r in vrows) * 100 - 0.6,
        max(r["accuracy_mean"] + r["accuracy_ci95"] for r in vrows) * 100 + 0.9,
    )

    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.02),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.92,
        columnspacing=1.2,
        handlelength=1.4,
    )
    leg.get_frame().set_linewidth(0.7)
    save_all(fig, "fig3_accuracy_fairness")


def plot_fig4_as_new_fig3():
    seed_df = pd.read_csv(EVIDENCE_DIR / "fig4_seed_values.csv")
    summaries = pd.read_csv(EVIDENCE_DIR / "fig4_summary.csv").to_dict("records")
    diffs_df = pd.read_csv(EVIDENCE_DIR / "fig4_paired_differences.csv").to_dict("records")

    fig, (ax, gapax) = plt.subplots(1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.165, right=0.98, bottom=0.22, top=0.88, wspace=0.22)

    ax.set_title("(a) Test accuracy", loc="left", pad=7)
    gapax.set_title("(b) Paired differences", loc="left", pad=7)
    style_boxed_ax(ax, grid="x")
    style_boxed_ax(gapax, grid="x")

    labels = ["Random-K", "Deficit-K", "Deficit-Queue", "Oracle Markov", "Deficit + oracle"]
    y = np.arange(len(labels))
    for j, row in enumerate(summaries):
        arm = row["arm"]
        vals = seed_df[seed_df["arm"] == arm]["accuracy_last10"].to_numpy()
        ax.scatter(vals * 100, np.full(len(vals), j) + np.linspace(-0.13, 0.13, len(vals)),
                   s=13, color=COLORS[arm], alpha=0.38, zorder=2)
        ax.errorbar(row["accuracy_mean"] * 100, j, xerr=row["accuracy_ci95"] * 100,
                    fmt="o", ms=5.0, color=COLORS[arm], capsize=3.0, elinewidth=1.0, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.55, 4.55)
    ax.invert_yaxis()
    ax.set_xlim(28.0, 42.4)
    ax.set_xlabel("Accuracy (%)")

    for j, row in enumerate(diffs_df):
        arm = row["arm"]
        m = row["mean_difference"]
        h = (row["ci95_high"] - row["ci95_low"]) / 2.0
        gapax.errorbar(m * 100, j, xerr=h * 100, fmt="o", color=COLORS[arm],
                       capsize=3.0, ms=5.0, elinewidth=1.0, zorder=3)
    gapax.axvline(0, color="#4A5568", ls="--", lw=0.9, zorder=1)
    gapax.set_yticks(y, [""] * len(labels))
    gapax.set_ylim(ax.get_ylim())
    gapax.set_xlim(-8.5, 5.5)
    gapax.set_xlabel("Difference vs. Deficit-Queue (pp)")

    fig.text(0.54, 0.035,
             "Small points: seed means; large points: mean ± 95% CI. Differences are paired by seed.",
             ha="center", fontsize=7.8, color="#4A5568")
    save_all(fig, "fig4_oracle_ablation")


def plot_fig5_as_new_fig4():
    frame = pd.read_csv(EVIDENCE_DIR / "fig5_client_values.csv")
    summary = pd.read_csv(EVIDENCE_DIR / "fig5_seed_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.85))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.26, top=0.89, wspace=0.25)

    for ax, setting, lab in zip(axes, ("CIFAR-10", "FLASH"), ("a", "b")):
        d = frame[(frame["setting"] == setting) & (frame["seed"] == 42)]
        s = summary[summary["setting"] == setting]
        ax.set_title(f"({lab}) {setting} (representative seed 42)", loc="left", pad=7)
        style_boxed_ax(ax, grid="both")

        limit = 1.02
        ax.fill_between([0, limit], [0, limit], [limit, limit], color="#FBE9E3", alpha=0.60, zorder=0)
        ax.plot([0, limit], [0, limit], c="#5F6770", lw=0.85, ls="--", zorder=1)

        mask = d["empirical_overload"].to_numpy(dtype=bool)
        x = d["empirical_availability_rounds41_200"].to_numpy()
        y = d["nominal_target"].to_numpy()
        ax.scatter(x[~mask], y[~mask], c=COLORS["FedAPQ"], s=18, alpha=0.82, linewidths=0, zorder=2)
        ax.scatter(x[mask], y[mask], c=COLORS["Deficit-Queue"], s=25, marker="x", linewidths=0.95, zorder=3)
        capped = d["cap_binding_at_W"].to_numpy(dtype=bool)
        ax.scatter(x[capped], y[capped], s=48, facecolors="none", edgecolors="#3B4045", linewidths=0.75, zorder=4)

        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel="Empirical availability " + r"$\rho_i^{\mathrm{emp}}$" + " (rounds 41\u2013200)",
            ylabel=r"Nominal target $\pi_i^{\mathrm{data}}$",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

        m, h = mean_ci(s["empirical_overload_fraction"].to_numpy())
        note = f"Empirical overload\nSeed 42: {int(mask.sum())}/100\n10-seed mean: {m*100:.1f}% ± {h*100:.1f}%"
        ax.text(
            0.045, 0.955, note, transform=ax.transAxes, va="top", fontsize=7.9,
            bbox={"fc": "white", "ec": "#CCCCCC", "lw": 0.65, "alpha": 0.93, "pad": 3.2},
            zorder=5,
        )

    handles = [
        Line2D([], [], marker="o", ls="none", color=COLORS["FedAPQ"], ms=4.5,
               label=r"$\pi_i^{\mathrm{data}} \leq \rho_i^{\mathrm{emp}}$"),
        Line2D([], [], marker="x", ls="none", color=COLORS["Deficit-Queue"], ms=5.2,
               label=r"$\pi_i^{\mathrm{data}} > \rho_i^{\mathrm{emp}}$"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#3B4045", ms=6.2,
               label=r"Availability cap binds at $W$"),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.535, 0.025),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.92,
        columnspacing=1.2,
    )
    leg.get_frame().set_linewidth(0.7)
    save_all(fig, "fig5_pi_vs_rho")


def plot_fig6_as_new_fig5():
    agg = pd.read_csv(EVIDENCE_DIR / "fig6_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.40), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.22, top=0.79, wspace=0.11)

    upper_limit = 0.0
    for ax, setting, title, lab in zip(
        axes,
        ("rt", "rt_ho"),
        ("FLASH main batch", "FLASH held-out batch"),
        ("a", "b"),
    ):
        ax.set_title(f"({lab}) {title}", loc="left", pad=7)
        style_boxed_ax(ax, grid="both")
        sub = agg[agg["setting"] == setting]
        for arm in ("Deficit-Queue", "FedAPQ"):
            a_sub = sub[sub["arm"] == arm].sort_values("round")
            t = a_sub["round"].to_numpy()
            m = a_sub["mean"].to_numpy()
            h = a_sub["ci95_halfwidth"].to_numpy()
            upper_limit = max(upper_limit, float(np.max(m + h)))
            ax.plot(t, m, c=COLORS[arm], label=arm, lw=1.6)
            ax.fill_between(t, np.maximum(0, m - h), m + h, color=COLORS[arm], alpha=0.16, linewidth=0)
            ax.annotate(
                f"{m[-1]:.1f}",
                (200, m[-1]),
                xytext=(-5, 7),
                textcoords="offset points",
                color=COLORS[arm],
                ha="right",
                fontsize=8.3,
                weight="bold",
            )
        ax.axvline(W, color="#5A646E", ls=":", lw=0.95)
        ax.text(W + 4, 2.8, r"$W=40$", fontsize=8.0, color="#4A5568")
        ax.set_xlim(0, 207)
        ax.set_xlabel("Communication round")

    axes[0].set_ylabel(r"Maximum own-target queue $\max_i Q_i(t+1)$")
    axes[0].set_ylim(0, np.ceil((upper_limit + 4) / 5) * 5)

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.985),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.92,
        columnspacing=1.6,
        handlelength=2.2,
    )
    leg.get_frame().set_linewidth(0.7)
    fig.text(
        0.535, 0.035,
        "Shading: pointwise 95% CI across 10 seeds; queues replay each arm's advertised target.",
        ha="center", fontsize=7.8, color="#4A5568",
    )
    save_all(fig, "fig6_queue_trajectories")


def plot_fig7_as_new_fig6():
    archive = np.load(OCT_DATA_DIR / "fig7_queue_trajectories.npz", allow_pickle=False)
    scenarios = ["feasible", "level1", "level2", "level3"]
    names = {
        "dqueue": "Deficit-Queue",
        "cs-ucb-q": "CS-UCB-Q",
        "fedapq": "FedAPQ",
        "fedapq-cert": "FedAPQ + prefix caps",
        "fedapq-lcb": "FedAPQ + LCB",
        "fedapq-subset": "FedAPQ + group caps",
        "fedapq-subset-oracle": "FedAPQ + oracle group caps",
    }
    cols = {
        "dqueue": "#D55E00",
        "cs-ucb-q": "#009E73",
        "fedapq": "#0072B2",
        "fedapq-cert": "#8064A2",
        "fedapq-lcb": "#8C564B",
        "fedapq-subset": "#CC79A7",
        "fedapq-subset-oracle": "#222222",
    }
    ls = {
        "dqueue": "-",
        "cs-ucb-q": "--",
        "fedapq": "-",
        "fedapq-cert": "-.",
        "fedapq-lcb": ":",
        "fedapq-subset": (0, (5, 1.5, 1, 1.5)),
        "fedapq-subset-oracle": (0, (2, 1.2)),
    }
    titles = [
        "Feasible targets",
        "Marginal overload (Level I)",
        "Budget overload (Level II)",
        "Correlated group overload (Level III)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.45), sharex=True)
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.255, top=0.94, wspace=0.19, hspace=0.35)
    legend = {}
    for idx, (ax, scen, title, lab) in enumerate(zip(axes.flat, scenarios, titles, "abcd")):
        ax.set_title(f"({lab}) {title}", loc="left", pad=6.5)
        style_boxed_ax(ax, grid="both")
        scheds = ["dqueue", "cs-ucb-q", "fedapq"]
        if scen == "level1":
            scheds += ["fedapq-cert", "fedapq-lcb"]
        if scen == "level3":
            scheds += ["fedapq-subset", "fedapq-subset-oracle"]
        for name in scheds:
            a = archive[f"{scen}__{name}"]
            n = a.shape[0]
            m = a.mean(axis=0)
            h = stats.t.ppf(0.975, n - 1) * a.std(axis=0, ddof=1) / np.sqrt(n)
            t = np.arange(1, 10001)
            display = np.unique(np.r_[0, 39, np.arange(49, 10000, 50)])
            line, = ax.plot(t[display] / 1000, m[display], c=cols[name], ls=ls[name], lw=1.3, label=names[name])
            ax.fill_between(
                t[display] / 1000,
                np.maximum(0.1, (m - h)[display]),
                (m + h)[display],
                color=cols[name],
                alpha=0.09,
                linewidth=0,
            )
            legend[name] = line
        ax.set_yscale("log")
        ax.set_xlim(0, 10)
        ax.set_ylim(0.1, 4500)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.grid(True, axis="y", which="major", alpha=0.75)
        ax.grid(False, axis="y", which="minor")
        ax.axvline(0.04, c="#7B8590", lw=0.7, ls=":")
        if idx >= 2:
            ax.set_xlabel(r"Round $t$ ($\times 10^3$)")
        ax.set_ylabel(r"$\max_i Q_i(t+1)$")

    handles = list(legend.values())
    labels = [h.get_label() for h in handles]
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.535, 0.045),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.92,
        columnspacing=1.15,
        handlelength=2.5,
        fontsize=7.7,
    )
    leg.get_frame().set_linewidth(0.7)
    fig.text(
        0.535, 0.012,
        "Training-free simulation; 5 seeds; 95% CI; recorded rounds sampled every 50 rounds.",
        ha="center", fontsize=7.8, color="#4A5568",
    )
    save_all(fig, "fig7_long_horizon_stability")


def main():
    configure_sci_boxed_style()
    build_table4_and_alt_dotplot()
    plot_fig3_as_new_fig2()
    plot_fig4_as_new_fig3()
    plot_fig5_as_new_fig4()
    plot_fig6_as_new_fig5()
    plot_fig7_as_new_fig6()
    print("All Stage 2 experimental figures and Table 4 data generated successfully.")


if __name__ == "__main__":
    main()
