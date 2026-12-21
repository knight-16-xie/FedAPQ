"""Render numerical results from the bundled CSV and NPZ files without training."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import sem, t

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "results"
AUDIT_DIR = DATA_DIR / "audits"
OUT_FIGS = HERE.parent / "figures"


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


WARMUP = 40

# Consistent colors for the calibrated and nominal schedulers.
COL_CAL = "#0072B2"
COL_CAL_ALT = "#009E73"  # Calibrated alternate scheduler / Uniform-Scale teal
COL_NOM = "#D55E00"      # Uncalibrated nominal vermilion
COL_NOM_ALT = "#A63603"  # Uncalibrated secondary scheduler dark rust
COL_K = "#7B52AB"        # Equal-mass Constant-Cap violet


def generate_overload():
    """Compare client supply and demand, then replay maximum queue trajectories."""
    configure_sci_boxed_style()
    clients = pd.read_csv(DATA_DIR / "evidence" / "fig5_client_values.csv")
    queues = pd.read_csv(DATA_DIR / "r20_flash_queues.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.28))
    fig.subplots_adjust(left=0.088, right=0.982, bottom=0.185, top=0.938, wspace=0.24, hspace=0.36)
    settings = [("CIFAR-10", "(a) CIFAR-10 feasible regime (seed 42)"),
                ("FLASH", "(b) FLASH overloaded regime (seed 42)")]
    h_feas = h_over = h_cap = h_diag = None
    for ax, (setting, title) in zip(axes[0], settings):
        style_boxed_ax(ax)
        group = clients[clients.setting == setting]
        sample = group[group.seed == 42]
        pi_data = sample.nominal_target.to_numpy()
        s_bar = sample.empirical_availability_rounds41_200.to_numpy()
        cap_binds = sample.cap_binding_at_W.to_numpy(dtype=bool)
        overloaded = sample.empirical_overload.to_numpy(dtype=bool)
        rates = group.groupby("seed").empirical_overload.mean() * 100
        hw = t.ppf(.975, len(rates) - 1) * rates.sem()
        box_txt = (f"Empirical overload\nSeed 42: {overloaded.sum()}/{len(sample)}\n"
                   f"{len(rates)}-seed: {rates.mean():.1f}% ± {hw:.1f}%")

        ax.fill_between([0.0, 1.02], [0.0, 1.02], [1.05, 1.05], color="#FCE8E3", alpha=0.42, zorder=0)
        h_diag, = ax.plot([0.0, 1.02], [0.0, 1.02], ls="--", color="#555555", lw=1.0, zorder=1,
                          label=r"Feasibility boundary ($\pi_i^{\mathrm{data}} = \bar{s}_i$)")
        h_feas = ax.scatter(s_bar[~overloaded], pi_data[~overloaded], s=18, color=COL_CAL, alpha=0.82,
                            edgecolors="none", zorder=2, label=r"$\pi_i^{\mathrm{data}} \leq \bar{s}_i$")
        if overloaded.any():
            h_over = ax.scatter(s_bar[overloaded], pi_data[overloaded], s=24, color=COL_NOM, marker="x",
                                linewidths=1.15, zorder=3, label=r"$\pi_i^{\mathrm{data}} > \bar{s}_i$ (overloaded)")
        else:
            # Dummy handle if panel a runs first
            if h_over is None:
                h_over = ax.scatter([], [], s=24, color=COL_NOM, marker="x", linewidths=1.15,
                                    label=r"$\pi_i^{\mathrm{data}} > \bar{s}_i$ (overloaded)")
        if cap_binds.any():
            h_cap = ax.scatter(s_bar[cap_binds], pi_data[cap_binds], s=52, facecolors="none",
                               edgecolors="#222222", linewidths=0.9, zorder=4,
                               label=r"Round-$W$ cap binds ($\pi_i^{\mathrm{data}} > \beta\hat{\rho}_i(W)$)")

        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 0.80)
        ax.set_xticks([0.00, 0.25, 0.50, 0.75, 1.00])
        ax.set_yticks([0.00, 0.20, 0.40, 0.60, 0.80])
        ax.set_xlabel(r"Empirical availability $\bar{s}_i$ (rounds 41–200)")
        ax.set_ylabel(r"Nominal target $\pi_i^{\mathrm{data}}$")
        ax.set_title(title, loc="left", pad=5.5)
        ax.text(
            0.045, 0.93, box_txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.7, color="#1F2937",
            bbox=dict(facecolor="white", edgecolor="#CBD5E1", linewidth=0.6, pad=2.8, alpha=0.95),
            zorder=5,
        )

    traj_handles = []
    for ax, suite, title, origin in [
        (axes[1, 0], "flash_dev", "(c) FLASH development cohorts (10 seeds)", "fa_dpp_nom"),
        (axes[1, 1], "flash_ho", "(d) FLASH held-out cohorts (10 seeds)", "fa_dq_nom"),
    ]:
        style_boxed_ax(ax)
        arms = [(origin, COL_NOM, "-", True), ("fa_cs_nom", COL_NOM_ALT, "--", False),
                ("fa_apq_cal", COL_CAL, "-", True)]
        if suite == "flash_dev":
            arms.append(("fa_cs_cal", COL_CAL_ALT, "--", False))
        end = {}
        for arm, color, style, shade in arms:
            subset = queues[(queues.suite == suite) & (queues.arm_key == arm)]
            mat = subset.pivot(index="seed", columns="round", values="max_Q")
            mu = mat.mean().to_numpy()
            ci = mat.sem().to_numpy() * t.ppf(.975, len(mat) - 1)
            line, = ax.plot(mat.columns, mu, color=color, ls=style, lw=1.55, zorder=3 if shade else 4)
            if shade:
                ax.fill_between(mat.columns, mu - ci, mu + ci, color=color, alpha=.15, linewidth=0)
            if suite == "flash_dev":
                traj_handles.append(line)
            end[arm] = mu[-1]
        ax.axvline(WARMUP, color="#4B5563", ls=":", lw=1.0)
        ax.text(46, 4, f"$W = {WARMUP}$", fontsize=7.8, color="#374151")
        change = end["fa_apq_cal"] / end[origin] - 1
        ax.text(173, end[origin] + 8, f"{end[origin]:.1f}", fontsize=8,
                fontweight="bold", color=COL_NOM, ha="center")
        ax.text(173, end["fa_apq_cal"] - 12, f"{end['fa_apq_cal']:.1f} ({change:.0%})",
                fontsize=7.9, fontweight="bold", color=COL_CAL, ha="center")
        ax.set(xlim=(0, 200), ylim=(0, 68), xticks=[0, 40, 100, 150, 200],
               xlabel="Communication round $t$", ylabel=r"Max own-target queue $\max_i Q_i(t+1)$")
        ax.set_title(title, loc="left", pad=5.5)

    all_handles = [h_feas, h_over, h_cap, h_diag] + traj_handles
    all_labels = [
        r"$\pi_i^{\mathrm{data}} \leq \bar{s}_i$",
        r"$\pi_i^{\mathrm{data}} > \bar{s}_i$ (overloaded)",
        r"Round-$W$ cap binds",
        r"Boundary $\pi_i^{\mathrm{data}} = \bar{s}_i$",
        "Uncal. DPP / DQ",
        "Uncal. CS-UCB-Q",
        "FedAPQ (DPP + Cal)",
        "CS-UCB-Q + Cal",
    ]
    leg = fig.legend(
        all_handles, all_labels,
        loc="lower center", bbox_to_anchor=(0.535, 0.010),
        ncol=4, fontsize=7.4, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
        columnspacing=1.1, handlelength=2.0, borderpad=0.35,
    )
    leg.get_frame().set_linewidth(0.6)

    save_figure(fig, "fig2_regime_overload_trajectories")


def contrast_label(name, diffs, interval):
    mean = diffs.mean()
    if interval:
        hw = t.ppf(.975, len(diffs) - 1) * sem(diffs)
        return f"{name}: {mean:+.2f} [{mean-hw:+.2f}, {mean+hw:+.2f}]"
    return f"{name}: {mean:+.2f} pp ({(diffs < 0).sum()}/{len(diffs)})"


def generate_round_start_w2():
    """Compare calibrated commitments with uniform and constant caps in W2."""
    configure_sci_boxed_style()
    df_ps = pd.read_csv(DATA_DIR / "equal_commitment_w0_w2_per_seed.csv")
    w2 = df_ps[df_ps["environment"] == "W2"].copy()
    piv_own = w2.pivot(index=["batch", "seed"], columns="arm", values="own_NUM")
    piv_nom = w2.pivot(index=["batch", "seed"], columns="arm", values="nominal_NUM")

    diff_cu_own = np.sort((piv_own["C"] - piv_own["U"]).to_numpy() * 100.0)
    diff_ck_own = np.sort((piv_own["C"] - piv_own["K"]).to_numpy() * 100.0)
    diff_cu_nom = np.sort((piv_nom["C"] - piv_nom["U"]).to_numpy() * 100.0)
    diff_ck_nom = np.sort((piv_nom["C"] - piv_nom["K"]).to_numpy() * 100.0)

    sim = pd.read_csv(AUDIT_DIR / "sim.csv")
    d = sim[(sim["batch"] != "disjoint") & (sim["environment"] == "W2")]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.62))
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.205, top=0.865, wspace=0.29)

    # Panel (a): W2 own-target NUM paired differences (C - U and C - K)
    ax = axes[0]
    style_boxed_ax(ax, grid="both")
    ranks = np.arange(1, 21)
    ax.plot([0.0, 0.0], [-5.0, 21.0], color="#666666", ls="--", lw=0.9, zorder=1)
    ax.scatter(diff_cu_own, ranks, s=15, color=COL_CAL, marker="o", edgecolors="white", linewidths=0.3, zorder=3, label="C \u2212 U")
    ax.scatter(diff_ck_own, ranks, s=17, color=COL_K, marker="^", edgecolors="white", linewidths=0.3, zorder=3, label="C \u2212 K")
    for vals, ypos, col in [(diff_cu_own, -1.6, COL_CAL), (diff_ck_own, -3.5, COL_K)]:
        mu = float(vals.mean())
        hw = float(t.ppf(0.975, len(vals) - 1) * sem(vals))
        ax.errorbar(mu, ypos, xerr=hw, fmt="D", ms=3.8, color=col, ecolor=col, capsize=2.4, lw=1.2, zorder=4)
    ax.set_yticks([-2.5, 1, 10, 20])
    ax.set_yticklabels(["Mean", "1", "10", "20"])
    ax.set_ylim(-5.0, 28.0)
    ax.set_xlim(-10.8, 2.4)
    ax.set_xlabel("Paired difference (pp)")
    ax.set_ylabel("Cohort rank (20 cohorts)")
    ax.set_title("(a) W2 own-target NUM", loc="left", pad=5.5)
    ax.text(0.04, 0.955, contrast_label("● C−U", diff_cu_own, False), transform=ax.transAxes,
            ha="left", va="top", fontsize=7.3, fontweight="bold", color=COL_CAL, zorder=5)
    ax.text(0.04, 0.855, contrast_label("▲ C−K", diff_ck_own, False), transform=ax.transAxes,
            ha="left", va="top", fontsize=7.3, fontweight="bold", color=COL_K, zorder=5)

    # Panel (b): W2 nominal NUM paired differences (C - U and C - K, exact 95% CIs, no 'n.s.')
    ax = axes[1]
    style_boxed_ax(ax, grid="both")
    ax.plot([0.0, 0.0], [-5.0, 21.0], color="#666666", ls="--", lw=0.9, zorder=1)
    ax.scatter(diff_cu_nom, ranks, s=15, color=COL_NOM, marker="o", edgecolors="white", linewidths=0.3, zorder=3, label="C \u2212 U")
    ax.scatter(diff_ck_nom, ranks, s=17, color=COL_K, marker="^", edgecolors="white", linewidths=0.3, zorder=3, label="C \u2212 K")
    for vals, ypos, col in [(diff_cu_nom, -1.6, COL_NOM), (diff_ck_nom, -3.5, COL_K)]:
        mu = float(vals.mean())
        hw = float(t.ppf(0.975, len(vals) - 1) * sem(vals))
        ax.errorbar(mu, ypos, xerr=hw, fmt="D", ms=3.8, color=col, ecolor=col, capsize=2.4, lw=1.2, zorder=4)
    ax.set_yticks([-2.5, 1, 10, 20])
    ax.set_yticklabels(["Mean", "1", "10", "20"])
    ax.set_ylim(-5.0, 28.0)
    ax.set_xlim(-1.45, 1.25)
    ax.set_xlabel("Paired difference (pp)")
    ax.set_title("(b) W2 nominal NUM", loc="left", pad=5.5)
    ax.text(0.04, 0.955, contrast_label("● C−U", diff_cu_nom, True), transform=ax.transAxes,
            ha="left", va="top", fontsize=7.15, fontweight="bold", color=COL_NOM, zorder=5)
    ax.text(0.04, 0.855, contrast_label("▲ C−K", diff_ck_nom, True), transform=ax.transAxes,
            ha="left", va="top", fontsize=7.15, fontweight="bold", color=COL_K, zorder=5)

    # Panel (c): Continuous-readiness duration sweep d in {100, 200, 400} s
    ax = axes[2]
    style_boxed_ax(ax, grid="both")
    xx = np.arange(3)
    for arm, color, marker in [("C", COL_CAL, "o"), ("U", COL_CAL_ALT, "s")]:
        g = d[d["arm"] == arm].groupby("duration")
        ax.plot(xx, g["own_NUM"].mean().values * 100.0, f"-{marker}", color=color, ms=4.2, label=f"{arm} own")
        ax.plot(xx, g["nominal_NUM"].mean().values * 100.0, f"--{marker}", color=color, ms=4.2, mfc="white", label=f"{arm} nom.")
    # Plot Constant-Cap K at d=200 s anchor
    k200_own = float(piv_own["K"].mean() * 100.0)
    k200_nom = float(piv_nom["K"].mean() * 100.0)
    ax.plot([1], [k200_own], "^", color=COL_K, ms=5.2, zorder=5, label="K own (200s)")
    ax.plot([1], [k200_nom], "^", color=COL_K, ms=5.2, mfc="white", mew=1.2, zorder=5, label="K nom. (200s)")

    ax.set_xticks(xx)
    ax.set_xticklabels(["100", "200", "400"])
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(37.5, 65.5)
    ax.set_xlabel("Required continuous time $d$ (s)")
    ax.set_ylabel("Unmet mass (%)")
    ax.set_title("(c) Continuous duration $d$", loc="left", pad=5.5)
    leg = ax.legend(
        loc="upper left", ncol=2, fontsize=6.7, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
        columnspacing=0.7, handlelength=1.55, borderpad=0.28,
    )
    leg.get_frame().set_linewidth(0.55)

    save_figure(fig, "figS3_round_start")


def generate_participation():
    def load(name):
        return pd.read_csv(DATA_DIR / "evidence" / (name + ".csv"), float_precision="round_trip")

    classes = load("fig2_summary")
    scores = load("fig3_summary")
    assert len(classes) == 9 and len(scores) == 11

    def check(df, raw, keys, measures):
        for _, row in df.iterrows():
            group = raw
            for k in keys:
                group = group[group[k] == row[k]]
            assert len(group) == row.n_seeds == 10 and set(group.seed) == {42, *range(1, 10)}
            for field, mean, ci in measures:
                v = group[field]
                np.testing.assert_allclose(
                    [row[mean], row[ci]], [v.mean(), t.ppf(0.975, 9) * v.sem()], atol=1e-10
                )

    check(
        classes,
        load("fig2_seed_values"),
        ["arm", "cluster"],
        [("mean_cumulative_selection_rate_last10", "mean", "ci95_halfwidth")],
    )
    check(
        scores,
        load("fig3_seed_values"),
        ["arm"],
        [("accuracy_last10", "accuracy_mean", "accuracy_ci95"), ("jain_last10", "jain_mean", "jain_ci95")],
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "legend.frameon": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "axes.axisbelow": True,
            "axes.labelpad": 3,
            "mathtext.fontset": "stix",
        }
    )
    styles = {
        "Random-K": ("#747474", "s"),
        "Deficit-Queue": ("#D55E00", "o"),
        "FedAPQ": ("#0072B2", "D"),
        "Loss-K": ("#D99400", "X"),
        "AoI-K": ("#47A2D8", "^"),
        "F3AST": ("#AC518A", "v"),
        "CS-UCB-Q": ("#00866D", "P"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.34))
    fig.subplots_adjust(left=0.108, right=0.986, top=0.84, bottom=0.294, wspace=0.37)
    a, b, c = axes
    for ax, title in zip(
        axes,
        ["(a) Selection by availability", "(b) Accuracy and participation", "(c) Utility-weight sensitivity"],
    ):
        ax.set_title(title, loc="left", fontsize=8, pad=7)
        ax.grid(color="#E3E8EC", linewidth=0.45, axis="x" if ax is a else "both")

    def dot(ax, x, y, dx, dy, name):
        col, marker = styles[name]
        ax.errorbar(
            x,
            y,
            xerr=dx,
            yerr=dy,
            fmt=marker,
            color=col,
            markersize=4.15,
            markeredgewidth=0.75,
            elinewidth=0.85,
            capsize=2.0,
            zorder=6 if name == "FedAPQ" else 3,
        )

    a.axvline(10, color="#384B61", lw=0.9, ls="--")
    for j, name in enumerate(["Random-K", "Deficit-Queue", "FedAPQ"]):
        block = classes[classes.arm == name]
        dot(
            a,
            100 * block["mean"],
            2 - block.cluster + (1 - j) * 0.225,
            100 * block.ci95_halfwidth,
            None,
            name,
        )
    a.set(
        ylim=(-0.5, 2.5),
        yticks=[2, 1, 0],
        yticklabels=["Stable\n(87.5%)", "Intermittent\n(50%)", "Sporadic\n(50%)"],
        xlim=(6, 15),
        xticks=[7, 9, 11, 13, 15],
        xlabel="Mean selection rate (%)",
    )
    for _, row in scores[scores.V.isna() | (scores.V == 0.1)].iterrows():
        dot(
            b,
            row.jain_mean,
            row.accuracy_mean * 100,
            row.jain_ci95,
            row.accuracy_ci95 * 100,
            "FedAPQ" if row.V == 0.1 else row.arm,
        )
    b.set(
        xlim=(0.15, 1.03),
        xticks=[0.2, 0.4, 0.6, 0.8, 1],
        ylim=(48.6, 57.8),
        yticks=[49, 51, 53, 55, 57],
        xlabel="Selection-rate Jain index",
        ylabel="Test accuracy (%)",
    )
    v = scores.dropna(subset=["V"]).sort_values("V")
    c.errorbar(
        v.V,
        v.accuracy_mean * 100,
        yerr=v.accuracy_ci95 * 100,
        color=styles["FedAPQ"][0],
        fmt="o-",
        markersize=3.4,
        lw=1.05,
        elinewidth=0.85,
        capsize=2,
        capthick=0.8,
    )
    c.set(
        xlim=(-0.03, 0.53),
        xticks=v.V,
        xticklabels=["0", ".05", ".1", ".2", ".5"],
        ylim=(50.6, 55.7),
        yticks=[51, 52, 53, 54, 55],
        xlabel="Utility weight $V$",
        ylabel="Test accuracy (%)",
    )
    labels = [
        Line2D([], [], ls="none", marker=m, ms=4.8, color=col, label=k) for k, (col, m) in styles.items()
    ]
    labels.append(Line2D([], [], ls="--", lw=0.9, color="#384B61", label="Uniform (10%)"))
    fig.legend(
        handles=labels,
        ncol=8,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.008),
        borderaxespad=0.2,
        handlelength=1.05,
        handletextpad=0.32,
        columnspacing=1.1,
        fontsize=7.1,
    )
    save_figure(fig, "figS1_participation")


def generate_scoring():
    means = pd.read_csv(DATA_DIR / "evidence" / "fig4_summary.csv").set_index("arm")
    paired = (
        pd.read_csv(DATA_DIR / "evidence" / "fig4_paired_differences.csv").set_index("arm").loc[means.index]
    )
    configure_sci_boxed_style()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.16, 3), layout="constrained")
    y = np.arange(len(means))
    axes[0].errorbar(means.accuracy_mean, y, xerr=means.accuracy_ci95, fmt="o", capsize=3, color=COL_CAL)
    axes[0].set(yticks=y, yticklabels=means.index, xlabel="Test accuracy", ylim=(len(means) - 0.5, -0.5))
    axes[0].set_title("(a) Test accuracy", loc="left")
    diff = paired.mean_difference * 100
    errors = np.vstack([diff - 100 * paired.ci95_low, 100 * paired.ci95_high - diff])
    axes[1].axvline(0, ls="--", lw=0.8, color="0.5")
    axes[1].errorbar(diff, y, xerr=errors, fmt="o", capsize=3, color=COL_NOM)
    axes[1].set_xlabel("Difference from Deficit-Queue (pp)")
    axes[1].set_title("(b) Paired differences", loc="left")
    save_figure(fig, "figS2_scoring")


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

    save_figure(fig, "figS4_ablations")


if __name__ == "__main__":
    if __package__:
        from .run_stability import plot_stability
    else:
        from run_stability import plot_stability

    for plot in (generate_overload, generate_participation, generate_scoring,
                 generate_round_start_w2, generate_ablations):
        with plt.rc_context():
            plot()
    with plt.rc_context(), np.load(DATA_DIR / "stability_trajectories.npz", allow_pickle=False) as curves:
        plot_stability(curves)
