#!/usr/bin/env python3
"""Long-horizon scheduling under Markov and correlated availability.

Replicates reproduce/analysis/queue_sim.py (T=10_000, N=100, K=10, W=40, BETA=0.9, DELTA=0.05,
SEEDS=[0,1,2,3,4], identical MarkovAvail / CommonShockAvail / make_targets / make_level3),
replacing empirical occupancy in FedAPQ and its variants (fedapq-cert, fedapq-lcb,
fedapq-subset, fedapq-subset-oracle) with the exact Section 4.2.1 Beta(1,1)-smoothed
Markov plug-in availability estimator.

See Figure 3 and Table S5(a). The trajectories and summary are written to reproduce/results/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduce.analysis import queue_sim as sim  # noqa: E402

OUT_DATA = HERE / "results"
OUT_FIGS = HERE.parent / "paper" / "figures"

T = sim.T
N = sim.N
K = sim.K
W = sim.W
BETA = sim.BETA
DELTA = sim.DELTA
SEEDS = sim.SEEDS


def markov_plugin_from_history(hist: list[np.ndarray], n_clients: int) -> np.ndarray:
    mat = np.asarray(hist, dtype=int)
    if mat.shape[0] < 2:
        return (mat.sum(axis=0) + 1.0) / (mat.shape[0] + 2.0)
    s0 = mat[:-1]
    s1 = mat[1:]
    n00 = np.sum((s0 == 0) & (s1 == 0), axis=0)
    n01 = np.sum((s0 == 0) & (s1 == 1), axis=0)
    n10 = np.sum((s0 == 1) & (s1 == 0), axis=0)
    n11 = np.sum((s0 == 1) & (s1 == 1), axis=0)
    p01 = (n01 + 1.0) / (n00 + n01 + 2.0)
    p10 = (n10 + 1.0) / (n10 + n11 + 2.0)
    return p01 / (p01 + p10)


class FedAPQPlugin(sim.DQueue):
    name = "fedapq"

    def __init__(self, n, k, rho, rng, groups=None, **kw):
        super().__init__(n, k, rho, rng)
        self.rho_data = rho.copy()
        self.s_hist: list[np.ndarray] = []
        self.frozen = False
        self.groups = groups
        self.group_hist = [] if groups else None

    def _rho_hat(self) -> np.ndarray:
        return markov_plugin_from_history(self.s_hist, self.n)

    def _extra_caps(self, rho: np.ndarray, rho_hat: np.ndarray) -> np.ndarray:
        return rho

    def project(self) -> np.ndarray:
        rho_hat = self._rho_hat()
        cap = BETA * rho_hat
        rho = np.minimum(self.rho_data, cap)
        rho = self._extra_caps(rho, rho_hat)
        total = self.k * (1.0 - DELTA)
        if rho.sum() > total:
            rho *= total / rho.sum()
        return rho

    def select(self, s, t):
        s_arr = np.asarray(s, dtype=int)
        if not self.frozen:
            self.s_hist.append(s_arr)
            if self.group_hist is not None:
                self.group_hist.append([min(self.k, int(s_arr[g].sum())) for g in self.groups])
        if t == W and not self.frozen:
            self.rho = self.project()
            self.frozen = True
        return super().select(s, t)


class FedAPQSubsetPlugin(FedAPQPlugin):
    name = "fedapq-subset"
    oracle_supply = None

    def _extra_caps(self, rho: np.ndarray, rho_hat: np.ndarray) -> np.ndarray:
        if not self.groups:
            return rho
        hist = np.asarray(self.group_hist, dtype=float)
        for gi, g in enumerate(self.groups):
            if self.oracle_supply is not None:
                supply = BETA * self.oracle_supply[gi]
            else:
                supply = BETA * hist[:, gi].mean()
            tot = rho[g].sum()
            if tot > supply > 0:
                rho[g] *= supply / tot
        return rho


class FedAPQSubsetOraclePlugin(FedAPQSubsetPlugin):
    name = "fedapq-subset-oracle"


class FedAPQLCBPlugin(FedAPQPlugin):
    name = "fedapq-lcb"
    z = 1.0

    def project(self) -> np.ndarray:
        rho_hat = self._rho_hat()
        n_obs = max(len(self.s_hist), 1)
        lcb = np.clip(rho_hat - self.z * np.sqrt(np.clip(rho_hat * (1.0 - rho_hat) / n_obs, 0.0, 1.0)), 0.0, 1.0)
        cap = BETA * lcb
        rho = np.minimum(self.rho_data, cap)
        total = self.k * (1.0 - DELTA)
        if rho.sum() > total:
            rho *= total / rho.sum()
        return rho


class FedAPQCertPlugin(FedAPQPlugin):
    name = "fedapq-cert"
    families = ("pi_asc", "ratio_desc")
    passes = 3

    def _extra_caps(self, rho: np.ndarray, rho_hat: np.ndarray) -> np.ndarray:
        for _ in range(self.passes):
            changed = False
            for fam in self.families:
                if fam == "pi_asc":
                    order = np.argsort(rho_hat, kind="stable")
                else:
                    order = np.argsort(-(rho / (rho_hat + 1e-9)), kind="stable")
                supply = BETA * sim.prefix_supplies(rho_hat[order], self.k)
                demand = np.cumsum(rho[order])
                viol = np.nonzero(demand > supply + 1e-12)[0]
                if viol.size:
                    m = viol[0] + 1
                    idx = order[:m]
                    rho[idx] *= supply[m - 1] / max(demand[m - 1], 1e-12)
                    changed = True
            if not changed:
                break
        return rho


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
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#111111",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "lines.linewidth": 1.45,
        "lines.markersize": 4.6,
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


def style_boxed_ax(ax, grid="both"):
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


def run_simulation():
    print("Running unified Markov plug-in Fig. 3 simulation (T=10,000, 5 seeds)...", flush=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    scenarios = ["feasible", "level1", "level2", "level3"]
    arrays = {}
    summary_rows = []

    for scen in scenarios:
        base_scheds = [sim.DQueue, sim.CSUCBQ, FedAPQPlugin]
        if scen == "level3":
            scheds = base_scheds + [FedAPQSubsetPlugin, FedAPQSubsetOraclePlugin]
        else:
            scheds = base_scheds + [FedAPQCertPlugin, FedAPQLCBPlugin]

        for cls in scheds:
            res = []
            for sd in SEEDS:
                rng = np.random.default_rng(1000 + sd)
                if scen == "level3":
                    avail, rho, groups = sim.make_level3(rng)
                    if cls is FedAPQSubsetOraclePlugin:
                        probe = sim.make_level3(np.random.default_rng(7))[0]
                        sup = [min(K, int(probe.step()[groups[0]].sum())) for _ in range(50_000)]
                        cls.oracle_supply = {0: float(np.mean(sup))}
                else:
                    avail = sim.MarkovAvail(N, rng)
                    rho = sim.make_targets(avail.pi, rng, scen)
                    groups = None
                res.append(sim.run(cls, avail, rho, np.random.default_rng(sd), groups=groups))
            arrays[f"{scen}__{cls.name}"] = np.asarray([r["curve"] for r in res], dtype=float)
            agg = {k: float(np.mean([r[k] for r in res])) for k in res[0] if k != "curve"}
            summary_rows.append({"scenario": scen, "scheduler": cls.name, **agg})

    np.savez_compressed(OUT_DATA / "stability_trajectories.npz", **arrays)
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DATA / "stability_summary.csv", index=False)
    print("Saved stability_trajectories.npz and stability_summary.csv", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    return arrays


def plot_stability(arrays):
    configure_sci_boxed_style()
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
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

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.35), sharex=True)
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.255, top=0.94, wspace=0.19, hspace=0.35)
    legend = {}
    t = np.arange(1, 10001)
    display = np.unique(np.r_[0, 39, np.arange(49, 10000, 50)])

    for idx, (ax, scen, title, lab) in enumerate(zip(axes.flat, scenarios, titles, "abcd")):
        ax.set_title(f"({lab}) {title}", loc="left", pad=6.5)
        style_boxed_ax(ax, grid="both")
        scheds = ["dqueue", "cs-ucb-q", "fedapq"]
        if scen == "level1":
            scheds += ["fedapq-cert", "fedapq-lcb"]
        if scen == "level3":
            scheds += ["fedapq-subset", "fedapq-subset-oracle"]
        for name in scheds:
            a = arrays[f"{scen}__{name}"]
            med = np.median(a, axis=0)
            q25 = np.percentile(a, 25, axis=0)
            q75 = np.percentile(a, 75, axis=0)
            line, = ax.plot(t[display] / 1000, med[display], c=cols[name], ls=ls[name], lw=1.35, label=names[name])
            ax.fill_between(
                t[display] / 1000,
                np.maximum(0.1, q25[display]),
                q75[display],
                color=cols[name],
                alpha=0.14,
                linewidth=0,
            )
            legend[name] = line
        ax.set_yscale("log")
        ax.set_xlim(0, 10)
        ax.set_ylim(0.5, 4000)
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
        "Training-free Markov plug-in simulation; 5 seeds; solid/dashed curves: median, shading: IQR; sampled every 50 rounds.",
        ha="center", fontsize=7.6, color="#4A5568",
    )
    fig.savefig(OUT_FIGS / "fig3_stability.png", dpi=600)
    plt.close(fig)
    print("Saved fig3_stability.png", flush=True)


if __name__ == "__main__":
    plot_stability(run_simulation())
