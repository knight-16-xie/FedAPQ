"""B1/B2: training-free scheduling simulations for the queue-stability claims.

No neural network is trained: only the availability process and the selection
layer are simulated, so horizons of 1e4-1e5 rounds and N up to 1000 cost
seconds. The queue recursions are byte-identical to fedapq/selection/selector.py
(validated against the logged trajectories in reproduce/analysis/revision_metrics.py).

Scenarios
  feasible : targets well inside the availability caps and budget;
  level1   : per-client violations (large data mass on low-availability
             clients, rho_i > pi_i for some i);
  level2   : aggregate violation (sum rho > K) on top of feasible caps;
  level3   : common-shock groups -- every marginal cap holds, but a group
             of clients shares an on/off gate so their JOINT service supply
             is below their total target (invisible to cap-only projection).

Schedulers
  dqueue        : MaxWeight on deficit queues vs. the nominal targets;
  cs-ucb-q      : virtual queue D + eta*UCB (synthetic Bernoulli rewards),
                  forced exploration for unseen clients, vs. nominal targets;
  fedapq        : frequency-estimated availability caps (beta=0.9), budget
                  slack delta=0.05, project once at W=40 and freeze, V=0;
  fedapq-subset : fedapq plus a group-capacity cap for declared groups,
                  using the empirical warm-up estimate of
                  E[min(K, |A ∩ G|)] (candidate Algorithm 2).

Run from repo root:  python -m reproduce.analysis.queue_sim
Writes output/revision/queue_sim.md + figures/queue_sim_stability.png
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(".", "output", "revision")
FIG_DIR = os.path.join(".", "figures")

T = 10_000
N = 100
K = 10
W = 40
BETA = 0.9
DELTA = 0.05
SEEDS = [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------
# availability processes
# --------------------------------------------------------------------------

class MarkovAvail:
    """Independent two-state chains; three classes as in the paper."""

    def __init__(self, n, rng):
        self.n = n
        params = [(0.7, 0.1), (0.1, 0.1), (0.5, 0.5)]  # (p01, p10)
        self.p01 = np.empty(n)
        self.p10 = np.empty(n)
        for i in range(n):
            self.p01[i], self.p10[i] = params[i % 3]
        self.pi = self.p01 / (self.p01 + self.p10)
        self.s = (rng.random(n) < self.pi).astype(int)
        self.rng = rng

    def step(self):
        u = self.rng.random(self.n)
        go_on = (self.s == 0) & (u < self.p01)
        go_off = (self.s == 1) & (u < self.p10)
        self.s = np.where(go_on, 1, np.where(go_off, 0, self.s))
        return self.s.copy()


class CommonShockAvail(MarkovAvail):
    """s_i(t) = g(t) * z_i(t) for clients in the shocked group.

    Group members have HIGH individual availability, but a shared gate g(t)
    (sticky two-state chain, stationary p_gate) switches the whole group off
    together. Marginal availability = p_gate * pi_z can still exceed each
    member's target cap, while the joint supply E[min(K,|A ∩ G|)] cannot.
    """

    def __init__(self, n, rng, group, gate_p01=0.1, gate_p10=0.1, z_pi=0.9):
        super().__init__(n, rng)
        self.group = np.asarray(group, dtype=int)
        self.gate_p01, self.gate_p10 = gate_p01, gate_p10
        self.gate = 1
        # group members: fast i.i.d.-ish individual chains with high pi
        self.p01[self.group] = z_pi
        self.p10[self.group] = 1.0 - z_pi
        self.pi = self.p01 / (self.p01 + self.p10)
        gate_pi = gate_p01 / (gate_p01 + gate_p10)
        self.pi_effective = self.pi.copy()
        self.pi_effective[self.group] *= gate_pi

    def step(self):
        s = super().step()
        u = self.rng.random()
        if self.gate == 1 and u < self.gate_p10:
            self.gate = 0
        elif self.gate == 0 and u < self.gate_p01:
            self.gate = 1
        s[self.group] *= self.gate
        return s


# --------------------------------------------------------------------------
# schedulers (recursions identical to fedapq/selection/selector.py)
# --------------------------------------------------------------------------

def topk(scores, active_idx, k, rng):
    tie = rng.random(len(active_idx))
    order = np.lexsort((tie, -scores))
    return active_idx[order[:k]]


class DQueue:
    name = "dqueue"

    def __init__(self, n, k, rho, rng, **kw):
        self.n, self.k, self.rho, self.rng = n, k, rho.copy(), rng
        self.Q = np.zeros(n)

    def select(self, s, t):
        active = np.nonzero(s)[0]
        if len(active) <= self.k:
            sel = active
        else:
            sel = topk(self.Q[active], active, self.k, self.rng)
        x = np.zeros(self.n)
        x[sel] = 1.0
        self.Q = np.maximum(0.0, self.Q + self.rho - x)
        return sel


class CSUCBQ:
    """Virtual queue + eta*UCB with synthetic exogenous Bernoulli rewards."""
    name = "cs-ucb-q"

    def __init__(self, n, k, rho, rng, eta=1.0, **kw):
        self.n, self.k, self.rho, self.rng, self.eta = n, k, rho.copy(), rng, eta
        self.D = np.zeros(n)
        self.mu = rng.uniform(0.2, 0.8, size=n)  # latent reward means
        self.rsum = np.zeros(n)
        self.m = np.zeros(n, dtype=int)
        self.t = 0

    def select(self, s, t):
        self.t += 1
        active = np.nonzero(s)[0]
        ucb = np.empty(len(active))
        for j, i in enumerate(active):
            if self.m[i] == 0:
                ucb[j] = np.inf
            else:
                ucb[j] = min(1.0, self.rsum[i] / self.m[i]
                             + np.sqrt(2 * np.log(max(self.t, 2)) / self.m[i]))
        score = self.D[active] + self.eta * ucb
        sel = active if len(active) <= self.k else topk(score, active, self.k, self.rng)
        x = np.zeros(self.n)
        x[sel] = 1.0
        for i in sel:
            self.m[i] += 1
            self.rsum[i] += float(self.rng.random() < self.mu[i])
        self.D = np.maximum(0.0, self.D + self.rho - x)
        return sel

    @property
    def Q(self):
        return self.D


class FedAPQ(DQueue):
    """Cap-only projection at W, then freeze (V=0 deficit scheduling)."""
    name = "fedapq"

    def __init__(self, n, k, rho, rng, groups=None, **kw):
        super().__init__(n, k, rho, rng)
        self.rho_data = rho.copy()
        self.avail_count = np.zeros(n)
        self.rounds_seen = 0
        self.frozen = False
        self.groups = groups
        self.group_hist = [] if groups else None

    def project(self):
        pi_hat = self.avail_count / max(self.rounds_seen, 1)
        cap = BETA * pi_hat
        rho = np.minimum(self.rho_data, cap)
        rho = self._extra_caps(rho)
        total = self.k * (1.0 - DELTA)
        if rho.sum() > total:
            rho *= total / rho.sum()
        return rho

    def _extra_caps(self, rho):
        return rho

    def select(self, s, t):
        self.avail_count += s
        self.rounds_seen += 1
        if self.group_hist is not None and not self.frozen:
            self.group_hist.append(
                [min(self.k, int(s[g].sum())) for g in self.groups])
        if t == W and not self.frozen:
            self.rho = self.project()
            self.frozen = True
        return super().select(s, t)


class FedAPQSubset(FedAPQ):
    """FedAPQ + declared-group capacity caps (candidate Algorithm 2):
    for each declared group G, scale members so that
    sum_{i in G} rho_i <= beta * (warm-up mean of min(K, |A ∩ G|))."""
    name = "fedapq-subset"
    oracle_supply = None  # set to {group_index: supply} for the oracle variant

    def _extra_caps(self, rho):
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


class FedAPQSubsetOracle(FedAPQSubset):
    """Same, with the true long-run joint supply (separates the architecture
    from the finite-window supply estimator)."""
    name = "fedapq-subset-oracle"


class FedAPQLCB(FedAPQ):
    """Cap-only projection on a lower confidence bound of pi_hat (z=1):
    absorbs finite-window estimation error that can leave residual Level-I
    infeasibility when the posterior-mean cap exceeds the true availability."""
    name = "fedapq-lcb"
    z = 1.0

    def project(self):
        n = max(self.rounds_seen, 1)
        pi_hat = self.avail_count / n
        lcb = np.clip(pi_hat - self.z * np.sqrt(pi_hat * (1 - pi_hat) / n), 0.0, 1.0)
        cap = BETA * lcb
        rho = np.minimum(self.rho_data, cap)
        total = self.k * (1.0 - DELTA)
        if rho.sum() > total:
            rho *= total / rho.sum()
        return rho


def prefix_supplies(pis, K):
    """E[min(K, X_m)] for every prefix m of the given ordering, X_m the
    Poisson-binomial sum of the first m Bernoullis (incremental DP)."""
    pmf = np.zeros(len(pis) + 1)
    pmf[0] = 1.0
    out = np.empty(len(pis))
    ks = np.minimum(np.arange(len(pis) + 1), K)
    for m, p in enumerate(pis, start=1):
        pmf[1:m + 1] = pmf[1:m + 1] * (1 - p) + pmf[:m] * p
        pmf[0] *= (1 - p)
        out[m - 1] = float(np.dot(pmf[:m + 1], ks[:m + 1]))
    return out


class FedAPQCert(FedAPQ):
    """Certificate-guided projection (candidate Algorithm 2 for independent
    availability): after the marginal caps, enforce the prefix-family subset
    constraints sum_{i in prefix} rho_i <= beta * E[min(K, |A ∩ prefix|)],
    with the supply computed by the Poisson-binomial DP from pi_hat (the same
    computation as the Sec.5 feasibility certificate, turned into caps)."""
    name = "fedapq-cert"
    families = ("pi_asc", "ratio_desc")
    passes = 3

    def _extra_caps(self, rho):
        pi_hat = self.avail_count / max(self.rounds_seen, 1)
        for _ in range(self.passes):
            changed = False
            for fam in self.families:
                if fam == "pi_asc":
                    order = np.argsort(pi_hat, kind="stable")
                else:
                    order = np.argsort(-(rho / (pi_hat + 1e-9)), kind="stable")
                supply = BETA * prefix_supplies(pi_hat[order], self.k)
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


# --------------------------------------------------------------------------
# scenarios
# --------------------------------------------------------------------------

def make_targets(pi, rng, mode):
    """Data-proportional-style targets rho = min(1, K * size_share)."""
    sizes = rng.lognormal(0.0, 1.0, size=len(pi))
    if mode == "feasible":
        rho = np.minimum(1.0, K * sizes / sizes.sum())
        # keep well inside caps and budget
        rho = np.minimum(rho, 0.7 * pi)
        rho *= min(1.0, 0.9 * K / rho.sum())
    elif mode == "level1":
        # assign the largest masses to the least-available clients
        order_sz = np.argsort(-sizes)
        order_pi = np.argsort(pi)
        sz = np.empty_like(sizes)
        sz[order_pi] = sizes[order_sz]
        rho = np.minimum(1.0, K * sz / sz.sum())
    elif mode == "level2":
        rho = np.minimum(1.0, K * sizes / sizes.sum())
        rho = np.minimum(rho, 0.7 * pi)
        rho *= 1.25 * K / rho.sum()  # overcommit the budget by 25%
        rho = np.minimum(rho, 1.0)
    else:
        raise ValueError(mode)
    return rho


def make_level3(rng, group_size=20, target=0.38):
    """Marginals fine, joint infeasible: group members get individual
    z-availability 0.9 gated at 50%, marginal pi = 0.45; per-client target
    0.38 < 0.9*0.45 = 0.405 passes every marginal check, but the group's
    joint supply E[min(K,|A∩G|)] ~= 0.5*K = 5 < group demand 7.6."""
    group = np.arange(group_size)
    avail = CommonShockAvail(N, rng, group)
    rho = np.full(N, 0.5 * K / N * 0.5)  # light background load
    rho[group] = target
    return avail, rho, [group]


def run(scheduler_cls, avail, rho, rng, groups=None, horizon=T):
    sched = scheduler_cls(N, K, rho, rng, groups=groups)
    qmax = np.empty(horizon)
    sel_count = np.zeros(N)
    for t in range(1, horizon + 1):
        s = avail.step()
        sel = sched.select(s, t)
        sel_count[sel] += 1
        qmax[t - 1] = sched.Q.max()
    xbar = sel_count / horizon
    rho_adv = sched.rho  # advertised (projected for fedapq, nominal otherwise)
    post = slice(horizon // 2, None)
    slope = np.polyfit(np.arange(horizon)[post], qmax[post], 1)[0]
    return {
        "qmax_final": float(qmax[-1]),
        "qmax_peak": float(qmax.max()),
        "slope": float(slope),
        "maxSF_adv": float(np.maximum(rho_adv - xbar, 0.0).max()),
        "maxSF_nom": float(np.maximum(rho - xbar, 0.0).max()),
        "curve": qmax,
    }


SCHEDULERS = [DQueue, CSUCBQ, FedAPQ]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    lines = [f"# Pure-scheduling simulations (T={T}, N={N}, K={K}, "
             f"W={W}, beta={BETA}, delta={DELTA}, seeds={SEEDS})\n"]
    curves = {}  # (scenario, scheduler) -> mean curve

    scenarios = ["feasible", "level1", "level2", "level3"]
    for scen in scenarios:
        lines.append(f"\n## Scenario `{scen}`\n")
        lines.append("| scheduler | Qmax(T) | peak Qmax | slope (last half) "
                     "| maxSF advertised | maxSF nominal |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        if scen == "level3":
            scheds = SCHEDULERS + [FedAPQSubset, FedAPQSubsetOracle]
        else:
            scheds = SCHEDULERS + [FedAPQCert, FedAPQLCB]
        for cls in scheds:
            res = []
            for sd in SEEDS:
                rng = np.random.default_rng(1000 + sd)
                if scen == "level3":
                    avail, rho, groups = make_level3(rng)
                    if cls is FedAPQSubsetOracle:
                        # true long-run joint supply of the shocked group
                        probe = make_level3(np.random.default_rng(7))[0]
                        sup = [min(K, int(probe.step()[groups[0]].sum()))
                               for _ in range(50_000)]
                        cls.oracle_supply = {0: float(np.mean(sup))}
                else:
                    avail = MarkovAvail(N, rng)
                    rho = make_targets(avail.pi, rng, scen)
                    groups = None
                res.append(run(cls, avail, rho, np.random.default_rng(sd),
                               groups=groups))
            agg = {k: float(np.mean([r[k] for r in res]))
                   for k in res[0] if k != "curve"}
            curves[(scen, cls.name)] = np.mean([r["curve"] for r in res], axis=0)
            lines.append(
                f"| {cls.name} | {agg['qmax_final']:.1f} | {agg['qmax_peak']:.1f} "
                f"| {agg['slope']:.5f} | {agg['maxSF_adv']:.4f} "
                f"| {agg['maxSF_nom']:.4f} |")

        if scen == "level1":
            # Proposition 2 check: worst client's Q(T)/T vs rho - pi
            rng = np.random.default_rng(1000)
            avail = MarkovAvail(N, rng)
            rho = make_targets(avail.pi, rng, "level1")
            gap = np.max(rho - avail.pi)
            r = run(DQueue, avail, rho, np.random.default_rng(0))
            lines.append(f"\nProposition-2 check: max_i (rho_i - pi_i) = {gap:.4f}, "
                         f"observed Qmax(T)/T = {r['qmax_final'] / T:.4f} "
                         f"(theory: >= {gap:.4f})")

    # figure: Qmax trajectories per scenario
    fig, axes = plt.subplots(1, len(scenarios), figsize=(16, 3.6), sharex=True)
    for ax, scen in zip(axes, scenarios):
        for (s, name), curve in curves.items():
            if s != scen:
                continue
            ax.plot(curve, lw=1.2, label=name)
        ax.set_title(scen)
        ax.set_xlabel("round")
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    axes[0].set_ylabel(r"$\max_i Q_i(t)$ (log)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "queue_sim_stability.png"), dpi=200)
    fig.savefig(os.path.join(FIG_DIR, "queue_sim_stability.pdf"))

    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "queue_sim.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\n[saved] {OUT_DIR}/queue_sim.md + {FIG_DIR}/queue_sim_stability.png")


if __name__ == "__main__":
    main()
