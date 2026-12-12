"""Paired within-seed analysis for budget-constrained selection experiments.

§8.1 of the action guide: 3-5 seeds cannot resolve a ~0.01 effect when comparing
raw group means (seed-level std ~0.024 swamps it). But participation trace and
data split are seed-determined, so running each arm on the SAME seeds turns the
comparison into a paired design: we test the per-seed DIFFERENCE, whose variance
is far smaller (shared seed noise cancels).

This script:
  - loads each arm's per-round CSV across seeds,
  - reduces each run to last-N-round means of the chosen metrics,
  - for every arm vs a reference arm, reports per-seed differences plus a
    paired t-test and a sign test.

Edit CONFIG below, then run from the repo root:
    python -m reproduce.analysis.paired_analysis
"""

from __future__ import annotations

import csv
import os

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
CSV_DIR = os.path.join(".", "log", "csv")
SEEDS = [42, 1, 2, 3, 4]
LAST_N = 10                         # average over the last N rounds
METRICS = ["total_acc", "macro_acc", "bottom3_class_acc", "sel_rate_jain"]
REFERENCE = "deficit-k"            # arm every other arm is compared against
REQUIRE_ALL_SEEDS = True           # protocol v2: fail loudly on missing paired seeds
NONINF_MARGIN = 0.01               # pre-registered non-inferiority margin (accuracy)
HOLM_CORRECTION = False            # apply Holm step-down within each metric

# arm label -> CSV basename WITHOUT the trailing "_seed<sd>.csv".
# Set H below to switch horizon (h80 / h30).
H = "h80"
ARMS = {
    "random-k":            f"fedavg_random-k_{H}_K5_markov",
    "deficit-k":           f"fedavg_deficit-k_{H}_K5_markov",
    "deficit-queue":       f"fedavg_deficit-queue_{H}_K5_markov",
    "estimated-inverse":   f"fedavg_markov-k_estinv_{H}_K5_markov",
    "markov-best-only":    f"fedavg_markov-k_mbest_{H}_K5_markov",
    "deficit+markov-best": f"fedavg_mpas_dmbest_{H}_K5_markov",
}
# --------------------------------------------------------------------------


def _last_n_means(path, metrics, last_n):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for m in metrics:
        vals = [float(r[m]) for r in rows[-last_n:] if r.get(m) not in (None, "")]
        out[m] = sum(vals) / len(vals) if vals else float("nan")
    return out


def _student_t_sf(t, df):
    """Survival function P(T > t) for Student-t with df degrees of freedom.

    Uses the regularized incomplete beta function so the small-sample tail is
    exact (the normal approximation is anti-conservative at n=5 and was
    overstating significance). No SciPy dependency.
    """
    if t < 0:
        return 1.0 - _student_t_sf(-t, df)
    x = df / (df + t * t)               # in (0, 1]
    # P(T > t) = 0.5 * I_x(df/2, 1/2)
    return 0.5 * _reg_incomplete_beta(x, df / 2.0, 0.5)


def _reg_incomplete_beta(x, a, b):
    """Regularized incomplete beta I_x(a, b) via the Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    import math
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta) / a

    def betacf(x, a, b):
        tiny = 1e-30
        c = 1.0
        d = 1.0 - (a + b) * x / (a + 1.0)
        d = tiny if abs(d) < tiny else d
        d = 1.0 / d
        h = d
        for m in range(1, 200):
            m2 = 2 * m
            aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
            d = 1.0 + aa * d
            d = tiny if abs(d) < tiny else d
            c = 1.0 + aa / c
            c = tiny if abs(c) < tiny else c
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
            d = 1.0 + aa * d
            d = tiny if abs(d) < tiny else d
            c = 1.0 + aa / c
            c = tiny if abs(c) < tiny else c
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-12:
                break
        return h

    # use symmetry for better convergence
    if x < (a + 1.0) / (a + b + 2.0):
        return front * betacf(x, a, b)
    lbeta_sym = math.lgamma(b) + math.lgamma(a) - math.lgamma(a + b)
    front_sym = math.exp(math.log(1.0 - x) * b + math.log(x) * a - lbeta_sym) / b
    return 1.0 - front_sym * betacf(1.0 - x, b, a)


def _paired_t_p(diffs):
    """Two-sided paired t-test p-value using the exact Student-t distribution."""
    n = len(diffs)
    if n < 2:
        return float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var <= 0:
        return 0.0 if mean != 0 else 1.0
    t = mean / ((var / n) ** 0.5)
    return min(1.0, 2.0 * _student_t_sf(abs(t), n - 1))


def _sign_test_p(diffs):
    """Two-sided sign test p-value (exact binomial, ignoring zeros)."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    from math import comb
    k = min(pos, neg)
    tail = sum(comb(n, j) for j in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def _t_ppf(q, df):
    """Student-t quantile via bisection on the sf (no SciPy needed here)."""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _student_t_sf(mid, df) > (1 - q):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _paired_ci(diffs, level=0.95):
    """Paired-difference confidence interval (t-based)."""
    n = len(diffs)
    if n < 2:
        return float("nan"), float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    half = _t_ppf(1 - (1 - level) / 2, n - 1) * (var / n) ** 0.5
    return mean - half, mean + half


def _noninferiority_p(diffs, margin):
    """One-sided p for H0: mean diff <= -margin vs H1: mean diff > -margin."""
    n = len(diffs)
    if n < 2:
        return float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var <= 0:
        return 0.0 if mean > -margin else 1.0
    t = (mean + margin) / ((var / n) ** 0.5)
    return _student_t_sf(t, n - 1)


def _holm(pvals):
    """Holm step-down adjusted p-values (preserves input order)."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    # load all arms x seeds
    data = {arm: {} for arm in ARMS}
    missing = []
    for arm, base in ARMS.items():
        for sd in SEEDS:
            path = os.path.join(CSV_DIR, f"{base}_seed{sd}.csv")
            if os.path.exists(path):
                data[arm][sd] = _last_n_means(path, METRICS, LAST_N)
            else:
                missing.append(path)
    if missing:
        msg = "missing paired seed CSV(s):\n  " + "\n  ".join(missing)
        if REQUIRE_ALL_SEEDS:
            raise SystemExit("[FATAL] " + msg + "\n(paired design requires every arm on every seed)")
        print("[warn] " + msg)

    if REFERENCE not in data:
        raise SystemExit(f"REFERENCE arm '{REFERENCE}' not in ARMS.")

    for metric in METRICS:
        print(f"\n================ metric: {metric}  (last {LAST_N} rounds) ================")
        print(f"reference = {REFERENCE}; non-inferiority margin = {NONINF_MARGIN}")
        header = (f"{'arm':22s} {'mean':>8s} {'Δvs ref':>9s} {'95% CI':>19s} "
                  f"{'t-p':>7s} {'sign-p':>7s} {'noninf-p':>9s}")
        print(header)
        ref = data[REFERENCE]
        rows_out = []
        for arm in ARMS:
            seeds_common = [sd for sd in SEEDS if sd in data[arm] and sd in ref]
            vals = [data[arm][sd][metric] for sd in seeds_common]
            mean = sum(vals) / len(vals) if vals else float("nan")
            if arm == REFERENCE or not seeds_common:
                print(f"{arm:22s} {mean:8.4f} {'—':>9s}")
                continue
            diffs = [data[arm][sd][metric] - ref[sd][metric] for sd in seeds_common]
            dmean = sum(diffs) / len(diffs)
            lo, hi = _paired_ci(diffs)
            tp = _paired_t_p(diffs)
            sp = _sign_test_p(diffs)
            nip = _noninferiority_p(diffs, NONINF_MARGIN)
            rows_out.append((arm, mean, dmean, lo, hi, tp, sp, nip))
        pvals = [r[5] for r in rows_out]
        adj = _holm(pvals) if (HOLM_CORRECTION and pvals) else pvals
        for (arm, mean, dmean, lo, hi, tp, sp, nip), tp_adj in zip(rows_out, adj):
            ci = f"[{lo:+.4f},{hi:+.4f}]"
            noninf_ok = " ✓" if (not (nip != nip) and nip < 0.05 and lo > -NONINF_MARGIN) else ""
            print(f"{arm:22s} {mean:8.4f} {dmean:+9.4f} {ci:>19s} "
                  f"{tp_adj:7.3f} {sp:7.3f} {nip:9.3f}{noninf_ok}")
        if HOLM_CORRECTION:
            print("(t-p Holm-adjusted within metric)")


if __name__ == "__main__":
    main()
