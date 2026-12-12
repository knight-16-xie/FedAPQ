"""rc5 preregistered confirmatory analysis (held-out FLASH batch).

Preregistration (fixed in run_baseline_reproduce.py BEFORE the runs):
  - held-out seeds 10..19 (never previously inspected; new device cohorts);
  - SINGLE primary comparison : FedAPQ vs CS-UCB-Q;
  - SINGLE primary endpoint   : last-10-round mean test accuracy;
  - primary test              : paired exact sign-flip permutation (2^10);
  - report effect size and 95% CI; no seeds added or dropped mid-run.

Decision rule: confirmatory success iff the two-sided exact permutation
p < 0.05 AND the paired 95% CI excludes 0. Everything below the primary
block is explicitly labelled secondary/descriptive.

Run from repo root:  python -m reproduce.analysis.rc5_confirmatory
"""

from __future__ import annotations

import csv
import itertools
import json
import os

import numpy as np
from scipy import stats

csv.field_size_limit(10_000_000)

CSV_DIR = os.path.join(".", "log", "csv")
SEEDS = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
N = 100
WARMUP = 40

ARMS = {
    "FedAPQ": "fedavg_dpp_rc_ho_Cifar10_SimpleCNN_K6_real-trace",
    "cs-ucb-q": "fedavg_cs-ucb-q_rc_ho_Cifar10_SimpleCNN_K6_real-trace",
    "dqueue": "fedavg_deficit-queue_rc_ho_Cifar10_SimpleCNN_K6_real-trace",
}


def load(base, seed):
    path = os.path.join(CSV_DIR, f"{base}_seed{seed}.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["round"]))
    return rows


def acc_last10(rows):
    return float(np.mean([float(r["total_acc"]) for r in rows[-10:]]))


def exact_signflip_p(d):
    """Two-sided exact sign-flip permutation p for the mean of paired diffs."""
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    n = len(d)
    count = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        if abs(np.mean(d * np.asarray(signs))) >= obs - 1e-15:
            count += 1
    return count / (2 ** n)


def secondary_metrics(rows):
    post = [r for r in rows if int(r["round"]) > WARMUP]
    T = len(post)
    sel = np.zeros(N)
    for r in post:
        sel[json.loads(r["selected_ids"])] += 1.0
    xbar = sel / T
    rho_own = np.asarray(json.loads(rows[-1]["rho_star"]), dtype=float)
    Q = np.zeros(N)
    for r in rows:
        rho = np.asarray(json.loads(r["rho_star"]), dtype=float)
        x = np.zeros(N)
        x[json.loads(r["selected_ids"])] = 1.0
        Q = np.maximum(0.0, Q + rho - x)
    jain = float(np.mean([float(r["sel_rate_jain"]) for r in rows[-10:]]))
    return {
        "maxSF_own": float(np.maximum(rho_own - xbar, 0.0).max()),
        "term_maxQ": float(Q.max()),
        "jain_last10": jain,
    }


def main():
    acc = {arm: [] for arm in ARMS}
    sec = {arm: [] for arm in ARMS}
    for arm, base in ARMS.items():
        for sd in SEEDS:
            rows = load(base, sd)
            assert int(rows[-1]["round"]) == 200, f"{arm} seed{sd}: incomplete run"
            acc[arm].append(acc_last10(rows))
            sec[arm].append(secondary_metrics(rows))

    a = np.asarray(acc["FedAPQ"])
    b = np.asarray(acc["cs-ucb-q"])
    d = a - b
    m = float(d.mean())
    hw = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    p_perm = exact_signflip_p(d)
    p_t = float(stats.ttest_rel(a, b).pvalue)
    try:
        p_w = float(stats.wilcoxon(a, b).pvalue)
    except Exception:
        p_w = float("nan")
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    cohen_dz = m / float(d.std(ddof=1))

    print("=" * 68)
    print("rc5 PREREGISTERED PRIMARY ANALYSIS (held-out seeds 10-19)")
    print("  comparison : FedAPQ vs CS-UCB-Q | endpoint: last-10 accuracy")
    print("=" * 68)
    print(f"  FedAPQ   mean acc : {a.mean():.4f}  (per-seed: {np.round(a,4).tolist()})")
    print(f"  CS-UCB-Q mean acc : {b.mean():.4f}  (per-seed: {np.round(b,4).tolist()})")
    print(f"  paired diff       : {m:+.4f}  95% CI [{m-hw:+.4f}, {m+hw:+.4f}]")
    print(f"  exact sign-flip p : {p_perm:.4f}   (primary test, two-sided)")
    print(f"  paired t p        : {p_t:.4f}   Wilcoxon p: {p_w:.4f}   (supporting)")
    print(f"  signs (+/-)       : {pos}/{neg}     Cohen's dz: {cohen_dz:+.3f}")
    success = (p_perm < 0.05) and (m - hw > 0 or m + hw < 0)
    print(f"  PREREGISTERED DECISION: {'CONFIRMED' if success else 'NOT CONFIRMED'}"
          f" (rule: perm p<0.05 AND 95% CI excludes 0)")

    print("\n--- secondary / descriptive (NOT part of the primary claim) ---")
    hdr = ["arm", "acc", "maxSF_own", "term_maxQ", "jain_last10"]
    print("| " + " | ".join(hdr) + " |")
    print("|---" * len(hdr) + "|")
    for arm in ARMS:
        s = {k: np.mean([x[k] for x in sec[arm]]) for k in sec[arm][0]}
        print(f"| {arm} | {np.mean(acc[arm]):.4f} | {s['maxSF_own']:.4f} "
              f"| {s['term_maxQ']:.2f} | {s['jain_last10']:.4f} |")
    dq = np.asarray(acc["dqueue"])
    d2 = a - dq
    m2 = float(d2.mean())
    hw2 = float(stats.t.ppf(0.975, 9) * d2.std(ddof=1) / np.sqrt(10))
    print(f"\n  (secondary) FedAPQ - dqueue acc: {m2:+.4f} "
          f"95% CI [{m2-hw2:+.4f}, {m2+hw2:+.4f}]")


if __name__ == "__main__":
    main()
