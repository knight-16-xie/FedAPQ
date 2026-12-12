"""B3: capacity-certificate slack table for the three formal settings.

For each setting and each of the nominal (rho_data) and adjusted (FedAPQ
rho*) target vectors, reports:

  - min singleton slack     min_i (avail_i - rho_i)
  - aggregate slack         K - sum_i rho_i
  - min tested-subset slack min over prefix families of
                            supply(S) - sum_{i in S} rho_i
  - #subsets checked        (families x N prefixes)

Subset supply E[min(K, |A ∩ S|)] is computed two ways:
  PB  : Poisson-binomial DP from the empirical marginal availabilities
        (exact under the independence of Assumption 1);
  emp : directly from the logged post-warm-up availability history
        min(K, |A_t ∩ S|) averaged over rounds — no independence assumption,
        which is what makes the FLASH column honest.

A negative slack under `emp` is a definite infeasibility witness for that
subset on the realized trace. Run:  python -m reproduce.analysis.certificate_table
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

csv.field_size_limit(10_000_000)

CSV_DIR = os.path.join(".", "log", "csv")
OUT_DIR = os.path.join(".", "output", "revision")
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
WARMUP = 40

SETTINGS = {
    "c10": ("fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K10_markov", 100, 10),
    "c100": ("fedavg_dpp_rp_v01_Cifar100_ResNet10_K10_markov", 100, 10),
    "rt": ("fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K6_real-trace", 100, 6),
}

FAMILIES = {
    "pi-asc": lambda rho, pi: np.argsort(pi, kind="stable"),
    "rho-desc": lambda rho, pi: np.argsort(-rho, kind="stable"),
    "gap-desc": lambda rho, pi: np.argsort(-(rho - pi), kind="stable"),
    "ratio-desc": lambda rho, pi: np.argsort(-(rho / (pi + 1e-9)), kind="stable"),
}


def load(base, seed):
    path = os.path.join(CSV_DIR, f"{base}_seed{seed}.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["round"]))
    return rows


def prefix_supplies_pb(pis, K):
    pmf = np.zeros(len(pis) + 1)
    pmf[0] = 1.0
    ks = np.minimum(np.arange(len(pis) + 1), K)
    out = np.empty(len(pis))
    for m, p in enumerate(pis, start=1):
        pmf[1:m + 1] = pmf[1:m + 1] * (1 - p) + pmf[:m] * p
        pmf[0] *= (1 - p)
        out[m - 1] = float(np.dot(pmf[:m + 1], ks[:m + 1]))
    return out


def min_subset_slack(rho, avail_hist, K, mode):
    """Minimum prefix slack across families; avail_hist is (T, N) binary."""
    pi = avail_hist.mean(axis=0)
    best = np.inf
    for orderer in FAMILIES.values():
        order = orderer(rho, pi)
        demand = np.cumsum(rho[order])
        if mode == "pb":
            supply = prefix_supplies_pb(pi[order], K)
        else:  # empirical joint supply from the realized trace
            counts = np.cumsum(avail_hist[:, order], axis=1)
            supply = np.minimum(K, counts).mean(axis=0)
        best = min(best, float(np.min(supply - demand)))
    return best


def neg_check_count(rho, avail_hist, K):
    """(#negative prefix checks, total checks) across all families (emp supply)."""
    pi = avail_hist.mean(axis=0)
    neg = total = 0
    for orderer in FAMILIES.values():
        order = orderer(rho, pi)
        demand = np.cumsum(rho[order])
        counts = np.cumsum(avail_hist[:, order], axis=1)
        supply = np.minimum(K, counts).mean(axis=0)
        neg += int(np.sum(supply - demand < -1e-9))
        total += len(rho)
    return neg, total


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = [
        "# Prefix-family feasibility screening (B3)",
        "",
        "Semantics: passing means NO VIOLATION WAS FOUND in the checked",
        "prefix families; it is a screening over heuristic candidate subsets,",
        "NOT a proof of membership in the full capacity region. A negative",
        "empirical slack is a definite infeasibility witness for that subset",
        "on the realized trace. Per-seed worst values and failure counts are",
        "reported alongside means (a positive mean of per-seed minima does",
        "NOT imply every seed passes).",
        "",
        f"families={list(FAMILIES)}, prefixes per family = N, "
        f"seeds={SEEDS}, post-warm-up window, empirical joint supply\n",
        "| setting | target | mean min singleton slack | mean min subset slack "
        "| worst-seed min slack | neg checks | failing seeds |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for name, (base, N, K) in SETTINGS.items():
        acc = {t: {"s1": [], "emp": [], "neg": 0, "tot": 0, "fail": 0}
               for t in ("nominal", "adjusted")}
        n_seeds = 0
        for sd in SEEDS:
            rows = load(base, sd)
            if rows is None:
                continue
            n_seeds += 1
            post = [r for r in rows if int(r["round"]) > WARMUP]
            A = np.zeros((len(post), N))
            for t, r in enumerate(post):
                A[t, json.loads(r["true_active_ids"])] = 1.0
            pi = A.mean(axis=0)
            rho_data = np.asarray(json.loads(rows[0]["rho_star"]), dtype=float)
            rho_own = np.asarray(json.loads(rows[-1]["rho_star"]), dtype=float)
            for tag, rho in (("nominal", rho_data), ("adjusted", rho_own)):
                acc[tag]["s1"].append(float(np.min(pi - rho)))
                acc[tag]["emp"].append(min_subset_slack(rho, A, K, "emp"))
                neg, tot = neg_check_count(rho, A, K)
                acc[tag]["neg"] += neg
                acc[tag]["tot"] += tot
                acc[tag]["fail"] += int(neg > 0)
        for tag in ("nominal", "adjusted"):
            a = acc[tag]
            lines.append(
                f"| {name} | {tag} | {np.mean(a['s1']):+.4f} "
                f"| {np.mean(a['emp']):+.4f} | {np.min(a['emp']):+.4f} "
                f"| {a['neg']}/{a['tot']} | {a['fail']}/{n_seeds} |")
    report = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "certificate_table.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
