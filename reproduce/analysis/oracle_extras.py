"""A6 supplement: extra endpoints for the oracle availability-score ablation.

Reviewer concern: the oracle ablation only compares final accuracy, which
cannot rule out transient benefits of availability forecasts (backlog,
staleness, inter-selection gaps, early-round accuracy). This script computes
those endpoints from the existing N=20 oracle CSVs (5 paired seeds).

Run from repo root:  python -m reproduce.analysis.oracle_extras
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

csv.field_size_limit(10_000_000)

CSV_DIR = os.path.join(".", "log", "csv")
SEEDS = [42, 1, 2, 3, 4]
N = 20
WARMUP = 40

ARMS = {
    "random-k": "fedavg_random-k_rp_orc_Cifar10_SimpleCNN_K5_markov",
    "dqueue": "fedavg_deficit-queue_rp_orc_Cifar10_SimpleCNN_K5_markov",
    "oracle-markov": "fedavg_markov-k_rp_orc_mbest_Cifar10_SimpleCNN_K5_markov",
    "deficit+oracle": "fedavg_mpas_rp_orc_dmbest_Cifar10_SimpleCNN_K5_markov",
}


def load(base, seed):
    path = os.path.join(CSV_DIR, f"{base}_seed{seed}.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["round"]))
    return rows


def reduce(rows):
    acc = np.asarray([float(r["total_acc"]) for r in rows])
    T = int(rows[-1]["round"])
    out = {
        "acc_last10": float(acc[-10:].mean()),
        "acc_r50": float(acc[45:50].mean()) if len(acc) >= 50 else float("nan"),
        "mean_age": float(np.mean([float(r["mean_age"]) for r in rows])),
        "max_age": float(np.max([float(r["max_age"]) for r in rows])),
    }
    # inter-selection gaps per client over the post-warm-up window.
    # Right-censoring: a client not selected again before the horizon carries
    # an OPEN gap of length T - last_selection; ignoring it under-reports the
    # maximum gap, so we report closed-gap stats plus a censored-inclusive max.
    gaps = []
    open_gap_start = {i: WARMUP for i in range(N)}
    for r in rows:
        t = int(r["round"])
        if t <= WARMUP:
            for i in json.loads(r["selected_ids"]):
                open_gap_start[i] = t
            continue
        for i in json.loads(r["selected_ids"]):
            gaps.append(t - open_gap_start.get(i, WARMUP))
            open_gap_start[i] = t
    censored = np.asarray([T - open_gap_start[i] for i in range(N)], dtype=float)
    g = np.asarray(gaps, dtype=float)
    if g.size:
        out["gap_mean"] = float(g.mean())
        out["gap_p95"] = float(np.percentile(g, 95))
        out["gap_max_closed"] = float(g.max())
        out["gap_max_incl_censored"] = float(max(g.max(), censored.max()))
        out["censored_open_gaps"] = float(np.sum(censored > g.max()))
    return out


def main():
    keys = None
    print(f"Oracle ablation extras (N={N}, seeds={SEEDS}, post-warm-up W={WARMUP})\n")
    for arm, base in ARMS.items():
        per_seed = []
        for sd in SEEDS:
            rows = load(base, sd)
            if rows is None:
                print(f"[warn] {arm}: missing seed {sd}")
                continue
            per_seed.append(reduce(rows))
        if not per_seed:
            continue
        agg = {k: float(np.mean([m[k] for m in per_seed if k in m]))
               for k in per_seed[0]}
        if keys is None:
            keys = list(agg)
            print("| arm | " + " | ".join(keys) + " |")
            print("|---|" + "---:|" * len(keys))
        print(f"| {arm} | " + " | ".join(f"{agg[k]:.4f}" for k in keys) + " |")


if __name__ == "__main__":
    main()
