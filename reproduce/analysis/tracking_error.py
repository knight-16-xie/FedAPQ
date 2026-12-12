"""Target tracking error: how far realized selection rates fall short of the
arm's own advertised targets rho*.

    max-gap  = max_i (rho*_i - xbar_i)_+
    unmet    = sum_i (rho*_i - xbar_i)_+

xbar is computed from selected_ids over all rounds; rho* is taken from the
last round's rho_star column (for projection arms this is the converged
projected target). More faithful to constraint (8) than the Jain index,
which measures uniformity rather than target attainment.

Edit CONFIG, run from the repo root:  python -m reproduce.analysis.tracking_error
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

CSV_DIR = os.path.join(".", "log", "csv")
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
NUM_CLIENTS = 100

ARMS = {
    "dqueue": "fedavg_deficit-queue_n100_h200_K10_markov",
    "FedAPQ": "fedavg_dpp_apq_n100_h200_K10_markov",
}


def main():
    print(f"{'arm':10s} {'max-gap':>16s} {'unmet mass':>16s}  (over {len(SEEDS)} seeds)")
    for name, base in ARMS.items():
        errs, unmet = [], []
        for sd in SEEDS:
            path = os.path.join(CSV_DIR, f"{base}_seed{sd}.csv")
            if not os.path.exists(path):
                print(f"[warn] missing: {path}")
                continue
            rows = list(csv.DictReader(open(path)))
            cnt = np.zeros(NUM_CLIENTS)
            for r in rows:
                for i in json.loads(r["selected_ids"]):
                    cnt[i] += 1
            xbar = cnt / len(rows)
            rho = np.array(json.loads(rows[-1]["rho_star"]))
            gap = np.maximum(rho - xbar, 0)
            errs.append(gap.max())
            unmet.append(gap.sum())
        if errs:
            print(f"{name:10s} {np.mean(errs):8.3f}±{np.std(errs):.3f} "
                  f"{np.mean(unmet):8.3f}±{np.std(unmet):.3f}")


if __name__ == "__main__":
    main()
