#!/usr/bin/env python3
"""Closed-loop equal-commitment scheduling control on recorded FLASH active-set traces.

Compares three target rules under the exact same V=0 Deficit-Queue scheduler
(matching selection/selector.py's deterministic tie-breaking):
  1. Nominal targets (pi^data)
  2. Equal-commitment uniform scaling (R * pi^data at round W=40, matching FedAPQ's per-seed retention R)
  3. Availability-calibrated targets (FedAPQ truncation + budget scaling at round W=40)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPRO_DIR = Path(__file__).resolve().parent
ROOT = REPRO_DIR.parent
LOG_CSV = ROOT / "log" / "csv"
OUT_DATA = REPRO_DIR / "data"
RT = "Cifar10_SimpleCNN_K6_real-trace"
MAIN_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
HO_SEEDS = list(range(10, 20))
N, K, W, T = 100, 6, 40, 200
BETA, DELTA = 0.9, 0.05


def estimate_rho_at_W(active_sets: list[np.ndarray]) -> np.ndarray:
    s = np.zeros((W, N), dtype=int)
    for t in range(W):
        s[t, active_sets[t]] = 1
    n00 = np.sum((s[:-1] == 0) & (s[1:] == 0), axis=0)
    n01 = np.sum((s[:-1] == 0) & (s[1:] == 1), axis=0)
    n10 = np.sum((s[:-1] == 1) & (s[1:] == 0), axis=0)
    n11 = np.sum((s[:-1] == 1) & (s[1:] == 1), axis=0)
    p01 = (n01 + 1.0) / (n00 + n01 + 2.0)
    p10 = (n10 + 1.0) / (n10 + n11 + 2.0)
    return p01 / (p01 + p10)


def calibrate(pi_data: np.ndarray, rho_hat: np.ndarray) -> np.ndarray:
    pi_star = np.minimum(pi_data, BETA * rho_hat)
    z_sum = float(np.sum(pi_star))
    alpha = 1.0 if z_sum == 0.0 else min(1.0, K * (1.0 - DELTA) / z_sum)
    return alpha * pi_star


def run_closed_loop_v0(active_sets: list[np.ndarray], seed: int, pi_warm: np.ndarray, pi_post: np.ndarray):
    q = np.zeros(N, dtype=float)
    selected_history = []
    for r in range(1, T + 1):
        active = active_sets[r - 1]
        if len(active) <= K:
            sel = active.copy()
        else:
            scores = q[active]
            tie_rng = np.random.default_rng((int(seed) * 1_000_003 + int(r)) % (2 ** 63))
            tie_priority = tie_rng.permutation(len(active))
            order = np.lexsort((tie_priority, -scores))
            sel = np.sort(active[order[:K]].astype(int))
        selected_history.append(sel)
        a = np.zeros(N, dtype=float)
        a[sel] = 1.0
        target = pi_warm if r < W else pi_post
        q = np.maximum(0.0, q + target - a)
    return selected_history, q


def compute_endpoints(selected_history, q_term, own_target, pi_data):
    h_len = T - W
    a_mat = np.zeros((h_len, N), dtype=float)
    for idx, r_idx in enumerate(range(W, T)):
        a_mat[idx, selected_history[r_idx]] = 1.0
    x_bar = a_mat.mean(axis=0)
    own_sf = float(np.max(np.maximum(0.0, own_target - x_bar)))
    own_num = float(np.sum(np.maximum(0.0, own_target - x_bar)) / np.sum(own_target))
    nom_sf = float(np.max(np.maximum(0.0, pi_data - x_bar)))
    nom_num = float(np.sum(np.maximum(0.0, pi_data - x_bar)) / np.sum(pi_data))
    pos = own_target > 1e-12
    z = np.minimum(x_bar[pos] / own_target[pos], 1.0)
    jcap = float((np.sum(z) ** 2) / (np.sum(pos) * np.sum(z ** 2)))
    return {
        "retention": float(np.sum(own_target) / np.sum(pi_data)),
        "own_maxSF": own_sf,
        "own_NUM": own_num,
        "own_Jcap": jcap,
        "B_T": float(np.max(q_term)),
        "nominal_maxSF": nom_sf,
        "nominal_NUM": nom_num,
    }


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    per_seed_rows = []
    summary_rows = []
    for batch, seeds, tag in [("main", MAIN_SEEDS, "rp"), ("heldout", HO_SEEDS, "rc_ho")]:
        arm_records = {"Nominal": [], "Uniform-Scale": [], "Avail-Calibrated": []}
        for sd in seeds:
            src_path = LOG_CSV / f"fedavg_deficit-queue_{tag}_{RT}_seed{sd}.csv"
            df = pd.read_csv(src_path).sort_values("round").reset_index(drop=True)
            active_sets = [np.sort(np.array(json.loads(x), dtype=int)) for x in df["true_active_ids"]]
            pi_data = np.array(json.loads(df.loc[0, "rho_star"]), dtype=float)
            rho_hat = estimate_rho_at_W(active_sets)
            pi_cal = calibrate(pi_data, rho_hat)
            ret = float(np.sum(pi_cal) / np.sum(pi_data))
            pi_unif = ret * pi_data

            for arm_name, pi_post in [
                ("Nominal", pi_data),
                ("Uniform-Scale", pi_unif),
                ("Avail-Calibrated", pi_cal),
            ]:
                sel_hist, q_term = run_closed_loop_v0(active_sets, sd, pi_data, pi_post)
                ep = compute_endpoints(sel_hist, q_term, pi_post, pi_data)
                row = {"batch": batch, "seed": sd, "arm": arm_name, **ep}
                per_seed_rows.append(row)
                arm_records[arm_name].append(ep)

        for arm_name, rows in arm_records.items():
            dfa = pd.DataFrame(rows)
            srow = {"batch": batch, "arm": arm_name, "n_seeds": len(seeds)}
            for col in dfa.columns:
                vals = dfa[col].to_numpy(dtype=float)
                m = float(np.mean(vals))
                hw = float(stats.t.ppf(0.975, len(vals) - 1) * np.std(vals, ddof=1) / np.sqrt(len(vals)))
                srow[f"{col}_mean"] = m
                srow[f"{col}_ci95"] = hw
            summary_rows.append(srow)

    pd.DataFrame(per_seed_rows).to_csv(OUT_DATA / "equal_commitment_flash_per_seed.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_DATA / "equal_commitment_flash_summary.csv", index=False)
    print("Exported equal_commitment_flash_per_seed.csv and equal_commitment_flash_summary.csv")


if __name__ == "__main__":
    main()
