#!/usr/bin/env python3
"""Phase 2 lightweight CPU simulations and existing-log audits (zero NN training).

Outputs all CSV summaries under reproduce/results/:
  - phase2_flash_robustness.csv     (Exp 2A: K, round_seconds, min_available_seconds sweeps)
  - phase2_flash_diurnal.csv        (Exp 2A: 24h diurnal availability profile over 20 cohorts)
  - phase2_partial_obs.csv          (Exp 2B: check-in drop q & coarse reporting m)
  - phase2_sensitivity.csv          (Exp 2C: 1D sweeps of beta, delta, W)
  - phase2_queue_handling.csv       (Exp 2C: retain / reset / rescale at W=40)
  - phase2_baselines.csv            (Exp 2C: calibration baselines incl. LCB, Occ, CapMin, Oracle)
  - phase2_starvation_decile.csv    (Exp 2D: starvation rate, worst-decile, zero-opportunity frac)
  - phase2_scalability.csv          (Exp 2E: server wall-clock time for N in {100, 500, 1000})
"""
from __future__ import annotations

from importlib import import_module
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOG_CSV = ROOT / "log" / "csv"
EVIDENCE = HERE / "results" / "evidence"
OUT_DATA = HERE / "results"
FLASH_JSON = ROOT / "FLASH-main" / "data" / "state_traces.json"

RT = "Cifar10_SimpleCNN_K6_real-trace"
MAIN_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
HO_SEEDS = list(range(10, 20))
N_STD, K_STD, W_STD, T_STD = 100, 6, 40, 200
BETA_STD, DELTA_STD = 0.9, 0.05


def load_real_trace_cls():
    return import_module("fedapq.dpmodels.real-trace").real_trace


def mean_ci(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n == 0:
        return np.nan, np.nan
    m = float(np.mean(a))
    if n < 2:
        return m, 0.0
    hw = float(stats.t.ppf(0.975, n - 1) * np.std(a, ddof=1) / np.sqrt(n))
    return m, hw


def summarize_records(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_seeds"] = len(sub)
        for mc in metric_cols:
            m, h = mean_ci(sub[mc].to_numpy(dtype=float))
            row[f"{mc}_mean"] = m
            row[f"{mc}_ci95"] = h
        rows.append(row)
    return pd.DataFrame(rows)


def markov_plugin_rho(active_mat: np.ndarray) -> np.ndarray:
    """Section 4.2.1 Beta(1,1)-smoothed Markov plug-in availability estimator."""
    # active_mat shape (W, N) binary
    if active_mat.shape[0] < 2:
        return (active_mat.sum(axis=0) + 1.0) / (active_mat.shape[0] + 2.0)
    s0 = active_mat[:-1]
    s1 = active_mat[1:]
    n00 = np.sum((s0 == 0) & (s1 == 0), axis=0)
    n01 = np.sum((s0 == 0) & (s1 == 1), axis=0)
    n10 = np.sum((s0 == 1) & (s1 == 0), axis=0)
    n11 = np.sum((s0 == 1) & (s1 == 1), axis=0)
    p01 = (n01 + 1.0) / (n00 + n01 + 2.0)
    p10 = (n10 + 1.0) / (n10 + n11 + 2.0)
    return p01 / (p01 + p10)


def emp_occupancy_rho(active_mat: np.ndarray) -> np.ndarray:
    w_len = active_mat.shape[0]
    return (active_mat.sum(axis=0) + 1.0) / (w_len + 2.0)


def calibrate_targets(pi_data: np.ndarray, rho_hat: np.ndarray, K: int, beta: float, delta: float) -> np.ndarray:
    pi_star = np.minimum(pi_data, beta * rho_hat)
    z_sum = float(np.sum(pi_star))
    alpha = 1.0 if z_sum <= 0.0 else min(1.0, K * (1.0 - delta) / z_sum)
    return alpha * pi_star


def load_flash_cohort_logs(batch: str, seeds: list[int]):
    tag = "rp" if batch == "main" else "rc_ho"
    cohorts = {}
    for sd in seeds:
        path = LOG_CSV / f"fedavg_dpp_{tag}_{RT}_seed{sd}.csv"
        if batch == "main":
            path = LOG_CSV / f"fedavg_dpp_rp_v01_{RT}_seed{sd}.csv"
        df = pd.read_csv(path).sort_values("round").reset_index(drop=True)
        pi_data = np.array(json.loads(df.loc[0, "rho_star"]), dtype=float)
        mat = np.zeros((T_STD, N_STD), dtype=int)
        for t, s_json in enumerate(df["true_active_ids"]):
            ids = json.loads(s_json)
            if ids:
                mat[t, ids] = 1
        cohorts[sd] = (pi_data, mat)
    return cohorts


def run_trace_v0(
    active_mat: np.ndarray,
    seed: int,
    pi_warm: np.ndarray,
    pi_post: np.ndarray,
    W: int,
    K: int,
    queue_mode: str = "retain",
    eval_start: int | None = None,
    pi_data: np.ndarray | None = None,
    true_mat: np.ndarray | None = None,
):
    T_len, N_len = active_mat.shape
    if pi_data is None:
        pi_data = pi_warm
    if true_mat is None:
        true_mat = active_mat
    if eval_start is None:
        eval_start = W

    q = np.zeros(N_len, dtype=float)
    a_hist = np.zeros((T_len, N_len), dtype=float)

    for r_idx in range(T_len):
        r = r_idx + 1
        if r == W:
            if queue_mode == "reset":
                q = np.zeros(N_len, dtype=float)
            elif queue_mode == "rescale":
                scale = np.where(pi_warm > 1e-12, pi_post / np.maximum(pi_warm, 1e-12), 0.0)
                q = q * scale
            elif queue_mode != "retain":
                raise ValueError(queue_mode)

        active = np.flatnonzero(active_mat[r_idx])
        if len(active) <= K:
            sel = active
        else:
            scores = q[active]
            tie_rng = np.random.default_rng((int(seed) * 1_000_003 + int(r)) % (2 ** 63))
            tie_priority = tie_rng.permutation(len(active))
            order = np.lexsort((tie_priority, -scores))
            sel = active[order[:K]]

        a_hist[r_idx, sel] = 1.0
        target = pi_warm if r < W else pi_post
        q = np.maximum(0.0, q + target - a_hist[r_idx])

    x_bar = a_hist[eval_start:].mean(axis=0)
    # Effective own target over evaluated window (equals pi_post when eval_start >= W-1, or exact avg if earlier)
    targets_eval = np.array([pi_warm if (idx + 1) < W else pi_post for idx in range(eval_start, T_len)])
    own_target = targets_eval.mean(axis=0)
    own_sf = float(np.max(np.maximum(0.0, own_target - x_bar)))
    own_num = float(np.sum(np.maximum(0.0, own_target - x_bar)) / np.sum(own_target)) if np.sum(own_target) > 0 else 0.0
    nom_sf = float(np.max(np.maximum(0.0, pi_data - x_bar)))
    nom_num = float(np.sum(np.maximum(0.0, pi_data - x_bar)) / np.sum(pi_data))
    pos = own_target > 1e-12
    z = np.minimum(x_bar[pos] / own_target[pos], 1.0)
    jcap = float((np.sum(z) ** 2) / (np.sum(pos) * np.sum(z ** 2))) if np.sum(z ** 2) > 0 else 1.0

    # Starvation >20 rounds among true-opportunity clients in eval_start..T
    s_bar_true = true_mat[eval_start:].mean(axis=0)
    opp_mask = s_bar_true > 0
    starv20 = 0
    for i in np.flatnonzero(opp_mask):
        max_run, cur = 0, 0
        for v in a_hist[eval_start:, i]:
            if v == 0.0:
                cur += 1
                if cur > max_run:
                    max_run = cur
            else:
                cur = 0
        if max_run > 20:
            starv20 += 1

    return {
        "retention": float(np.sum(pi_post) / np.sum(pi_data)),
        "own_maxSF": own_sf,
        "own_NUM": own_num,
        "own_Jcap": jcap,
        "B_T": float(np.max(q)),
        "nominal_maxSF": nom_sf,
        "nominal_NUM": nom_num,
        "starv_gt20_opp": float(starv20 / max(int(np.sum(opp_mask)), 1)),
    }


def exp_2a_flash_robustness_and_diurnal(main_cohorts, ho_cohorts):
    print("Running Exp 2A: FLASH robustness & 24h diurnal profile...", flush=True)
    rt_cls = load_real_trace_cls()
    traces = rt_cls._load_trace_json(FLASH_JSON)
    parsed = {}
    for k in sorted(traces.keys(), key=rt_cls._stable_key):
        p = rt_cls._parse_device_trace(traces[k])
        if p is not None:
            parsed[k] = p
    keys_sorted = list(parsed.keys())

    # Recover exact data fractions omega_i from main_cohorts (verify max < 1.0)
    omega_by_seed = {}
    for sd in MAIN_SEEDS:
        pi_data, _ = main_cohorts[sd]
        assert pi_data.max() < 1.0, f"Clipped nominal target found on seed {sd}"
        omega = pi_data / float(K_STD)
        assert abs(omega.sum() - 1.0) < 1e-4, f"omega sum={omega.sum()}"
        omega_by_seed[sd] = omega / omega.sum()

    def trace_to_row(p_trace, round_sec: float, min_avail: float, horizon: int = 200) -> np.ndarray | None:
        ts, te, intervals = p_trace
        if te - ts < horizon * round_sec:
            return None
        row = np.zeros(horizon, dtype=int)
        idx = 0
        for r_idx in range(horizon):
            ws = ts + r_idx * round_sec
            we = ws + round_sec
            while idx < len(intervals) and intervals[idx][1] <= ws:
                idx += 1
            avail = 0.0
            j = idx
            while j < len(intervals) and intervals[j][0] < we:
                ov = min(we, intervals[j][1]) - max(ws, intervals[j][0])
                if ov > 0:
                    avail += ov
                    if avail >= min_avail:
                        row[r_idx] = 1
                        break
                j += 1
        return row

    configs = [
        ("round_seconds", 600.0, 6, 200.0),
        ("round_seconds", 1200.0, 6, 200.0),
        ("round_seconds", 2400.0, 6, 200.0),
        ("budget_K", 1200.0, 3, 200.0),
        ("budget_K", 1200.0, 6, 200.0),
        ("budget_K", 1200.0, 10, 200.0),
        ("min_available_seconds", 1200.0, 6, 100.0),
        ("min_available_seconds", 1200.0, 6, 200.0),
        ("min_available_seconds", 1200.0, 6, 400.0),
    ]
    rows = []
    for axis, rs, K_val, min_av in configs:
        cands = []
        for k in keys_sorted:
            r = trace_to_row(parsed[k], rs, min_av, 200)
            if r is not None:
                cands.append(r)
        assert len(cands) >= N_STD, f"Only {len(cands)} valid devices for rs={rs}, min_av={min_av}"
        for sd in MAIN_SEEDS:
            rng = np.random.default_rng(int(sd) + 2)
            sel_idx = rng.choice(len(cands), size=N_STD, replace=False)
            mat = np.asarray([cands[i] for i in sel_idx], dtype=int).T  # shape (T, N)
            pi_nom = np.minimum(1.0, float(K_val) * omega_by_seed[sd])
            s_post = mat[W_STD:].mean(axis=0)
            rho_hat_w = markov_plugin_rho(mat[:W_STD])
            overload_frac = float(np.mean(pi_nom > s_post + 1e-9))
            cap_bind_frac = float(np.mean(pi_nom > BETA_STD * rho_hat_w + 1e-6))
            pi_cal = calibrate_targets(pi_nom, rho_hat_w, K_val, BETA_STD, DELTA_STD)
            retention = float(np.sum(pi_cal) / np.sum(pi_nom))
            rows.append({
                "sweep_axis": axis,
                "round_seconds": rs,
                "K": K_val,
                "min_available_seconds": min_av,
                "n_valid_devices": len(cands),
                "seed": sd,
                "mean_active_clients": float(mat.sum(axis=1).mean()),
                "overload_fraction": overload_frac,
                "cap_binding_fraction": cap_bind_frac,
                "retention": retention,
            })
    df_rob = pd.DataFrame(rows)
    sum_rob = summarize_records(
        df_rob,
        ["sweep_axis", "round_seconds", "K", "min_available_seconds", "n_valid_devices"],
        ["mean_active_clients", "overload_fraction", "cap_binding_fraction", "retention"],
    )
    sum_rob.to_csv(OUT_DATA / "phase2_flash_robustness.csv", index=False)

    # 24h diurnal profile across all 20 recorded cohorts (72 rounds = 24h, 3 rounds per hour bin)
    all_mats = [m for _, m in main_cohorts.values()] + [m for _, m in ho_cohorts.values()]
    diurnal_rows = []
    for hr in range(24):
        idx = [t for t in range(T_STD) if (t // 3) % 24 == hr]
        per_seed = [float(m[idx].sum(axis=1).mean()) for m in all_mats]
        m_val, h_val = mean_ci(per_seed)
        diurnal_rows.append({"hour_bin": hr, "n_cohorts": len(all_mats), "active_mean": m_val, "active_ci95": h_val})
    warm_means = [float(m[:W_STD].sum(axis=1).mean()) for m in all_mats]
    post_means = [float(m[W_STD:].sum(axis=1).mean()) for m in all_mats]
    wm, wh = mean_ci(warm_means)
    pm, ph = mean_ci(post_means)
    diurnal_rows.append({"hour_bin": -1, "n_cohorts": len(all_mats), "active_mean": wm, "active_ci95": wh})  # warmup <=40
    diurnal_rows.append({"hour_bin": -2, "n_cohorts": len(all_mats), "active_mean": pm, "active_ci95": ph})  # post 41..200
    pd.DataFrame(diurnal_rows).to_csv(OUT_DATA / "phase2_flash_diurnal.csv", index=False)
    print("  Saved phase2_flash_robustness.csv and phase2_flash_diurnal.csv", flush=True)


def exp_2b_partial_observability(main_cohorts, ho_cohorts):
    print("Running Exp 2B: Partial observability on FLASH (20 seeds)...", flush=True)
    seed_rows = []
    for batch, cohorts in [("main", main_cohorts), ("heldout", ho_cohorts)]:
        for sd, (pi_data, true_mat) in cohorts.items():
            rho_ref = true_mat[W_STD:].mean(axis=0)
            # (i) Check-in drop probability q (keep q=1.0 exact baseline as anchor)
            for q in (1.0, 0.9, 0.7, 0.5):
                if q == 1.0:
                    obs_mat = true_mat.copy()
                else:
                    obs_rng = np.random.default_rng(int(sd) * 1000 + int(round(q * 100)))
                    mask = (obs_rng.random(true_mat.shape) < q).astype(int)
                    obs_mat = true_mat * mask
                rho_obs = markov_plugin_rho(obs_mat[:W_STD])
                # Standard plug-in on A_t^obs
                pi_cal = calibrate_targets(pi_data, rho_obs, K_STD, BETA_STD, DELTA_STD)
                ep = run_trace_v0(obs_mat, sd, pi_data, pi_cal, W_STD, K_STD, pi_data=pi_data, true_mat=true_mat)
                seed_rows.append({
                    "batch": batch, "mode": "checkin_drop_plugin", "param": q, "seed": sd,
                    "rho_mae_vs_post": float(np.mean(np.abs(rho_obs - rho_ref))), **ep,
                })
                # Known-q debiased cap on A_t^obs
                if q < 1.0:
                    rho_deb = np.minimum(1.0, rho_obs / q)
                    pi_deb = calibrate_targets(pi_data, rho_deb, K_STD, BETA_STD, DELTA_STD)
                    ep_d = run_trace_v0(obs_mat, sd, pi_data, pi_deb, W_STD, K_STD, pi_data=pi_data, true_mat=true_mat)
                    seed_rows.append({
                        "batch": batch, "mode": "checkin_drop_debiased", "param": q, "seed": sd,
                        "rho_mae_vs_post": float(np.mean(np.abs(rho_deb - rho_ref))), **ep_d,
                    })

            # (ii) Coarse periodic reporting every m rounds (estimation only; selection sees full A_t)
            for m in (1, 2, 4):
                sub_mat = true_mat[:W_STD:m]
                rho_coarse = markov_plugin_rho(sub_mat)
                pi_coarse = calibrate_targets(pi_data, rho_coarse, K_STD, BETA_STD, DELTA_STD)
                ep_c = run_trace_v0(true_mat, sd, pi_data, pi_coarse, W_STD, K_STD, pi_data=pi_data, true_mat=true_mat)
                seed_rows.append({
                    "batch": batch, "mode": "coarse_reporting_m", "param": float(m), "seed": sd,
                    "rho_mae_vs_post": float(np.mean(np.abs(rho_coarse - rho_ref))), **ep_c,
                })

    df = pd.DataFrame(seed_rows)
    metrics = ["rho_mae_vs_post", "retention", "own_NUM", "own_maxSF", "B_T", "nominal_NUM"]
    sum_df = summarize_records(df, ["batch", "mode", "param"], metrics)
    sum_df.to_csv(OUT_DATA / "phase2_partial_obs.csv", index=False)
    print("  Saved phase2_partial_obs.csv", flush=True)


def exp_2c_sensitivity_queue_baselines(main_cohorts, ho_cohorts):
    print("Running Exp 2C: Sensitivity, queue handling, and calibration baselines (20 seeds)...", flush=True)
    sens_rows, q_rows, base_rows = [], [], []
    W_COMMON = 144  # Common post-warmup comparison window [145..200] across W in {20,40,72,144}

    for batch, cohorts in [("main", main_cohorts), ("heldout", ho_cohorts)]:
        for sd, (pi_data, mat) in cohorts.items():
            # 1D sweeps around beta=0.9, delta=0.05, W=40
            for beta in (0.7, 0.8, 0.9, 1.0):
                rho_hat = markov_plugin_rho(mat[:W_STD])
                pi_cal = calibrate_targets(pi_data, rho_hat, K_STD, beta, DELTA_STD)
                ep = run_trace_v0(mat, sd, pi_data, pi_cal, W_STD, K_STD, pi_data=pi_data)
                sens_rows.append({"batch": batch, "param_name": "beta", "param_val": beta, "window": "own", "seed": sd, **ep})
            for delta in (0.0, 0.05, 0.10):
                rho_hat = markov_plugin_rho(mat[:W_STD])
                pi_cal = calibrate_targets(pi_data, rho_hat, K_STD, BETA_STD, delta)
                ep = run_trace_v0(mat, sd, pi_data, pi_cal, W_STD, K_STD, pi_data=pi_data)
                sens_rows.append({"batch": batch, "param_name": "delta", "param_val": delta, "window": "own", "seed": sd, **ep})
            for W_val in (20, 40, 72, 144):
                rho_hat = markov_plugin_rho(mat[:W_val])
                pi_cal = calibrate_targets(pi_data, rho_hat, K_STD, BETA_STD, DELTA_STD)
                ep_own = run_trace_v0(mat, sd, pi_data, pi_cal, W_val, K_STD, pi_data=pi_data)
                ep_com = run_trace_v0(mat, sd, pi_data, pi_cal, W_val, K_STD, eval_start=W_COMMON, pi_data=pi_data)
                sens_rows.append({"batch": batch, "param_name": "W", "param_val": float(W_val), "window": "own", "seed": sd, **ep_own})
                sens_rows.append({"batch": batch, "param_name": "W", "param_val": float(W_val), "window": "common_145_200", "seed": sd, **ep_com})

            # Queue handling at W=40
            rho_hat = markov_plugin_rho(mat[:W_STD])
            pi_cal = calibrate_targets(pi_data, rho_hat, K_STD, BETA_STD, DELTA_STD)
            for qmode in ("retain", "reset", "rescale"):
                ep_q = run_trace_v0(mat, sd, pi_data, pi_cal, W_STD, K_STD, queue_mode=qmode, pi_data=pi_data)
                q_rows.append({"batch": batch, "queue_mode": qmode, "seed": sd, **ep_q})

            # Baselines at W=40
            ret = float(np.sum(pi_cal) / np.sum(pi_data))
            rho_occ = emp_occupancy_rho(mat[:W_STD])
            se_mkv = np.sqrt(np.clip(rho_hat * (1.0 - rho_hat) / W_STD, 0.0, 1.0))
            rho_lcb = np.clip(rho_hat - 1.0 * se_mkv, 0.0, 1.0)
            rho_oracle = mat[W_STD:].mean(axis=0)
            p10_cap = float(np.percentile(rho_hat, 10))
            min_cap = float(np.min(rho_hat))

            arms = {
                "Nominal": pi_data,
                "Uniform-Scale": ret * pi_data,
                "Uniform-Cap-Min": calibrate_targets(pi_data, np.full(N_STD, min_cap), K_STD, BETA_STD, DELTA_STD),
                "Uniform-Cap-P10": calibrate_targets(pi_data, np.full(N_STD, p10_cap), K_STD, BETA_STD, DELTA_STD),
                "FedAPQ-Markov": pi_cal,
                "FedAPQ-Occ": calibrate_targets(pi_data, rho_occ, K_STD, BETA_STD, DELTA_STD),
                "FedAPQ-LCB": calibrate_targets(pi_data, rho_lcb, K_STD, BETA_STD, DELTA_STD),
                "Hindsight-Oracle": calibrate_targets(pi_data, rho_oracle, K_STD, BETA_STD, DELTA_STD),
            }
            for bname, pi_post in arms.items():
                ep_b = run_trace_v0(mat, sd, pi_data, pi_post, W_STD, K_STD, pi_data=pi_data)
                base_rows.append({"batch": batch, "arm": bname, "seed": sd, **ep_b})

    mcols = ["retention", "own_maxSF", "own_NUM", "own_Jcap", "B_T", "nominal_maxSF", "nominal_NUM", "starv_gt20_opp"]
    summarize_records(pd.DataFrame(sens_rows), ["batch", "param_name", "param_val", "window"], mcols).to_csv(
        OUT_DATA / "phase2_sensitivity.csv", index=False
    )
    summarize_records(pd.DataFrame(q_rows), ["batch", "queue_mode"], mcols).to_csv(
        OUT_DATA / "phase2_queue_handling.csv", index=False
    )
    summarize_records(pd.DataFrame(base_rows), ["batch", "arm"], mcols).to_csv(
        OUT_DATA / "phase2_baselines.csv", index=False
    )
    print("  Saved phase2_sensitivity.csv, phase2_queue_handling.csv, phase2_baselines.csv", flush=True)


def exp_2d_existing_log_fairness():
    print("Running Exp 2D: Zero-cost starvation & worst-decile metrics from log/csv/...", flush=True)
    meta = pd.read_csv(EVIDENCE / "table3_4_per_seed.csv")
    # Recover nominal pi_data per (setting, seed) from dqueue (matches reproduce/analysis/revision_metrics.py)
    pi_data_map = {}
    for _, r in meta[meta["arm"] == "dqueue"].iterrows():
        csv_path = ROOT / str(r["source_csv"])
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing log CSV: {csv_path}")
        df_dq = pd.read_csv(csv_path).sort_values("round").reset_index(drop=True)
        pi_data_map[(r["setting"], int(r["seed"]))] = np.array(json.loads(df_dq.loc[0, "rho_star"]), dtype=float)

    seed_rows = []
    for _, r in meta.iterrows():
        csv_path = ROOT / str(r["source_csv"])
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing log CSV: {csv_path}")
        df = pd.read_csv(csv_path).sort_values("round").reset_index(drop=True)
        pi_data = pi_data_map[(r["setting"], int(r["seed"]))]
        N_c = len(pi_data)
        post = df[df["round"] > W_STD].reset_index(drop=True)
        H = len(post)
        a_mat = np.zeros((H, N_c), dtype=float)
        s_mat = np.zeros((H, N_c), dtype=float)
        pi_mat = np.zeros((H, N_c), dtype=float)
        for idx, row in post.iterrows():
            sel = json.loads(row["selected_ids"])
            act = json.loads(row["true_active_ids"])
            if sel:
                a_mat[idx, sel] = 1.0
            if act:
                s_mat[idx, act] = 1.0
            raw_rho = row.get("rho_star", None)
            if isinstance(raw_rho, str) and raw_rho.strip():
                pi_mat[idx] = np.array(json.loads(raw_rho), dtype=float)
            else:
                pi_mat[idx] = pi_data

        x_bar = a_mat.mean(axis=0)
        s_bar = s_mat.mean(axis=0)
        own_bar = pi_mat.mean(axis=0)
        zero_opp = float(np.mean(s_bar == 0))
        opp_idx = np.flatnonzero(s_bar > 0)

        starv20, starv40 = 0, 0
        for i in opp_idx:
            max_run, cur = 0, 0
            for v in a_mat[:, i]:
                if v == 0.0:
                    cur += 1
                    if cur > max_run:
                        max_run = cur
                else:
                    cur = 0
            if max_run > 20:
                starv20 += 1
            if max_run > 40:
                starv40 += 1

        # Worst-decile (10th percentile) service ratio among positive-target clients (all and opp>0)
        pos_own = own_bar > 1e-12
        pos_nom = pi_data > 1e-12
        z_own = np.minimum(x_bar[pos_own] / own_bar[pos_own], 1.0)
        z_nom = np.minimum(x_bar[pos_nom] / pi_data[pos_nom], 1.0)
        pos_own_opp = pos_own & (s_bar > 0)
        pos_nom_opp = pos_nom & (s_bar > 0)
        z_own_opp = np.minimum(x_bar[pos_own_opp] / own_bar[pos_own_opp], 1.0)
        z_nom_opp = np.minimum(x_bar[pos_nom_opp] / pi_data[pos_nom_opp], 1.0)

        seed_rows.append({
            "setting": r["setting"],
            "arm": r["arm"],
            "seed": int(r["seed"]),
            "zero_opp_frac": zero_opp,
            "starv_gt20_opp": starv20 / max(len(opp_idx), 1),
            "starv_gt40_opp": starv40 / max(len(opp_idx), 1),
            "p10_own_ratio_all": float(np.percentile(z_own, 10)),
            "p10_nom_ratio_all": float(np.percentile(z_nom, 10)),
            "p10_own_ratio_opp": float(np.percentile(z_own_opp, 10)),
            "p10_nom_ratio_opp": float(np.percentile(z_nom_opp, 10)),
        })

    df_out = pd.DataFrame(seed_rows)
    df_out.to_csv(OUT_DATA / "phase2_starvation_decile_per_seed.csv", index=False)
    mcols = ["zero_opp_frac", "starv_gt20_opp", "starv_gt40_opp", "p10_own_ratio_all", "p10_nom_ratio_all", "p10_own_ratio_opp", "p10_nom_ratio_opp"]
    summarize_records(df_out, ["setting", "arm"], mcols).to_csv(OUT_DATA / "phase2_starvation_decile.csv", index=False)
    print("  Saved phase2_starvation_decile.csv", flush=True)


def exp_2e_scalability():
    print("Running Exp 2E: Server wall-clock scalability benchmark...", flush=True)
    rows = []
    for N_val in (100, 500, 1000):
        K_val = max(1, N_val // 10)
        V_val = 0.1
        rng = np.random.default_rng(42 + N_val)
        n_rounds = 1000
        # Pre-generate active masks & cached finite losses to measure strictly server scheduling/calibration CPU time
        active_masks = rng.random((n_rounds, N_val)) < 0.5
        raw_losses = rng.lognormal(0.0, 0.5, size=N_val)
        has_loss = rng.random(N_val) < 0.85
        pi_data = rng.dirichlet(np.ones(N_val)) * K_val
        pi_data = np.minimum(1.0, pi_data)

        round_ms_runs = []
        cal_ms_runs = []
        for rep in range(5):
            q = np.zeros(N_val, dtype=float)
            n00 = np.zeros(N_val, dtype=float)
            n01 = np.zeros(N_val, dtype=float)
            n10 = np.zeros(N_val, dtype=float)
            n11 = np.zeros(N_val, dtype=float)
            prev_s = np.zeros(N_val, dtype=int)
            pi_cur = pi_data.copy()

            t0 = time.perf_counter()
            for t in range(n_rounds):
                s = active_masks[t].astype(int)
                if t > 0:
                    n00 += (prev_s == 0) & (s == 0)
                    n01 += (prev_s == 0) & (s == 1)
                    n10 += (prev_s == 1) & (s == 0)
                    n11 += (prev_s == 1) & (s == 1)
                prev_s = s

                if t + 1 == 40:
                    tc0 = time.perf_counter()
                    p01 = (n01 + 1.0) / (n00 + n01 + 2.0)
                    p10 = (n10 + 1.0) / (n10 + n11 + 2.0)
                    rho_hat = p01 / (p01 + p10)
                    pi_cur = calibrate_targets(pi_data, rho_hat, K_val, BETA_STD, DELTA_STD)
                    cal_ms_runs.append((time.perf_counter() - tc0) * 1000.0)

                act = np.flatnonzero(s)
                if len(act) > K_val:
                    # Median-imputed ascending average rank utility on active set (exact Section 4.3 logic)
                    act_has = has_loss[act]
                    if np.any(act_has):
                        med = float(np.median(raw_losses[act][act_has]))
                        vals = np.where(act_has, raw_losses[act], med)
                    else:
                        vals = np.zeros(len(act))
                    order_u = np.argsort(vals, kind="mergesort")
                    ranks = np.empty(len(act), dtype=float)
                    ranks[order_u] = np.arange(len(act), dtype=float) / float(len(act))
                    scores = q[act] + V_val * ranks
                    top_idx = np.argpartition(-scores, K_val - 1)[:K_val]
                    sel = act[top_idx]
                else:
                    sel = act
                q += pi_cur
                q[sel] -= 1.0
                np.maximum(q, 0.0, out=q)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            round_ms_runs.append(elapsed_ms / n_rounds)

        rm, rh = mean_ci(round_ms_runs)
        cm, ch = mean_ci(cal_ms_runs)
        rows.append({
            "N": N_val,
            "K": K_val,
            "n_repeats": 5,
            "n_rounds_per_repeat": n_rounds,
            "per_round_ms_mean": rm,
            "per_round_ms_ci95": rh,
            "round_W_cal_ms_mean": cm,
            "round_W_cal_ms_ci95": ch,
        })
    pd.DataFrame(rows).to_csv(OUT_DATA / "phase2_scalability.csv", index=False)
    print("  Saved phase2_scalability.csv", flush=True)


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    main_cohorts = load_flash_cohort_logs("main", MAIN_SEEDS)
    ho_cohorts = load_flash_cohort_logs("heldout", HO_SEEDS)
    exp_2a_flash_robustness_and_diurnal(main_cohorts, ho_cohorts)
    exp_2b_partial_observability(main_cohorts, ho_cohorts)
    exp_2c_sensitivity_queue_baselines(main_cohorts, ho_cohorts)
    exp_2d_existing_log_fairness()
    exp_2e_scalability()
    print("All Phase 2 simulation and audit CSVs complete.")


if __name__ == "__main__":
    main()
