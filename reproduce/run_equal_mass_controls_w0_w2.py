#!/usr/bin/env python3
"""Closed-loop equal-mass commitment controls across W0 (whole-window) and W2 (causal round-start).

Compare five target policies at round W=40
under identical V=0 Deficit-Queue scheduling, warm-up state, and tie-breaking:
  - N (Nominal):           pi^data
  - U (Uniform-Scale):     R * pi^data  (matched total mass)
  - K (Constant-Cap):      min(pi^data, c) with c chosen so sum_i min(pi^data_i, c) == sum_i pi_hat_i
  - P (Permuted-Cap):      alpha_P * min(pi^data_i, beta * rho_hat_{perm(i)}(W)) scaled/matched to sum_i pi_hat_i
  - C (Avail-Calibrated):  FedAPQ's availability-calibrated targets pi_hat

Verifies machine-precision reproduction of legacy N, U, C results on both W0 and W2,
and exports per-seed, summary, paired-difference, and symmetric cross-scoring CSVs.
"""
from __future__ import annotations

import calendar
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOG_CSV = ROOT / "log" / "csv"
FLASH_JSON = ROOT / "FLASH-main" / "data" / "state_traces.json"
OUT_DATA = HERE / "results"
R2_AUDIT = OUT_DATA / "audits"

DEV_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
HELD_SEEDS = list(range(10, 20))
T, W, N, K_BUDGET, LENGTH = 200, 40, 100, 6, 1200
DUR_DEFAULT = 200
BETA, DELTA = 0.9, 0.05


def parse_device_trace(entry):
    if not isinstance(entry, dict):
        return None
    messages = entry.get("messages")
    if not isinstance(messages, str):
        return None
    fmt = "%Y-%m-%d %H:%M:%S"
    locked = wifi = charged = False
    ready_start = trace_start = trace_end = None
    ready_intervals = []
    for raw_line in messages.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            return None
        ts_text, state_text = parts
        try:
            ts = calendar.timegm(datetime.strptime(ts_text.strip(), fmt).timetuple())
        except ValueError:
            return None
        state = state_text.strip().lower()
        if trace_start is None:
            trace_start = ts
        trace_end = ts
        if state == "battery_charged_on":
            charged = True
        elif state == "battery_charged_off":
            charged = False
        elif state == "wifi":
            wifi = True
        elif state in {"unknown", "4g", "3g", "2g", "5g"}:
            wifi = False
        elif state == "screen_lock":
            locked = True
        elif state == "screen_unlock":
            locked = False
        elif state in {"screen_on", "screen_off"}:
            pass
        elif state.endswith("%"):
            try:
                float(state[:-1])
            except ValueError:
                return None
        else:
            return None
        is_ready = locked and wifi and charged
        if is_ready and ready_start is None:
            ready_start = ts
        elif ready_start is not None and not is_ready:
            if ts > ready_start:
                ready_intervals.append((ready_start, ts))
            ready_start = None
    if ready_start is not None and trace_end is not None and trace_end > ready_start:
        ready_intervals.append((ready_start, trace_end))
    if trace_start is None or trace_end is None or trace_end <= trace_start or not ready_intervals:
        return None
    return trace_start, trace_end, ready_intervals


def compute_windows(start, spans, count=T, d=DUR_DEFAULT):
    merged = []
    for left, right in sorted(spans):
        if right <= left:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    edges = start + LENGTH * np.arange(count)
    total = np.zeros(count, dtype=np.int64)
    continuous = np.zeros_like(total)
    for left, right in merged:
        total += np.maximum(0, np.minimum(edges + LENGTH, right) - np.maximum(edges, left))
        hit = (edges >= left) & (edges < right)
        continuous[hit] = right - edges[hit]
    return np.stack([total >= 200, continuous > 0, continuous >= d])


def load_flash_pool():
    records = json.loads(FLASH_JSON.read_text("utf-8-sig"))
    rows = []
    for key in sorted(records, key=lambda k: (0, int(k)) if k.isdigit() else (1, k)):
        parsed = parse_device_trace(records[key])
        if parsed is None:
            continue
        first, last, spans = parsed
        if last - first < T * LENGTH:
            continue
        rows.append(compute_windows(first, spans))
    assert len(rows) == 613, f"Expected 613 valid FLASH devices, got {len(rows)}"
    return np.stack(rows, axis=-1)  # shape (3, T, 613)


def estimate_rho_markov(ready_warm: np.ndarray) -> np.ndarray:
    s = ready_warm.astype(int)  # shape (W, N)
    n00 = np.sum((s[:-1] == 0) & (s[1:] == 0), axis=0)
    n01 = np.sum((s[:-1] == 0) & (s[1:] == 1), axis=0)
    n10 = np.sum((s[:-1] == 1) & (s[1:] == 0), axis=0)
    n11 = np.sum((s[:-1] == 1) & (s[1:] == 1), axis=0)
    p01 = (n01 + 1.0) / (n00 + n01 + 2.0)
    p10 = (n10 + 1.0) / (n10 + n11 + 2.0)
    return p01 / (p01 + p10)


def calibrate_avail(pi_data: np.ndarray, rho_hat: np.ndarray) -> np.ndarray:
    pi_star = np.minimum(pi_data, BETA * rho_hat)
    z_sum = float(np.sum(pi_star))
    alpha = 1.0 if z_sum == 0.0 else min(1.0, K_BUDGET * (1.0 - DELTA) / z_sum)
    return alpha * pi_star


def solve_constant_cap(pi_data: np.ndarray, target_mass: float) -> tuple[np.ndarray, float]:
    """Find unique c in [0, max(pi_data)] such that sum_i min(pi_data_i, c) == target_mass."""
    total_nom = float(np.sum(pi_data))
    if target_mass >= total_nom - 1e-15:
        return pi_data.copy(), float(np.max(pi_data))
    if target_mass <= 0.0:
        return np.zeros_like(pi_data), 0.0
    lo, hi = 0.0, float(np.max(pi_data))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.minimum(pi_data, mid))) < target_mass:
            lo = mid
        else:
            hi = mid
    c_star = 0.5 * (lo + hi)
    pi_const = np.minimum(pi_data, c_star)
    assert abs(float(np.sum(pi_const)) - target_mass) < 1e-12
    return pi_const, c_star


def solve_permuted_cap(pi_data: np.ndarray, rho_hat: np.ndarray, target_mass: float, seed: int) -> np.ndarray:
    """Break client-to-availability pairing by permuting rho_hat across clients, then match total mass
    while respecting <= pi_data_i via water-level/cap scaling min(pi_data_i, s * beta * rho_perm_i)."""
    rng = np.random.default_rng(990_000 + int(seed))
    rho_perm = rho_hat[rng.permutation(len(rho_hat))]
    caps = np.maximum(BETA * rho_perm, 1e-12)
    # Solve for scale s >= 0 such that sum_i min(pi_data_i, s * caps_i) == target_mass
    lo, hi = 0.0, float(np.max(pi_data / caps)) + 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.minimum(pi_data, mid * caps))) < target_mass:
            lo = mid
        else:
            hi = mid
    s_star = 0.5 * (lo + hi)
    pi_perm = np.minimum(pi_data, s_star * caps)
    assert abs(float(np.sum(pi_perm)) - target_mass) < 1e-12
    return pi_perm


def run_v0_path(seed: int, pi_warm: np.ndarray, pi_post: np.ndarray, ready: np.ndarray, success: np.ndarray):
    q = np.zeros(N, dtype=float)
    I = np.zeros((T, N), dtype=bool)
    F = np.zeros((T, N), dtype=bool)
    Q_hist = np.zeros((T, N), dtype=float)
    for idx in range(T):
        r = idx + 1
        active = np.flatnonzero(ready[idx])
        if len(active) <= K_BUDGET:
            inv = active.copy()
        else:
            scores = q[active]
            tie_rng = np.random.default_rng((int(seed) * 1_000_003 + int(r)) % (2 ** 63))
            tie_priority = tie_rng.permutation(len(active))
            order = np.lexsort((tie_priority, -scores))
            inv = np.sort(active[order[:K_BUDGET]].astype(int))
        I[idx, inv] = True
        F[idx, inv] = success[idx, inv]
        target = pi_warm if r < W else pi_post
        q = np.maximum(0.0, q + target - F[idx].astype(float))
        Q_hist[idx] = q
    return I, F, Q_hist


def replay_terminal_B(pi_warm: np.ndarray, pi_eval: np.ndarray, F: np.ndarray) -> float:
    q = np.zeros(N, dtype=float)
    for idx in range(T):
        r = idx + 1
        target = pi_warm if r < W else pi_eval
        q = np.maximum(0.0, q + target - F[idx].astype(float))
    return float(np.max(q))


def max_gap(row: np.ndarray) -> int:
    return int((np.diff(np.r_[-1, np.flatnonzero(row), len(row)]) - 1).max())


def score_metrics(target: np.ndarray, F: np.ndarray) -> dict[str, float]:
    rates = F[W:].mean(axis=0)
    gap = np.maximum(0.0, target - rates)
    pos = target > 1e-12
    z = np.minimum(1.0, rates[pos] / target[pos])
    jcap = float((z.sum() ** 2) / (len(z) * np.sum(z * z))) if len(z) > 0 and np.sum(z * z) > 0 else np.nan
    return {
        "NUM": float(gap.sum() / target.sum()) if target.sum() > 0 else np.nan,
        "maxSF": float(gap.max()),
        "Jcap": jcap,
    }


def compute_full_endpoints(pi_data: np.ndarray, pi_own: np.ndarray, ready: np.ndarray, I: np.ndarray, F: np.ndarray, Q_hist: np.ndarray) -> dict[str, float]:
    own_sc = score_metrics(pi_own, F)
    nom_sc = score_metrics(pi_data, F)
    inv_post = I[W:].sum(axis=1)
    ret_post = F[W:].sum(axis=1)

    a_post = ready[W:]
    f_post = F[W:]
    rates = f_post.mean(axis=0)
    opps = a_post.sum(axis=0)
    ok = opps > 0
    pos_own = pi_own > 1e-12
    pos_nom = pi_data > 1e-12

    own_ratio_all = np.zeros(N, dtype=float)
    own_ratio_all[pos_own] = np.minimum(1.0, rates[pos_own] / pi_own[pos_own])
    nom_ratio_all = np.zeros(N, dtype=float)
    nom_ratio_all[pos_nom] = np.minimum(1.0, rates[pos_nom] / pi_data[pos_nom])

    el_gaps_opp = [max_gap(f_post[:, c]) for c in np.flatnonzero(ok)]
    ac_gaps_opp = [max_gap(f_post[a_post[:, c], c]) for c in np.flatnonzero(ok)]
    el_gaps_all = [max_gap(f_post[:, c]) for c in range(N)]

    return {
        "retention": float(pi_own.sum() / pi_data.sum()),
        "own_NUM": own_sc["NUM"],
        "own_maxSF": own_sc["maxSF"],
        "own_Jcap": own_sc["Jcap"],
        "nominal_NUM": nom_sc["NUM"],
        "nominal_maxSF": nom_sc["maxSF"],
        "nominal_Jcap": nom_sc["Jcap"],
        "B_T": float(Q_hist[-1].max()),
        "invites": float(inv_post.mean()),
        "completions": float(ret_post.mean()),
        "completion_rate": float(ret_post.sum() / inv_post.sum()) if inv_post.sum() > 0 else np.nan,
        "zero_opp": float((~ok).mean()),
        "coverage40_opp": float((opps[ok] > 40).mean()) if np.any(ok) else 0.0,
        "coverage40_all": float((opps > 40).mean()),
        "active_gap_gt40_opp": float(np.mean([g > 40 for g in ac_gaps_opp])) if ac_gaps_opp else 0.0,
        "elapsed_gap_gt40_opp": float(np.mean([g > 40 for g in el_gaps_opp])) if el_gaps_opp else 0.0,
        "elapsed_gap_gt40_all": float(np.mean([g > 40 for g in el_gaps_all])),
        "p10_own_opp": float(pd.Series(own_ratio_all[ok & pos_own]).quantile(0.10)) if np.any(ok & pos_own) else np.nan,
        "p10_nom_opp": float(pd.Series(nom_ratio_all[ok & pos_nom]).quantile(0.10)) if np.any(ok & pos_nom) else np.nan,
        "p10_own_all": float(pd.Series(own_ratio_all[pos_own]).quantile(0.10)) if np.any(pos_own) else np.nan,
        "p10_nom_all": float(pd.Series(nom_ratio_all[pos_nom]).quantile(0.10)) if np.any(pos_nom) else np.nan,
    }


def exact_signflip_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    obs = abs(float(np.mean(d)))
    if n <= 20:
        # Exact enumeration over all 2^n sign assignments
        bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1)
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = np.abs((signs @ d) / n)
        return float(np.mean(perm_means >= obs - 1e-12))
    return float(stats.ttest_1samp(d, 0.0).pvalue)


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    pool_masks = load_flash_pool()  # (3, T, 613): [W0_legacy, at_start, continuous_200]
    legacy_w0 = pd.read_csv(OUT_DATA / "equal_commitment_flash_per_seed.csv")
    legacy_sim = pd.read_csv(R2_AUDIT / "sim.csv")

    per_seed_rows = []
    cross_rows = []

    for batch_name, seeds, csv_tag in [("main", DEV_SEEDS, "rp"), ("heldout", HELD_SEEDS, "rc_ho")]:
        r2_batch = "dev" if batch_name == "main" else "held"
        for sd in seeds:
            ids = np.random.default_rng(sd + 2).choice(np.arange(613), size=N, replace=False)
            masks_sd = pool_masks[:, :, ids]  # (3, T, N)
            src_df = pd.read_csv(LOG_CSV / f"fedavg_deficit-queue_{csv_tag}_Cifar10_SimpleCNN_K6_real-trace_seed{sd}.csv").sort_values("round").reset_index(drop=True)
            pi_data = np.array(json.loads(src_df.loc[0, "rho_star"]), dtype=float)
            # Verify exact W0 active set match
            for t_i, val in enumerate(src_df["true_active_ids"]):
                np.testing.assert_array_equal(np.sort(json.loads(val)), np.flatnonzero(masks_sd[0, t_i]))

            for env in ("W0", "W2"):
                ready = masks_sd[0] if env == "W0" else masks_sd[1]
                success = masks_sd[0] if env == "W0" else masks_sd[2]

                rho_hat = estimate_rho_markov(ready[:W])
                pi_cal = calibrate_avail(pi_data, rho_hat)
                target_mass = float(np.sum(pi_cal))
                ret = target_mass / float(np.sum(pi_data))
                pi_unif = ret * pi_data
                pi_const, c_cap = solve_constant_cap(pi_data, target_mass)
                pi_perm = solve_permuted_cap(pi_data, rho_hat, target_mass, sd)

                targets_map = {
                    "N": pi_data,
                    "U": pi_unif,
                    "K": pi_const,
                    "P": pi_perm,
                    "C": pi_cal,
                }
                paths_F = {}
                for arm_code, pi_post in targets_map.items():
                    I, F, Q_hist = run_v0_path(sd, pi_data, pi_post, ready, success)
                    paths_F[arm_code] = F
                    ep = compute_full_endpoints(pi_data, pi_post, ready, I, F, Q_hist)
                    ep["const_cap_c"] = c_cap if arm_code == "K" else np.nan

                    # Verify machine-precision agreement against legacy N, U, C
                    if arm_code in ("N", "U", "C"):
                        leg_row = legacy_sim[
                            (legacy_sim["seed"] == sd)
                            & (legacy_sim["environment"] == env)
                            & (legacy_sim["duration"] == 200)
                            & (legacy_sim["arm"] == arm_code)
                        ].iloc[0]
                        for k_chk in ("retention", "own_NUM", "own_maxSF", "nominal_NUM", "B_T"):
                            np.testing.assert_allclose(ep[k_chk], leg_row[k_chk], atol=1e-9, rtol=0)
                        if env == "W0":
                            name_map = {"N": "Nominal", "U": "Uniform-Scale", "C": "Avail-Calibrated"}
                            w0_row = legacy_w0[(legacy_w0["seed"] == sd) & (legacy_w0["arm"] == name_map[arm_code])].iloc[0]
                            for k_chk in ("retention", "own_NUM", "own_maxSF", "nominal_NUM", "B_T"):
                                np.testing.assert_allclose(ep[k_chk], w0_row[k_chk], atol=1e-9, rtol=0)

                    per_seed_rows.append({
                        "environment": env,
                        "batch": batch_name,
                        "r2_batch": r2_batch,
                        "seed": sd,
                        "arm": arm_code,
                        **ep,
                    })

                # Symmetric cross-scoring across all (path, target) pairs
                for path_code, F_mat in paths_F.items():
                    for tgt_code, tgt_vec in targets_map.items():
                        sc = score_metrics(tgt_vec, F_mat)
                        cross_rows.append({
                            "environment": env,
                            "batch": batch_name,
                            "seed": sd,
                            "path": path_code,
                            "target": tgt_code,
                            "NUM": sc["NUM"],
                            "maxSF": sc["maxSF"],
                            "Jcap": sc["Jcap"],
                            "B_T": replay_terminal_B(pi_data, tgt_vec, F_mat),
                        })

    df_seed = pd.DataFrame(per_seed_rows)
    df_cross = pd.DataFrame(cross_rows)
    df_seed.to_csv(OUT_DATA / "equal_commitment_w0_w2_per_seed.csv", index=False)
    df_cross.to_csv(OUT_DATA / "equal_commitment_w0_w2_cross.csv", index=False)

    # Keep the original three-arm inputs separate from these five-arm summaries.
    metric_cols = [
        "retention", "own_NUM", "own_maxSF", "own_Jcap", "nominal_NUM", "nominal_maxSF",
        "B_T", "invites", "completions", "completion_rate", "zero_opp", "coverage40_opp",
        "active_gap_gt40_opp", "elapsed_gap_gt40_opp", "elapsed_gap_gt40_all",
        "p10_own_opp", "p10_nom_opp", "p10_own_all", "p10_nom_all",
    ]
    summary_rows = []
    for env in ("W0", "W2"):
        for scope_name, sub_df in [
            ("main", df_seed[(df_seed["environment"] == env) & (df_seed["batch"] == "main")]),
            ("heldout", df_seed[(df_seed["environment"] == env) & (df_seed["batch"] == "heldout")]),
            ("pooled20", df_seed[df_seed["environment"] == env]),
        ]:
            for arm_code in ("N", "U", "K", "P", "C"):
                sub_arm = sub_df[sub_df["arm"] == arm_code]
                n = len(sub_arm)
                row = {"environment": env, "scope": scope_name, "arm": arm_code, "n_seeds": n}
                for mc in metric_cols:
                    vals = sub_arm[mc].to_numpy(dtype=float)
                    m = float(np.mean(vals))
                    sd_val = float(np.std(vals, ddof=1))
                    hw = float(stats.t.ppf(0.975, n - 1) * sd_val / np.sqrt(n))
                    row[f"{mc}_mean"] = m
                    row[f"{mc}_sd"] = sd_val
                    row[f"{mc}_ci95"] = hw
                summary_rows.append(row)
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DATA / "equal_commitment_w0_w2_summary.csv", index=False)

    # Paired comparisons: C vs U, C vs K (Constant-Cap), C vs P (Permuted-Cap), K vs U
    paired_rows = []
    for env in ("W0", "W2"):
        for scope_name, sub_df in [
            ("main", df_seed[(df_seed["environment"] == env) & (df_seed["batch"] == "main")]),
            ("heldout", df_seed[(df_seed["environment"] == env) & (df_seed["batch"] == "heldout")]),
            ("pooled20", df_seed[df_seed["environment"] == env]),
        ]:
            for a1, a2 in [("C", "U"), ("C", "K"), ("C", "P"), ("K", "U")]:
                s1 = sub_df[sub_df["arm"] == a1].sort_values("seed").reset_index(drop=True)
                s2 = sub_df[sub_df["arm"] == a2].sort_values("seed").reset_index(drop=True)
                np.testing.assert_array_equal(s1["seed"].values, s2["seed"].values)
                n = len(s1)
                for mc in ("own_NUM", "B_T", "own_maxSF", "nominal_NUM", "completions", "p10_own_opp", "p10_nom_opp"):
                    diffs = s1[mc].to_numpy(dtype=float) - s2[mc].to_numpy(dtype=float)
                    m = float(np.mean(diffs))
                    hw = float(stats.t.ppf(0.975, n - 1) * np.std(diffs, ddof=1) / np.sqrt(n))
                    p_t = float(stats.ttest_1samp(diffs, 0.0).pvalue) if np.std(diffs, ddof=1) > 0 else 1.0
                    p_sf = exact_signflip_p(diffs) if np.max(np.abs(diffs)) > 0 else 1.0
                    paired_rows.append({
                        "environment": env,
                        "scope": scope_name,
                        "contrast": f"{a1}_minus_{a2}",
                        "metric": mc,
                        "n": n,
                        "mean_diff": m,
                        "ci95_lo": m - hw,
                        "ci95_hi": m + hw,
                        "neg_count": int(np.sum(diffs < -1e-12)),
                        "pos_count": int(np.sum(diffs > 1e-12)),
                        "p_ttest": p_t,
                        "p_signflip": p_sf,
                    })

            # Cross-path paired diffs: C_path minus U_path under fixed U, fixed K, fixed C
            sub_cr = df_cross if scope_name == "pooled20" else df_cross[df_cross["batch"] == scope_name]
            sub_cr = sub_cr[sub_cr["environment"] == env]
            for fixed_tgt in ("U", "K", "C"):
                c_p = sub_cr[(sub_cr["target"] == fixed_tgt) & (sub_cr["path"] == "C")].sort_values("seed")
                u_p = sub_cr[(sub_cr["target"] == fixed_tgt) & (sub_cr["path"] == "U")].sort_values("seed")
                diffs = c_p["NUM"].to_numpy(dtype=float) - u_p["NUM"].to_numpy(dtype=float)
                n = len(diffs)
                m = float(np.mean(diffs))
                hw = float(stats.t.ppf(0.975, n - 1) * np.std(diffs, ddof=1) / np.sqrt(n))
                paired_rows.append({
                    "environment": env,
                    "scope": scope_name,
                    "contrast": f"pathC_minus_pathU_at_target{fixed_tgt}",
                    "metric": "NUM",
                    "n": n,
                    "mean_diff": m,
                    "ci95_lo": m - hw,
                    "ci95_hi": m + hw,
                    "neg_count": int(np.sum(diffs < -1e-12)),
                    "pos_count": int(np.sum(diffs > 1e-12)),
                    "p_ttest": float(stats.ttest_1samp(diffs, 0.0).pvalue),
                    "p_signflip": exact_signflip_p(diffs),
                })

    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(OUT_DATA / "equal_commitment_w0_w2_paired.csv", index=False)
    print("W0 and W2 controls matched the reference arms. Saved four result files.")


if __name__ == "__main__":
    main()
