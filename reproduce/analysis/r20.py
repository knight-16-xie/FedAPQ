"""Reduce 200-round training logs into matched-seed results and queue paths."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import revision_metrics as rm

DATA_DIR = Path(__file__).resolve().parents[1] / "results"
DEV_SEEDS = [42, *range(1, 10)]
HELD_SEEDS = list(range(10, 20))
WARMUP = 40
EPS = 1e-12


def exact_signflip_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return float("nan")
    obs = abs(float(d.mean()))
    if obs == 0.0:
        return 1.0
    signs = np.asarray(list(product((-1.0, 1.0), repeat=n)), dtype=float)  # (2^n, n)
    perm_means = np.abs((signs @ d) / n)
    return float(np.mean(perm_means >= obs - 1e-15))


def max_zero_run(binary_seq: np.ndarray) -> int:
    """Longest consecutive run of 0s in a 0/1 sequence."""
    longest = 0
    cur = 0
    for v in binary_seq:
        if v == 0:
            cur += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    return longest


def starvation_metrics_for_seed(rows: list[dict], num_clients: int, rho_own: np.ndarray, rho_data: np.ndarray, warmup: int = WARMUP) -> dict:
    post = [r for r in rows if int(r["round"]) > warmup]
    H = len(post)
    act = np.zeros((H, num_clients), dtype=int)
    sel = np.zeros((H, num_clients), dtype=int)
    for t, r in enumerate(post):
        act[t, json.loads(r["true_active_ids"])] = 1
        sel[t, json.loads(r["selected_ids"])] = 1

    opp_counts = act.sum(axis=0)
    zero_opp_mask = opp_counts == 0
    opp_mask = opp_counts > 0

    # Compute elapsed and active gaps for both client populations.
    cal_runs = np.array([max_zero_run(sel[:, i]) for i in range(num_clients)])
    act_runs = []
    for i in range(num_clients):
        if opp_mask[i]:
            sub_sel = sel[act[:, i] == 1, i]
            act_runs.append(max_zero_run(sub_sel))
        else:
            act_runs.append(0)
    act_runs = np.asarray(act_runs)

    xbar = sel.mean(axis=0)
    ratio_own = np.where(rho_own > EPS, xbar / np.maximum(rho_own, EPS), 1.0)
    ratio_nom = np.where(rho_data > EPS, xbar / np.maximum(rho_data, EPS), 1.0)

    # Opportunity-bearing positive-target clients
    valid_own_opp = opp_mask & (rho_own > EPS)
    valid_nom_opp = opp_mask & (rho_data > EPS)
    valid_own_all = rho_own > EPS
    valid_nom_all = rho_data > EPS

    return {
        "zero_opp_frac": float(zero_opp_mask.mean()),
        "coverage_gt40_opp": float((opp_counts[opp_mask] > 40).mean()) if opp_mask.any() else 0.0,
        "elapsed_gt40_opp": float((cal_runs[opp_mask] > 40).mean()) if opp_mask.any() else 0.0,
        "elapsed_gt40_all": float((cal_runs > 40).mean()),
        "active_gt40_opp": float((act_runs[opp_mask] > 40).mean()) if opp_mask.any() else 0.0,
        "p10_own_opp": float(np.percentile(ratio_own[valid_own_opp], 10)) if valid_own_opp.any() else float("nan"),
        "p10_nom_opp": float(np.percentile(ratio_nom[valid_nom_opp], 10)) if valid_nom_opp.any() else float("nan"),
        "p10_own_all": float(np.percentile(ratio_own[valid_own_all], 10)) if valid_own_all.any() else float("nan"),
        "p10_nom_all": float(np.percentile(ratio_nom[valid_nom_all], 10)) if valid_nom_all.any() else float("nan"),
    }


SUITES = {
    "flash_dev": {
        "num_clients": 100,
        "K": 6,
        "seeds": DEV_SEEDS,
        "tta": [0.40, 0.45],
        "donor": "fa_dq_nom",
        "arms": {
            "fa_rand": ("FedAvg", "Random-K", "None", "fedavg_random-k_rp_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_f3ast": ("FedAvg", "F3AST", "None", "fedavg_f3ast_rp_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_dq_nom": ("FedAvg", "Deficit-Queue (V=0)", "Uncal.", "fedavg_deficit-queue_rp_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_dq_cal": ("FedAvg", "Deficit-Queue (V=0)", "+ Cal", "fedavg_dpp_r20_rt_dq_cal_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_dpp_nom": ("FedAvg", "DPP (V=0.1)", "Uncal.", "fedavg_dpp_r20_rt_dpp_nom_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_apq_cal": ("FedAvg", "DPP (V=0.1)", "+ Cal (FedAPQ)", "fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_cs_nom": ("FedAvg", "CS-UCB-Q", "Uncal.", "fedavg_cs-ucb-q_rp_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_cs_cal": ("FedAvg", "CS-UCB-Q", "+ Cal", "fedavg_cs-ucb-q_rc_proj_Cifar10_SimpleCNN_K6_real-trace"),
            "wm_rand": ("Weighted-MIFA", "Random-K", "None", "weighted_mifa_fedavg_random-k_r20_wm_rand_Cifar10_SimpleCNN_K6_real-trace"),
            "wm_dpp_nom": ("Weighted-MIFA", "DPP (V=0.1)", "Uncal.", "weighted_mifa_fedavg_dpp_r20_wm_dpp_nom_Cifar10_SimpleCNN_K6_real-trace"),
            "wm_apq_cal": ("Weighted-MIFA", "DPP (V=0.1)", "+ Cal (FedAPQ)", "weighted_mifa_fedavg_dpp_accs1_wm_bnfix_apq_Cifar10_SimpleCNN_K6_real-trace"),
            "wm_cs_nom": ("Weighted-MIFA", "CS-UCB-Q", "Uncal.", "weighted_mifa_fedavg_cs-ucb-q_r20_wm_cs_nom_Cifar10_SimpleCNN_K6_real-trace"),
            "wm_cs_cal": ("Weighted-MIFA", "CS-UCB-Q", "+ Cal", "weighted_mifa_fedavg_cs-ucb-q_accs1_wm_bnfix_cs_Cifar10_SimpleCNN_K6_real-trace"),
        },
    },
    "flash_ho": {
        "num_clients": 100,
        "K": 6,
        "seeds": HELD_SEEDS,
        "tta": [0.40, 0.45],
        "donor": "fa_dq_nom",
        "arms": {
            "fa_dq_nom": ("FedAvg", "Deficit-Queue (V=0)", "Uncal.", "fedavg_deficit-queue_rc_ho_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_cs_nom": ("FedAvg", "CS-UCB-Q", "Uncal.", "fedavg_cs-ucb-q_rc_ho_Cifar10_SimpleCNN_K6_real-trace"),
            "fa_apq_cal": ("FedAvg", "DPP (V=0.1)", "+ Cal (FedAPQ)", "fedavg_dpp_rc_ho_Cifar10_SimpleCNN_K6_real-trace"),
        },
    },
    "c10_dev": {
        "num_clients": 100,
        "K": 10,
        "seeds": DEV_SEEDS,
        "tta": [0.40, 0.45, 0.50],
        "donor": "fa_dq_nom",
        "arms": {
            "fa_rand": ("FedAvg", "Random-K", "None", "fedavg_random-k_rp_Cifar10_SimpleCNN_K10_markov"),
            "fa_loss": ("FedAvg", "Loss-K", "None", "fedavg_loss-k_rp_Cifar10_SimpleCNN_K10_markov"),
            "fa_aoi": ("FedAvg", "AoI-K", "None", "fedavg_aoi-k_rp_Cifar10_SimpleCNN_K10_markov"),
            "fa_f3ast": ("FedAvg", "F3AST", "None", "fedavg_f3ast_rp_Cifar10_SimpleCNN_K10_markov"),
            "fa_dq_nom": ("FedAvg", "Deficit-Queue (V=0)", "Uncal.", "fedavg_deficit-queue_rp_Cifar10_SimpleCNN_K10_markov"),
            "fa_dq_cal": ("FedAvg", "Deficit-Queue (V=0)", "+ Cal", "fedavg_dpp_rp_v0_Cifar10_SimpleCNN_K10_markov"),
            "fa_dpp_nom": ("FedAvg", "DPP (V=0.1)", "Uncal.", "fedavg_dpp_r20_c10_dpp_nom_Cifar10_SimpleCNN_K10_markov"),
            "fa_apq_cal": ("FedAvg", "DPP (V=0.1)", "+ Cal (FedAPQ)", "fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K10_markov"),
            "fa_cs_nom": ("FedAvg", "CS-UCB-Q", "Uncal.", "fedavg_cs-ucb-q_rp_Cifar10_SimpleCNN_K10_markov"),
            "fa_cs_cal": ("FedAvg", "CS-UCB-Q", "+ Cal", "fedavg_cs-ucb-q_rc_proj_Cifar10_SimpleCNN_K10_markov"),
        },
    },
    "c100_dev": {
        "num_clients": 100,
        "K": 10,
        "seeds": DEV_SEEDS,
        "tta": [0.20, 0.25, 0.28],
        "donor": "fa_dq_nom",
        "arms": {
            "fa_rand": ("FedAvg", "Random-K", "None", "fedavg_random-k_rp_Cifar100_ResNet10_K10_markov"),
            "fa_f3ast": ("FedAvg", "F3AST", "None", "fedavg_f3ast_rp_Cifar100_ResNet10_K10_markov"),
            "fa_dq_nom": ("FedAvg", "Deficit-Queue (V=0)", "Uncal.", "fedavg_deficit-queue_rp_Cifar100_ResNet10_K10_markov"),
            "fa_cs_nom": ("FedAvg", "CS-UCB-Q", "Uncal.", "fedavg_cs-ucb-q_rp_Cifar100_ResNet10_K10_markov"),
            "fa_apq_cal": ("FedAvg", "DPP (V=0.1)", "+ Cal (FedAPQ)", "fedavg_dpp_rp_v01_Cifar100_ResNet10_K10_markov"),
        },
    },
}


def queue_path(rows, n):
    """Maximum deficit after each round, starting at zero before round 1."""
    q = np.zeros(n)
    yield 0.0
    for row in rows:
        q += np.asarray(json.loads(row["rho_star"]))
        q[json.loads(row["selected_ids"])] -= 1
        np.maximum(q, 0, out=q)
        yield q.max()


def run_analysis() -> None:
    seed_rows = []
    queue_rows = []
    summary_rows = []
    starv_rows = []
    paired_rows = []
    per_suite_data: dict[str, dict[str, dict[int, dict]]] = {}

    metrics_to_summarize = [
        "retention",
        "NUM_own",
        "NUM_data",
        "maxSF_own",
        "maxSF_data",
        "Jcap_own",
        "Jcap_data",
        "jain_last10",
        "replay_maxQ_term",
        "replay_maxQ",
        "acc_last10",
    ]

    for suite_name, scfg in SUITES.items():
        N = scfg["num_clients"]
        K = scfg["K"]
        seeds = scfg["seeds"]
        donor_base = scfg["arms"][scfg["donor"]][3]
        rho_data_by_seed = {}
        for sd in seeds:
            rows = rm.load_rows(donor_base, sd)
            if rows is None:
                raise FileNotFoundError(f"Missing donor CSV {donor_base}_seed{sd}.csv")
            rho_data_by_seed[sd] = np.asarray(json.loads(rows[0]["rho_star"]), dtype=float)

        suite_raw: dict[str, dict[int, dict]] = {}
        for arm_key, (agg_name, sched_name, cal_mode, csv_base) in scfg["arms"].items():
            arm_seed_dict = {}
            starv_acc = []
            for sd in seeds:
                rows = rm.load_rows(csv_base, sd)
                if rows is None:
                    raise FileNotFoundError(f"Missing expected CSV: {csv_base}_seed{sd}.csv")
                if [int(row["round"]) for row in rows] != list(range(1, 201)):
                    raise ValueError(f"Incomplete training run for {arm_key}, seed {sd}")
                m = rm.reduce_seed(rows, N, rho_data_by_seed[sd], scfg["tta"], K, WARMUP)
                # For Random-K / non-rho_star arms, replay_maxQ_term against rho_data as diagnostic
                if not np.isfinite(m["replay_maxQ_term"]):
                    Q = np.zeros(N)
                    for r in rows:
                        x = np.zeros(N)
                        x[json.loads(r["selected_ids"])] = 1.0
                        Q = np.maximum(0.0, Q + rho_data_by_seed[sd] - x)
                    m["diag_maxQ_term"] = float(Q.max())
                else:
                    m["diag_maxQ_term"] = m["replay_maxQ_term"]

                st = starvation_metrics_for_seed(rows, N, m["_rho_own"], rho_data_by_seed[sd], WARMUP)
                key = {"suite": suite_name, "arm_key": arm_key, "seed": sd}
                seed_rows.append({
                    **key, "source_file": f"{csv_base}_seed{sd}.csv",
                    **{col: m[col] for col in metrics_to_summarize + ["diag_maxQ_term"]},
                    **st,
                })
                if suite_name in ("flash_dev", "flash_ho") and arm_key in (
                    "fa_dpp_nom", "fa_cs_nom", "fa_apq_cal", "fa_cs_cal", "fa_dq_nom"
                ):
                    queue_rows.extend(
                        {**key, "round": i, "max_Q": value}
                        for i, value in enumerate(queue_path(rows, N))
                    )
                m.update(st)
                starv_acc.append(st)
                arm_seed_dict[sd] = m
            suite_raw[arm_key] = arm_seed_dict

            row = {
                "suite": suite_name,
                "arm_key": arm_key,
                "aggregator": agg_name,
                "scheduler": sched_name,
                "cal_mode": cal_mode,
                "n_seeds": len(seeds),
            }
            for col in metrics_to_summarize + ["diag_maxQ_term", "p10_own_opp", "p10_nom_opp"]:
                vals = [arm_seed_dict[sd][col] for sd in seeds]
                mu, hw, sd_val = rm.mean_ci(vals)
                row[f"{col}_mean"] = mu
                row[f"{col}_ci95"] = hw
                row[f"{col}_sd"] = sd_val
            summary_rows.append(row)

            srow = {
                "suite": suite_name,
                "arm_key": arm_key,
                "aggregator": agg_name,
                "scheduler": sched_name,
                "cal_mode": cal_mode,
            }
            for k in starv_acc[0]:
                srow[k] = float(np.mean([x[k] for x in starv_acc]))
            starv_rows.append(srow)

        per_suite_data[suite_name] = suite_raw

    def add_pair(suite_name: str, label: str, arm_a: str, arm_b: str, metric_list: list[str]):
        seeds = SUITES[suite_name]["seeds"]
        raw = per_suite_data[suite_name]
        for met in metric_list:
            a = np.asarray([raw[arm_a][sd][met] for sd in seeds], dtype=float)
            b = np.asarray([raw[arm_b][sd][met] for sd in seeds], dtype=float)
            d = a - b
            mu, hw, sd_val = rm.mean_ci(d)
            p_t = float(stats.ttest_rel(a, b).pvalue) if np.any(np.abs(d) > 1e-15) else 1.0
            p_sf = exact_signflip_p(d)
            pos = int((d > 1e-12).sum())
            neg = int((d < -1e-12).sum())
            zero = int((np.abs(d) <= 1e-12).sum())
            paired_rows.append({
                "suite": suite_name,
                "contrast": label,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "metric": met,
                "mean_a": float(a.mean()),
                "mean_b": float(b.mean()),
                "diff_mean": mu,
                "diff_ci95_low": mu - hw,
                "diff_ci95_high": mu + hw,
                "diff_hw": hw,
                "diff_sd": sd_val,
                "p_ttest": p_t,
                "p_signflip": p_sf,
                "pos_neg_zero": f"{pos}/{neg}/{zero}",
            })

    core_mets = ["NUM_own", "replay_maxQ_term", "maxSF_own", "NUM_data", "Jcap_own", "jain_last10", "acc_last10", "p10_own_opp", "p10_nom_opp"]

    # 1. FLASH dev: +/- Cal within each scheduler (FedAvg)
    add_pair("flash_dev", "FedAvg DQ: +Cal vs Uncal", "fa_dq_cal", "fa_dq_nom", core_mets)
    add_pair("flash_dev", "FedAvg DPP(0.1): +Cal(FedAPQ) vs Uncal", "fa_apq_cal", "fa_dpp_nom", core_mets)
    add_pair("flash_dev", "FedAvg CS-UCB-Q: +Cal vs Uncal", "fa_cs_cal", "fa_cs_nom", core_mets)
    add_pair("flash_dev", "FedAvg FedAPQ vs DQ(Uncal)", "fa_apq_cal", "fa_dq_nom", core_mets)
    add_pair("flash_dev", "FedAvg FedAPQ vs CS-UCB-Q(Uncal)", "fa_apq_cal", "fa_cs_nom", core_mets)
    add_pair("flash_dev", "FedAvg FedAPQ vs Random-K", "fa_apq_cal", "fa_rand", ["NUM_own", "maxSF_own", "NUM_data", "Jcap_own", "acc_last10", "p10_own_opp"])
    add_pair("flash_dev", "FedAvg FedAPQ vs F3AST", "fa_apq_cal", "fa_f3ast", ["NUM_own", "maxSF_own", "NUM_data", "Jcap_own", "acc_last10", "p10_own_opp"])

    # 2. FLASH dev: +/- Cal within Weighted-MIFA
    add_pair("flash_dev", "MIFA DPP(0.1): +Cal(FedAPQ) vs Uncal", "wm_apq_cal", "wm_dpp_nom", core_mets)
    add_pair("flash_dev", "MIFA CS-UCB-Q: +Cal vs Uncal", "wm_cs_cal", "wm_cs_nom", core_mets)
    add_pair("flash_dev", "MIFA FedAPQ vs MIFA Random-K", "wm_apq_cal", "wm_rand", ["NUM_own", "maxSF_own", "NUM_data", "Jcap_own", "acc_last10", "p10_own_opp"])

    # 3. FLASH dev: MIFA vs FedAvg within each scheduler (Cross-Layer Aggregation Gain!)
    add_pair("flash_dev", "Random-K: MIFA vs FedAvg", "wm_rand", "fa_rand", ["acc_last10", "NUM_own", "NUM_data", "Jcap_own"])
    add_pair("flash_dev", "DPP(0.1) Uncal: MIFA vs FedAvg", "wm_dpp_nom", "fa_dpp_nom", core_mets)
    add_pair("flash_dev", "FedAPQ (+Cal): MIFA vs FedAvg", "wm_apq_cal", "fa_apq_cal", core_mets)
    add_pair("flash_dev", "CS-UCB-Q Uncal: MIFA vs FedAvg", "wm_cs_nom", "fa_cs_nom", core_mets)
    add_pair("flash_dev", "CS-UCB-Q +Cal: MIFA vs FedAvg", "wm_cs_cal", "fa_cs_cal", core_mets)

    # 4. FLASH dev: 2x2 Orthogonality Interactions ((MIFA_Cal - MIFA_Uncal) - (FA_Cal - FA_Uncal))
    raw_fd = per_suite_data["flash_dev"]
    for fam, wm_c, wm_n, fa_c, fa_n in [
        ("DPP(0.1)", "wm_apq_cal", "wm_dpp_nom", "fa_apq_cal", "fa_dpp_nom"),
        ("CS-UCB-Q", "wm_cs_cal", "wm_cs_nom", "fa_cs_cal", "fa_cs_nom"),
    ]:
        for met in ["acc_last10", "NUM_own", "replay_maxQ_term", "NUM_data"]:
            d_wm = np.asarray([raw_fd[wm_c][sd][met] - raw_fd[wm_n][sd][met] for sd in DEV_SEEDS])
            d_fa = np.asarray([raw_fd[fa_c][sd][met] - raw_fd[fa_n][sd][met] for sd in DEV_SEEDS])
            inter = d_wm - d_fa
            mu, hw, sd_val = rm.mean_ci(inter)
            p_t = float(stats.ttest_rel(d_wm, d_fa).pvalue) if np.any(np.abs(inter) > 1e-15) else 1.0
            p_sf = exact_signflip_p(inter)
            paired_rows.append({
                "suite": "flash_dev",
                "contrast": f"2x2 Interaction ({fam}): (MIFA_Cal-Uncal) - (FedAvg_Cal-Uncal)",
                "arm_a": f"{wm_c}-{wm_n}",
                "arm_b": f"{fa_c}-{fa_n}",
                "metric": met,
                "mean_a": float(d_wm.mean()),
                "mean_b": float(d_fa.mean()),
                "diff_mean": mu,
                "diff_ci95_low": mu - hw,
                "diff_ci95_high": mu + hw,
                "diff_hw": hw,
                "diff_sd": sd_val,
                "p_ttest": p_t,
                "p_signflip": p_sf,
                "pos_neg_zero": f"{int((inter>1e-12).sum())}/{int((inter<-1e-12).sum())}/{int((np.abs(inter)<=1e-12).sum())}",
            })

    # 5. CIFAR-10 dev: +/- Cal within each scheduler (Regime I Do-No-Harm)
    add_pair("c10_dev", "CIFAR10 DQ: +Cal vs Uncal", "fa_dq_cal", "fa_dq_nom", core_mets)
    add_pair("c10_dev", "CIFAR10 DPP(0.1): +Cal(FedAPQ) vs Uncal", "fa_apq_cal", "fa_dpp_nom", core_mets)
    add_pair("c10_dev", "CIFAR10 CS-UCB-Q: +Cal vs Uncal", "fa_cs_cal", "fa_cs_nom", core_mets)
    add_pair("c10_dev", "CIFAR10 FedAPQ vs DQ(Uncal)", "fa_apq_cal", "fa_dq_nom", core_mets)

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_starv = pd.DataFrame(starv_rows)

    df_sum.to_csv(DATA_DIR / "r20_arm_summary.csv", index=False)
    df_pair.to_csv(DATA_DIR / "r20_paired_tests.csv", index=False)
    df_starv.to_csv(DATA_DIR / "r20_starvation_audit.csv", index=False)

    pd.DataFrame(seed_rows).to_csv(DATA_DIR / "r20_per_seed.csv", index=False)
    pd.DataFrame(queue_rows).to_csv(DATA_DIR / "r20_flash_queues.csv", index=False)


if __name__ == "__main__":
    run_analysis()
