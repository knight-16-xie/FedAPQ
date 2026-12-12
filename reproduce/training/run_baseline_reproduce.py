"""
FedAPQ multi-seed training and baseline experiments.

How to use:
1. Edit the configuration blocks at the top of this file.
2. Run this file from an IDE, or run: python -m reproduce.training.run_baseline_reproduce
3. Check logs in baseline_reproduce/.

This runner launches each experiment as a separate Python process, so GPU
memory, random states, and wandb state do not leak between experiments.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fedapq.utils.csv_naming import budget_csv_name

MAIN_PATH = PROJECT_ROOT / "main.py"
CSV_DIR = PROJECT_ROOT / "log" / "csv"


# ---------------------------------------------------------------------------
# 1) Global settings shared by every experiment.
# Edit these values first when you want to change the whole batch.
# ---------------------------------------------------------------------------

GLOBAL_CONFIG = {
    "dataset": "Cifar10",
    "model": "SimpleCNN",
    "num_clients": 20,
    "num_rounds": 80,
    "num_epochs": 1,
    "batch_size": 64,
    "alpha": 0.1,
    "augmentation": 0,
    "dynamic_type": "markov",
    "participation_hetero": True,
    "selection_budget": 5,
}

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


# ---------------------------------------------------------------------------
# 2) Select which experiments to run.
#
# Examples:
# RUN_EXPERIMENTS = ["static_fedavg"]
# RUN_EXPERIMENTS = ["static_fedavg", "markov_fedavg"]
# RUN_EXPERIMENTS = "all"
#

# ---------------------------------------------------------------------------

RUN_EXPERIMENTS = [
    "aptrack_dev_rt_frozen", "aptrack_dev_rt_expanding", "aptrack_dev_rt_ewma",
    "aptrack_dev_rt_csucbq_ewma", "aptrack_dev_c10_frozen", "aptrack_dev_c10_ewma",
]


# ---------------------------------------------------------------------------
# 3) Experiment-specific settings.
#
# These values override GLOBAL_CONFIG for one experiment.
# Boolean True values become CLI flags, for example {"kpfl": True} -> --kpfl.
# Boolean False and None values are omitted.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Protocol v2 shared fields (Gate 2 / R' formal runs). See docs/gate_plan.md.
# ---------------------------------------------------------------------------
PV2: dict[str, Any] = {
    "aggregation_weighting": "uniform",   # pairs with data-proportional targets
    "local_steps": 8,                     # equal per-client compute
}
# Utility weight shared across the primary experiments.
PRIMARY_DPP_V = 0.1
N100: dict[str, Any] = {"num_clients": 100, "selection_budget": 10, "num_rounds": 200}
APQ_PROJ: dict[str, Any] = {
    "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
    "rho_redistribute": 0, "rho_slack": 0.05, "rho_warmup": 40,
    "rho_refresh_mode": "freeze",
}
RT_P2: dict[str, Any] = {   # P2 real-trace params locked by reproduce/analysis/p2_precheck.py
    "dynamic_type": "real-trace", "num_clients": 100, "selection_budget": 6,
    "num_rounds": 200, "real_trace_round_seconds": 1200.0,
    "real_trace_min_available_seconds": 200.0,
}
SHOCK: dict[str, Any] = {   # Revision RC3: Level-III common-shock scenario
    "markov_common_shock": 1, "shock_group_frac": 0.2,
    "shock_group_assignment": "size-top",
    "shock_gate_active_stay": 0.9, "shock_gate_inactive_stay": 0.9,
}
TRACK_ONLINE: dict[str, Any] = {   # Phase-C locked Track layer (E1+B PASS: EWMA-L40, refresh-10)
    "rho_refresh_mode": "online", "rho_refresh": 10,
    "rho_estimator": "ewma-occupancy", "rho_effective_window": 40,
    "rho_freeze_queue": "keep",
}

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "static_fedavg": {
        "algorithm": "fedavg",
        "dynamic_type": "static",
    },
    "markov_fedavg": {
        "algorithm": "fedavg",
        "dynamic_type": "markov",
    },
    "real_trace_fedavg": {
        "algorithm": "fedavg",
        "dynamic_type": "real-trace",
        "mu": 0.01,
        "real_trace_path": "./FLASH-main/data/state_traces.json",
        "real_trace_fit_policy": "sample-truncate",
        "real_trace_round_seconds": 3600.0,
        "real_trace_min_available_seconds": 600.0,
    },
    "markov_fedprox": {
        "algorithm": "fedprox",
        "dynamic_type": "markov",
        "mu": 0.01,
    },
    "markov_kpfl": {
        "algorithm": "fedavg",
        "dynamic_type": "markov",
        "kpfl": True,
    },
    "markov_mifa": {
        "algorithm": "mifa_fedavg",
        "dynamic_type": "markov",
        "requires_files": ["fedapq/strategies/mifa_fedavg.py"],
    },
    "random_k": {"algorithm": "fedavg", "selection_strategy": "random-k"},
    "oort_k": {"algorithm": "fedavg", "selection_strategy": "oort-k"},
    "aoi_k": {"algorithm": "fedavg", "selection_strategy": "aoi-k"},
    "markov_k": {"algorithm": "fedavg", "selection_strategy": "markov-k"},
    "deficit_k": {"algorithm": "fedavg", "selection_strategy": "deficit-k"},
    "mpas": {"algorithm": "fedavg", "selection_strategy": "mpas"},
    "mpas_ratio": {"algorithm": "fedavg", "selection_strategy": "mpas",
                   "markov_risk_mode": "ratio", "run_tag": "ratio"},
    "mpas_u0_d1": {"algorithm": "fedavg", "selection_strategy": "mpas",
                   "lambda_u": 0.0, "lambda_d": 1.0, "run_tag": "u0_d1"},
    "mpas_u025_d1": {"algorithm": "fedavg", "selection_strategy": "mpas",
                     "lambda_u": 0.25, "lambda_d": 1.0, "run_tag": "u025_d1"},
    "mpas_u05_d1": {"algorithm": "fedavg", "selection_strategy": "mpas",
                    "lambda_u": 0.5, "lambda_d": 1.0, "run_tag": "u05_d1"},
    "mpas_drank": {"algorithm": "fedavg", "selection_strategy": "mpas",
                   "deficit_norm": "rank", "run_tag": "drank"},
    "mpas_drank_u0": {"algorithm": "fedavg", "selection_strategy": "mpas",
                      "deficit_norm": "rank", "lambda_u": 0.0, "lambda_d": 1.0,
                      "run_tag": "drank_u0"},
    "mpas_drank_u0_nomarkov": {"algorithm": "fedavg", "selection_strategy": "mpas",
                               "deficit_norm": "rank", "lambda_u": 0.0, "lambda_d": 1.0,
                               "lambda_m": 0.0, "run_tag": "drank_u0_nomarkov"},
    "mpas_drank_u0_noage": {"algorithm": "fedavg", "selection_strategy": "mpas",
                            "deficit_norm": "rank", "lambda_u": 0.0, "lambda_d": 1.0,
                            "lambda_a": 0.0, "run_tag": "drank_u0_noage"},

    "d_only_r30": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                   "lambda_u": 0.0, "lambda_d": 1.0, "lambda_a": 0.0, "lambda_m": 0.0,
                   "num_rounds": 30, "run_tag": "donly_r30"},
    "d_only_r80": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                   "lambda_u": 0.0, "lambda_d": 1.0, "lambda_a": 0.0, "lambda_m": 0.0,
                   "num_rounds": 80, "run_tag": "donly_r80"},
    # deficit + Markov(ratio)
    "dm_ratio_r30": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                     "lambda_u": 0.0, "lambda_d": 1.0, "lambda_a": 0.0, "lambda_m": 1.0,
                     "markov_risk_mode": "ratio", "num_rounds": 30, "run_tag": "dmratio_r30"},
    "dm_ratio_r80": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                     "lambda_u": 0.0, "lambda_d": 1.0, "lambda_a": 0.0, "lambda_m": 1.0,
                     "markov_risk_mode": "ratio", "num_rounds": 80, "run_tag": "dmratio_r80"},
    # deficit + Markov(inverse)
    "dm_inv_r30": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                   "lambda_u": 0.0, "lambda_d": 1.0, "lambda_a": 0.0, "lambda_m": 1.0,
                   "markov_risk_mode": "inverse", "num_rounds": 30, "run_tag": "dminv_r30"},
    "dm_inv_r80": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                   "lambda_u": 0.0, "lambda_d": 1.0, "lambda_a": 0.0, "lambda_m": 1.0,
                   "markov_risk_mode": "inverse", "num_rounds": 80, "run_tag": "dminv_r80"},

    # --- horizon = 80 ---
    "p0_random_h80": {"algorithm": "fedavg", "selection_strategy": "random-k",
                      "num_rounds": 80, "run_tag": "h80"},
    "p0_deficit_h80": {"algorithm": "fedavg", "selection_strategy": "deficit-k",
                       "deficit_norm": "rank", "num_rounds": 80, "run_tag": "h80"},
    "p0_estinv_h80": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                      "markov_risk_mode": "inverse", "num_rounds": 80, "run_tag": "estinv_h80"},
    "p0_mbest_h80": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                     "markov_oracle": True, "markov_risk_mode": "rh",
                     "num_rounds": 80, "run_tag": "mbest_h80"},
    "p0_dmbest_h80": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                      "lambda_u": 0.0, "lambda_a": 0.0, "lambda_d": 1.0, "lambda_m": 1.0,
                      "markov_oracle": True, "markov_risk_mode": "rh",
                      "num_rounds": 80, "run_tag": "dmbest_h80"},
    "p0_dqueue_h80": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                      "num_rounds": 80, "run_tag": "h80"},
    # --- horizon = 30 ---
    "p0_random_h30": {"algorithm": "fedavg", "selection_strategy": "random-k",
                      "num_rounds": 30, "run_tag": "h30"},
    "p0_deficit_h30": {"algorithm": "fedavg", "selection_strategy": "deficit-k",
                       "deficit_norm": "rank", "num_rounds": 30, "run_tag": "h30"},
    "p0_estinv_h30": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                      "markov_risk_mode": "inverse", "num_rounds": 30, "run_tag": "estinv_h30"},
    "p0_mbest_h30": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                     "markov_oracle": True, "markov_risk_mode": "rh",
                     "num_rounds": 30, "run_tag": "mbest_h30"},
    "p0_dmbest_h30": {"algorithm": "fedavg", "selection_strategy": "mpas", "deficit_norm": "rank",
                      "lambda_u": 0.0, "lambda_a": 0.0, "lambda_d": 1.0, "lambda_m": 1.0,
                      "markov_oracle": True, "markov_risk_mode": "rh",
                      "num_rounds": 30, "run_tag": "dmbest_h30"},

    "p1_apq_v0_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                      "rho_projection": "avail", "num_rounds": 80, "run_tag": "apqv0_h80"},
    "p1_apq_v05_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.5,
                       "rho_projection": "avail", "num_rounds": 80, "run_tag": "apqv05_h80"},
    "p1_apq_v1_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                      "rho_projection": "avail", "num_rounds": 80, "run_tag": "apqv1_h80"},
    "p1_apq_v2_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 2.0,
                      "rho_projection": "avail", "num_rounds": 80, "run_tag": "apqv2_h80"},
    "p1_apq_v5_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 5.0,
                      "rho_projection": "avail", "num_rounds": 80, "run_tag": "apqv5_h80"},
    "p1_dqueue_proj_h80": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                           "rho_projection": "avail", "num_rounds": 80, "run_tag": "dqproj_h80"},
    "p1_apq_v1_noproj_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                             "rho_projection": "none", "num_rounds": 80, "run_tag": "apqv1np_h80"},

    "p1b_apq_v0_proj2": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                         "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                         "rho_redistribute": 0, "num_rounds": 80, "run_tag": "apqv0p2_h80"},
    "p1b_apq_v1_proj2": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                         "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                         "rho_redistribute": 0, "num_rounds": 80, "run_tag": "apqv1p2_h80"},

    "p2_rt_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                     "dynamic_type": "real-trace", "num_rounds": 80, "run_tag": "rt_h80"},
    "p2_rt_deficit": {"algorithm": "fedavg", "selection_strategy": "deficit-k",
                      "deficit_norm": "rank", "dynamic_type": "real-trace",
                      "num_rounds": 80, "run_tag": "rt_h80"},
    "p2_rt_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                     "dynamic_type": "real-trace", "num_rounds": 80, "run_tag": "rt_h80"},
    "p2_rt_apq_v1": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                     "rho_projection": "avail", "dynamic_type": "real-trace",
                     "num_rounds": 80, "run_tag": "rt_apqv1_h80"},
    "p2_rt_estinv": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                     "markov_risk_mode": "inverse", "dynamic_type": "real-trace",
                     "num_rounds": 80, "run_tag": "rt_estinv_h80"},
    "p2_rt_lossk": {"algorithm": "fedavg", "selection_strategy": "loss-k",
                    "dynamic_type": "real-trace", "num_rounds": 80, "run_tag": "rt_h80"},

    "p3_mifa_random": {"algorithm": "mifa_fedavg", "selection_strategy": "random-k",
                       "num_rounds": 80, "run_tag": "mifa_h80",
                       "requires_files": ["fedapq/strategies/mifa_fedavg.py"]},
    "p3_mifa_apq": {"algorithm": "mifa_fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                    "rho_projection": "avail", "num_rounds": 80, "run_tag": "mifa_apqv1_h80",
                    "requires_files": ["fedapq/strategies/mifa_fedavg.py"]},

    # CIFAR-10 / SimpleCNN
    "m3_c10_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                      "num_clients": 100, "selection_budget": 10, "num_rounds": 200,
                      "run_tag": "n100_h200"},
    "m3_c10_lossk": {"algorithm": "fedavg", "selection_strategy": "loss-k",
                     "num_clients": 100, "selection_budget": 10, "num_rounds": 200,
                     "run_tag": "n100_h200"},
    "m3_c10_aoik": {"algorithm": "fedavg", "selection_strategy": "aoi-k",
                    "num_clients": 100, "selection_budget": 10, "num_rounds": 200,
                    "run_tag": "n100_h200"},
    "m3_c10_deficit": {"algorithm": "fedavg", "selection_strategy": "deficit-k",
                       "deficit_norm": "rank", "num_clients": 100, "selection_budget": 10,
                       "num_rounds": 200, "run_tag": "n100_h200"},
    "m3_c10_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                      "num_clients": 100, "selection_budget": 10, "num_rounds": 200,
                      "run_tag": "n100_h200"},
    "m3_c10_estinv": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                      "markov_risk_mode": "inverse", "num_clients": 100,
                      "selection_budget": 10, "num_rounds": 200, "run_tag": "estinv_n100_h200"},
    "m3_c10_apq": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                   "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                   "rho_redistribute": 0, "num_clients": 100, "selection_budget": 10,
                   "num_rounds": 200, "run_tag": "apq_n100_h200"},
    "m3_c10_apq_v0": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                      "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                      "rho_redistribute": 0, "num_clients": 100, "selection_budget": 10,
                      "num_rounds": 200, "run_tag": "apqv0_n100_h200"},
    "m3_c10_apq_v05": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.5,
                       "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                       "rho_redistribute": 0, "num_clients": 100, "selection_budget": 10,
                       "num_rounds": 200, "run_tag": "apqv05_n100_h200"},
    "m3_c10_apq_v2": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 2.0,
                      "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                      "rho_redistribute": 0, "num_clients": 100, "selection_budget": 10,
                      "num_rounds": 200, "run_tag": "apqv2_n100_h200"},
    "m3_c10_apq_v5": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 5.0,
                      "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                      "rho_redistribute": 0, "num_clients": 100, "selection_budget": 10,
                      "num_rounds": 200, "run_tag": "apqv5_n100_h200"},
    "m3_c100_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                       "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                       "num_clients": 100, "selection_budget": 10, "num_rounds": 200,
                       "run_tag": "n100_h200"},
    "m3_c100_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                       "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                       "num_clients": 100, "selection_budget": 10, "num_rounds": 200,
                       "run_tag": "n100_h200"},
    "m3_c100_apq": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                    "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                    "rho_redistribute": 0, "dataset": "Cifar100", "model": "ResNet10",
                    "num_classes": 100, "num_clients": 100, "selection_budget": 10,
                    "num_rounds": 200, "run_tag": "apq_n100_h200"},

    # ======================================================================
    # ======================================================================
    "rp0_canary_c10": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                       **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    "rp0_canary_c100": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                        "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                        **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    "rp1_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                   **N100, **PV2, "run_tag": "rp"},
    "rp1_lossk": {"algorithm": "fedavg", "selection_strategy": "loss-k",
                  **N100, **PV2, "run_tag": "rp"},
    "rp1_aoik": {"algorithm": "fedavg", "selection_strategy": "aoi-k",
                 **N100, **PV2, "run_tag": "rp"},
    "rp1_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                   **N100, **PV2, "run_tag": "rp"},
    "rp1_f3ast": {"algorithm": "fedavg", "selection_strategy": "f3ast",
                  **N100, **PV2, "run_tag": "rp"},
    "rp1_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                   **N100, **PV2, "run_tag": "rp"},
    "rp1_full": {"algorithm": "fedavg", "selection_strategy": "full",
                 "num_clients": 100, "selection_budget": 0, "num_rounds": 200,
                 **PV2, "run_tag": "rp_full"},
    "rp2_apq_v0": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                   **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v0"},
    "rp2_apq_v005": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.05,
                     **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v005"},
    "rp2_apq_v01": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                    **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    "rp2_apq_v02": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.2,
                    **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v02"},
    "rp2_apq_v05": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.5,
                    **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v05"},
    "rp2_budget_v0": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                      **N100, **PV2, "rho_projection": "budget", "rho_slack": 0.05,
                      "rho_warmup": 40, "rho_refresh_mode": "freeze", "run_tag": "rp_bud_v0"},
    "rp2_budget_v01": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                       **N100, **PV2, "rho_projection": "budget", "rho_slack": 0.05,
                       "rho_warmup": 40, "rho_refresh_mode": "freeze", "run_tag": "rp_bud_v01"},
    "rp2_stress_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                          **N100, **PV2, "cluster_assignment": "size-adversarial",
                          "run_tag": "rp_stress"},
    "rp2_stress_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                          **N100, **PV2, "cluster_assignment": "size-adversarial",
                          "run_tag": "rp_stress"},
    "rp2_stress_budget": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                          **N100, **PV2, "rho_projection": "budget", "rho_slack": 0.05,
                          "rho_warmup": 40, "rho_refresh_mode": "freeze",
                          "cluster_assignment": "size-adversarial", "run_tag": "rp_stress_bud"},
    "rp2_stress_avail": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                         **N100, **PV2, **APQ_PROJ,
                         "cluster_assignment": "size-adversarial", "run_tag": "rp_stress_av"},
    "rp2_n20_v0": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                   "num_rounds": 80, **PV2, **APQ_PROJ, "rho_warmup": 16, "run_tag": "rp_n20_v0"},
    "rp2_n20_v025": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.25,
                     "num_rounds": 80, **PV2, **APQ_PROJ, "rho_warmup": 16, "run_tag": "rp_n20_v025"},
    "rp2_n20_v05": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.5,
                    "num_rounds": 80, **PV2, **APQ_PROJ, "rho_warmup": 16, "run_tag": "rp_n20_v05"},
    "rp3_c100_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                        "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                        **N100, **PV2, "run_tag": "rp"},
    "rp3_c100_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                        "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                        **N100, **PV2, "run_tag": "rp"},
    "rp3_c100_f3ast": {"algorithm": "fedavg", "selection_strategy": "f3ast",
                       "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                       **N100, **PV2, "run_tag": "rp"},
    "rp3_c100_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                        "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                        **N100, **PV2, "run_tag": "rp"},
    "rp3_c100_apq": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": PRIMARY_DPP_V,
                     "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                     **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    "rp4_rt_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                      **RT_P2, **PV2, "run_tag": "rp"},
    "rp4_rt_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                      **RT_P2, **PV2, "run_tag": "rp"},
    "rp4_rt_f3ast": {"algorithm": "fedavg", "selection_strategy": "f3ast",
                     **RT_P2, **PV2, "run_tag": "rp"},
    "rp4_rt_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                      **RT_P2, **PV2, "run_tag": "rp"},
    "rp4_rt_apq": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": PRIMARY_DPP_V,
                   **RT_P2, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    "rp5_mifa_random": {"algorithm": "mifa_fedavg", "selection_strategy": "random-k",
                        **N100, **PV2, "run_tag": "rp_mifa"},
    "rp5_mifa_apq": {"algorithm": "mifa_fedavg", "selection_strategy": "dpp", "dpp_V": PRIMARY_DPP_V,
                     **N100, **PV2, **APQ_PROJ, "run_tag": "rp_mifa_v01"},
    "rp6_orc_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                       "num_rounds": 80, **PV2, "run_tag": "rp_orc"},
    "rp6_orc_deficit": {"algorithm": "fedavg", "selection_strategy": "deficit-k",
                        "deficit_norm": "rank", "num_rounds": 80, **PV2, "run_tag": "rp_orc"},
    "rp6_orc_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                       "num_rounds": 80, **PV2, "run_tag": "rp_orc"},
    "rp6_orc_mbest": {"algorithm": "fedavg", "selection_strategy": "markov-k",
                      "markov_oracle": True, "markov_risk_mode": "rh",
                      "num_rounds": 80, **PV2, "run_tag": "rp_orc_mbest"},
    "rp6_orc_dmbest": {"algorithm": "fedavg", "selection_strategy": "mpas",
                       "deficit_norm": "rank", "lambda_u": 0.0, "lambda_a": 0.0,
                       "lambda_d": 1.0, "lambda_m": 1.0, "markov_oracle": True,
                       "markov_risk_mode": "rh", "num_rounds": 80, **PV2,
                       "run_tag": "rp_orc_dmbest"},

    # alpha=0.1、participation_hetero=True。=================================
    "rc1_csucbq_proj_c10": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                            **N100, **PV2, **APQ_PROJ, "run_tag": "rc_proj"},
    "rc1_csucbq_proj_rt": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                           **RT_P2, **PV2, **APQ_PROJ, "run_tag": "rc_proj"},
    "rc2_apq_resetq_c10": {"algorithm": "fedavg", "selection_strategy": "dpp",
                           "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                           "rho_freeze_queue": "reset", "run_tag": "rc_resetq"},
    "rc2_apq_recompq_c10": {"algorithm": "fedavg", "selection_strategy": "dpp",
                            "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                            "rho_freeze_queue": "recompute", "run_tag": "rc_recompq"},
    "rc2_apq_lcb_c10": {"algorithm": "fedavg", "selection_strategy": "dpp",
                        "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                        "rho_lcb_z": 1.0, "run_tag": "rc_lcb"},
    "rc2_apq_cert_c10": {"algorithm": "fedavg", "selection_strategy": "dpp",
                         "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                         "rho_subset_cert": 1, "run_tag": "rc_cert"},
    "rc2_apq_resetq_rt": {"algorithm": "fedavg", "selection_strategy": "dpp",
                          "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                          "rho_freeze_queue": "reset", "run_tag": "rc_resetq"},
    "rc2_apq_lcb_rt": {"algorithm": "fedavg", "selection_strategy": "dpp",
                       "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                       "rho_lcb_z": 1.0, "run_tag": "rc_lcb"},
    "rc2_apq_cert_rt": {"algorithm": "fedavg", "selection_strategy": "dpp",
                        "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                        "rho_subset_cert": 1, "run_tag": "rc_cert"},
    "rc3_shock_random": {"algorithm": "fedavg", "selection_strategy": "random-k",
                         **N100, **PV2, **SHOCK, "run_tag": "rc_shock"},
    "rc3_shock_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                         **N100, **PV2, **SHOCK, "run_tag": "rc_shock"},
    "rc3_shock_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                         **N100, **PV2, **SHOCK, "run_tag": "rc_shock"},
    "rc3_shock_apq": {"algorithm": "fedavg", "selection_strategy": "dpp",
                      "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ, **SHOCK,
                      "run_tag": "rc_shock_v01"},
    "rc3_shock_apq_cert": {"algorithm": "fedavg", "selection_strategy": "dpp",
                           "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                           **SHOCK, "rho_subset_cert": 1, "run_tag": "rc_shock_cert"},
    "rc4_rt600_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                         **RT_P2, **PV2, "real_trace_round_seconds": 600.0,
                         "run_tag": "rc_rt600"},
    "rc4_rt600_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                         **RT_P2, **PV2, "real_trace_round_seconds": 600.0,
                         "run_tag": "rc_rt600"},
    "rc4_rt600_apq": {"algorithm": "fedavg", "selection_strategy": "dpp",
                      "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                      "real_trace_round_seconds": 600.0, "run_tag": "rc_rt600"},
    "rc4_rt2400_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                          **RT_P2, **PV2, "real_trace_round_seconds": 2400.0,
                          "run_tag": "rc_rt2400"},
    "rc4_rt2400_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                          **RT_P2, **PV2, "real_trace_round_seconds": 2400.0,
                          "run_tag": "rc_rt2400"},
    "rc4_rt2400_apq": {"algorithm": "fedavg", "selection_strategy": "dpp",
                       "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                       "real_trace_round_seconds": 2400.0, "run_tag": "rc_rt2400"},
    "rc4_rtoff_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                         **RT_P2, **PV2, "real_trace_start_offset_seconds": 24000.0,
                         "run_tag": "rc_rtoff"},
    "rc4_rtoff_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                         **RT_P2, **PV2, "real_trace_start_offset_seconds": 24000.0,
                         "run_tag": "rc_rtoff"},
    "rc4_rtoff_apq": {"algorithm": "fedavg", "selection_strategy": "dpp",
                      "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                      "real_trace_start_offset_seconds": 24000.0,
                      "run_tag": "rc_rtoff"},
    "rc5_heldout_rt_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                              **RT_P2, **PV2, "run_tag": "rc_ho"},
    "rc5_heldout_rt_apq": {"algorithm": "fedavg", "selection_strategy": "dpp",
                           "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                           "run_tag": "rc_ho"},
    "rc5_heldout_rt_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                              **RT_P2, **PV2, "run_tag": "rc_ho"},

    "aptrack_dev_rt_frozen": {"algorithm": "fedavg", "selection_strategy": "dpp",
                              "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                              "run_tag": "track_frozen"},
    "aptrack_dev_rt_expanding": {"algorithm": "fedavg", "selection_strategy": "dpp",
                                 "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                                 "rho_refresh_mode": "online", "rho_refresh": 10,
                                 "rho_estimator": "markov-expanding",
                                 "rho_freeze_queue": "keep", "run_tag": "track_exp"},
    "aptrack_dev_rt_ewma": {"algorithm": "fedavg", "selection_strategy": "dpp",
                            "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                            **TRACK_ONLINE, "run_tag": "track_ewma"},
    "aptrack_dev_rt_csucbq_ewma": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                                   **RT_P2, **PV2, **APQ_PROJ, **TRACK_ONLINE,
                                   "run_tag": "track_ewma"},
    "aptrack_dev_c10_frozen": {"algorithm": "fedavg", "selection_strategy": "dpp",
                               "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                               "run_tag": "track_frozen"},
    "aptrack_dev_c10_ewma": {"algorithm": "fedavg", "selection_strategy": "dpp",
                             "dpp_V": PRIMARY_DPP_V, **N100, **PV2, **APQ_PROJ,
                             **TRACK_ONLINE, "run_tag": "track_ewma"},
}


# ---------------------------------------------------------------------------
# 4) Runner behavior.
# ---------------------------------------------------------------------------

CONTROL = {
    "log_dir": "baseline_reproduce",
    "dry_run": False,
    "skip_existing_logs": False,
    "continue_on_error": True,
    "show_command": True,
    "write_summary": True,
}


def normalize_flag_name(key: str) -> str:
    return "--" + key.replace("_", "-") if key.startswith("extra-") else "--" + key


def config_to_args(config: dict[str, Any]) -> list[str]:
    args: list[str] = []

    for key, value in config.items():
        if key in {"requires_files", "extra_args"}:
            continue

        flag = normalize_flag_name(key)

        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue

        if value is None:
            continue

        args.extend([flag, str(value)])

    extra_args = config.get("extra_args", [])
    if extra_args:
        args.extend(str(item) for item in extra_args)

    return args


def selected_experiment_names() -> list[str]:
    if RUN_EXPERIMENTS == "all":
        return list(EXPERIMENTS.keys())

    if not isinstance(RUN_EXPERIMENTS, list):
        raise TypeError('RUN_EXPERIMENTS must be a list of names or "all".')

    unknown = [name for name in RUN_EXPERIMENTS if name not in EXPERIMENTS]
    if unknown:
        available = ", ".join(EXPERIMENTS.keys())
        raise ValueError(f"Unknown experiment(s): {unknown}. Available: {available}")

    return RUN_EXPERIMENTS


def missing_required_files(config: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for relative_path in config.get("requires_files", []):
        if not (PROJECT_ROOT / relative_path).exists():
            missing.append(relative_path)
    return missing


def log_path_for(log_dir: Path, experiment_name: str, seed: int) -> Path:
    return log_dir / f"{experiment_name}_seed{seed}.log"


def run_one_experiment(experiment_name: str, seed: int, log_dir: Path) -> tuple[str, int | None]:
    config = dict(GLOBAL_CONFIG)
    config.update(EXPERIMENTS[experiment_name])
    config["seed"] = seed

    missing = missing_required_files(config)
    log_path = log_path_for(log_dir, experiment_name, seed)

    # G0.1 overwrite guard: never launch a run whose target CSV already exists.
    expected_csv = CSV_DIR / budget_csv_name(
        config.get("algorithm", "fedavg"),
        config.get("selection_strategy", "full"),
        config.get("run_tag", ""),
        config.get("dataset", "Cifar10"),
        config.get("model", "SimpleCNN"),
        config.get("selection_budget", 0),
        config.get("dynamic_type", "static"),
        seed,
    )
    if expected_csv.exists():
        print(f"[SKIPPED] {experiment_name} seed={seed}: CSV exists, refusing to overwrite: {expected_csv.name}")
        return "skipped_exists", None

    if missing:
        message = (
            f"[SKIPPED] {experiment_name} seed={seed}: missing required file(s): "
            + ", ".join(missing)
        )
        print(message)
        log_path.write_text(message + "\n", encoding="utf-8")
        return "skipped", None

    if CONTROL["skip_existing_logs"] and log_path.exists():
        print(f"[SKIPPED] {experiment_name} seed={seed}: log already exists: {log_path}")
        return "skipped", None

    args = config_to_args(config)
    command = [sys.executable, str(MAIN_PATH), *args]

    print(f"\n========== Running: {experiment_name} | seed={seed} ==========")
    if CONTROL["show_command"]:
        print("Command:", " ".join(command))
    print("Log:", log_path)

    if CONTROL["dry_run"]:
        print("[DRY RUN] Not launching training.")
        return "dry_run", None

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        log_file.write(f"Experiment: {experiment_name}\n")
        log_file.write(f"Seed: {seed}\n")
        log_file.write(f"Started at: {started_at}\n")
        log_file.write("Command: " + " ".join(command) + "\n")
        log_file.write("\n========== TRAINING OUTPUT ==========\n")
        log_file.flush()

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_file.write("\n========== RUNNER SUMMARY ==========\n")
        log_file.write(f"Finished at: {finished_at}\n")
        log_file.write(f"Return code: {result.returncode}\n")

    if result.returncode == 0:
        print(f"[OK] {experiment_name} seed={seed} finished.")
        return "ok", result.returncode

    print(f"[FAILED] {experiment_name} seed={seed}, return code={result.returncode}")
    return "failed", result.returncode


def write_summary(log_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not CONTROL["write_summary"]:
        return

    summary_path = log_dir / "summary.csv"
    lines = ["experiment,seed,status,return_code,log_file"]

    for row in rows:
        return_code = "" if row["return_code"] is None else row["return_code"]
        lines.append(
            "{experiment},{seed},{status},{return_code},{log_file}".format(
                experiment=row["experiment"],
                seed=row["seed"],
                status=row["status"],
                return_code=return_code,
                log_file=row["log_file"],
            )
        )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSummary saved to: {summary_path}")


def main() -> None:
    if not MAIN_PATH.exists():
        raise FileNotFoundError(f"Cannot find main.py at: {MAIN_PATH}")

    log_dir = PROJECT_ROOT / CONTROL["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)

    names = selected_experiment_names()
    rows: list[dict[str, Any]] = []

    print("Selected experiments:", ", ".join(names))
    print("Seeds:", ", ".join(str(seed) for seed in SEEDS))
    print("Dry run:", CONTROL["dry_run"])

    for experiment_name in names:
        for seed in SEEDS:
            status, return_code = run_one_experiment(experiment_name, seed, log_dir)
            rows.append(
                {
                    "experiment": experiment_name,
                    "seed": seed,
                    "status": status,
                    "return_code": return_code,
                    "log_file": log_path_for(log_dir, experiment_name, seed),
                }
            )

            if status == "failed" and not CONTROL["continue_on_error"]:
                write_summary(log_dir, rows)
                raise SystemExit(return_code)

    write_summary(log_dir, rows)
    print("\n========== All selected experiments finished ==========")
    print(f"Logs saved to: {log_dir}")


if __name__ == "__main__":
    main()
