"""
Editable experiment runner for DPFL baseline reproduction.

How to use:
1. Edit the configuration blocks at the top of this file.
2. Run this file from an IDE, or run: python run_baseline_reproduce.py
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

from utils.csv_naming import budget_csv_name


PROJECT_ROOT = Path(__file__).resolve().parent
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
    "num_rounds": 80,          # 想看防遗忘趋势至少 60–80；先冒烟可设 5
    "num_epochs": 1,
    "batch_size": 64,
    "alpha": 0.1,              # 强 non-IID
    "augmentation": 0,
    "dynamic_type": "markov",
    # **不开（默认）**：所有客户端共用同一组转移概率（由 `--markov_active_stay_prob` / `--markov_inactive_stay_prob` 决定，默认 0.8/0.8）——即每个客户端的上线规律完全同质。
    # **开（True）**：[dpmodels/markov.py](DPFL-main/dpmodels/markov.py) 按客户端编号 `c % 3` 均匀分成三簇，各簇用固定的 `(active_stay, inactive_stay)`
    "participation_hetero": True,   # 三簇异构（Stable/Intermittent/Sporadic）
    "selection_budget": 5,          # K=5 < 每轮活跃数 → 预算真实生效
}

# SEEDS = [42, 1, 2, 3, 4]          # P0/P1/P1b 历史运行用的 5 seed
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # M3/rp/rc/aptrack 全批：10 seed 配对
# SEEDS = [42]   # Phase-C canary（已完成 2026-07-19：954.9s/run，本机 CPU）


# ---------------------------------------------------------------------------
# 2) Select which experiments to run.
#
# Examples:
# RUN_EXPERIMENTS = ["static_fedavg"]
# RUN_EXPERIMENTS = ["static_fedavg", "markov_fedavg"]
# RUN_EXPERIMENTS = "all"
#
# Keep markov_mifa disabled until strategies/mifa_fedavg.py exists.
# ---------------------------------------------------------------------------

# 重加权消融：对照 deficit_k(强基线) 与三档重加权 mpas，验证“调低效用、调高缺口”能否救回 mpas。
# random_k 作为公平基线锚点。原 mpas(默认 λ_u=1,λ_d=0.5) 已有 80 轮 CSV，可直接复用对比。
# deficit-queue 正式对比（h80，配对 5 seed）：确认精确 MaxWeight 队列 ≥ 代理 deficit。
# random-k/deficit-k/deficit+markov-best 复用已有 CSV，无需重跑——只需补 deficit-queue 一臂。
# P1（V 扫描+投影 2x2）与 P1b（cap-only 投影）均已完成（2026-07-10，5 seed 全 ok）。
# P1b 结论：FedAPQ 主配置 = dpp V=1 + cap-only 投影；acc 与最强基线打平、
# Jain +0.054（t-p=0.033）、max_Q 6.2 有界。
# M3 主实验：先跑 CIFAR-10 七臂（记得把 SEEDS 换成 10 seed）。
# 多卡并行：复制本文件为多份，各自设不同 RUN_EXPERIMENTS 子集 + GLOBAL_CONFIG
# 加 "cuda": "cuda:1" 等，分别启动即可（每次运行是独立进程，互不干扰）。
# ===== 协议 v2（Gate 1/2）批次指引 =====
# Gate 1 canary（租卡后第一小时）：SEEDS 改 [42]，跑 rp0_canary_c10 + rp0_canary_c100，
#   用实测耗时重排预算与并发。
# Gate 2 顺序：R'1+R'2 V 扫描（10 seed）→ 按预注册规则定 V → R'3 → R'4 → R'5 → R'6。
#   rp1_full 用 SEEDS=[42,1,2]；rp6_* 用 SEEDS=[42,1,2,3,4]。
# 多进程并行：同卡起多个 runner 进程，各自设不同 RUN_EXPERIMENTS 子集；
#   SimpleCNN 起步 3 并发、ResNet10 起步 2 并发；防覆盖守卫已内置。
# Phase-C 全批（当前配置）。canary 已完成（2026-07-19，CPU 954.9s/run）；
# 防覆盖守卫会自动跳过 canary 已产出的 track_ewma seed42。串行约 17 CPU 小时；
# 如需 3 进程并行，按本文件多进程指引复制拆分 RUN_EXPERIMENTS 子集。
RUN_EXPERIMENTS = [
    "aptrack_dev_rt_frozen", "aptrack_dev_rt_expanding", "aptrack_dev_rt_ewma",
    "aptrack_dev_rt_csucbq_ewma", "aptrack_dev_c10_frozen", "aptrack_dev_c10_ewma",
]
# RUN_EXPERIMENTS = ["aptrack_dev_rt_ewma"]   # Phase-C canary（已完成）
# RUN_EXPERIMENTS = ["rp0_canary_c10", "rp0_canary_c100"]   # 协议 v2 Gate-1 canary（历史）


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
# Protocol-v2 primary DPP parameter (single source of truth for CIFAR-100,
# real-trace and MIFA arms).  Phase-A resolution (2026-07-14, docs/
# phaseA_findings.md §1): the literal preregistered rule ("largest
# noninferior V") picks V=.5, but its premise — that V's only cost is
# accuracy — was invalidated by the data (V now costs Jain, not accuracy).
# Fixed-sequence reading stops at the V=.2 failure -> V=.1; dominance check:
# V=.1 ties V=.5 on both primary endpoints (acc identical, own-shortfall ns)
# and significantly beats it on Jain (-0.0054) with sign-significant
# bottom-3.  Both readings reported in the paper; V*=0.1 selected.
PRIMARY_DPP_V = 0.1
N100: dict[str, Any] = {"num_clients": 100, "selection_budget": 10, "num_rounds": 200}
APQ_PROJ: dict[str, Any] = {
    "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
    "rho_redistribute": 0, "rho_slack": 0.05, "rho_warmup": 40,
    "rho_refresh_mode": "freeze",
}
RT_P2: dict[str, Any] = {   # P2 real-trace params locked by scripts/p2_precheck.py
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
        "requires_files": ["strategies/mifa_fedavg.py"],
    },
    "random_k": {"algorithm": "fedavg", "selection_strategy": "random-k"},
    "oort_k": {"algorithm": "fedavg", "selection_strategy": "oort-k"},
    "aoi_k": {"algorithm": "fedavg", "selection_strategy": "aoi-k"},
    "markov_k": {"algorithm": "fedavg", "selection_strategy": "markov-k"},
    "deficit_k": {"algorithm": "fedavg", "selection_strategy": "deficit-k"},
    "mpas": {"algorithm": "fedavg", "selection_strategy": "mpas"},
    # 可选：Markov 风险消融（p10/p01 对照）
    "mpas_ratio": {"algorithm": "fedavg", "selection_strategy": "mpas",
                   "markov_risk_mode": "ratio", "run_tag": "ratio"},
    # 重加权消融：固定 lambda_a=0.5, lambda_m=1，调低有害的效用、调高有用的缺口。
    # run_tag 让各变体写到不同 CSV（否则都叫 fedavg_mpas_*.csv 会相互覆盖）。
    "mpas_u0_d1": {"algorithm": "fedavg", "selection_strategy": "mpas",
                   "lambda_u": 0.0, "lambda_d": 1.0, "run_tag": "u0_d1"},
    "mpas_u025_d1": {"algorithm": "fedavg", "selection_strategy": "mpas",
                     "lambda_u": 0.25, "lambda_d": 1.0, "run_tag": "u025_d1"},
    "mpas_u05_d1": {"algorithm": "fedavg", "selection_strategy": "mpas",
                    "lambda_u": 0.5, "lambda_d": 1.0, "run_tag": "u05_d1"},
    # 尺度假设：缺口项改 rank-norm（铺满 [0,1]，与效用同尺度），λ 保持默认。
    # 若它明显优于默认 mpas，说明问题主要在“尺度不匹配”而非“配重”。
    "mpas_drank": {"algorithm": "fedavg", "selection_strategy": "mpas",
                   "deficit_norm": "rank", "run_tag": "drank"},
    # 组合：rank 缺口 + 去掉有害效用，看上界。—— 当前候选主干。
    "mpas_drank_u0": {"algorithm": "fedavg", "selection_strategy": "mpas",
                      "deficit_norm": "rank", "lambda_u": 0.0, "lambda_d": 1.0,
                      "run_tag": "drank_u0"},
    # 候选主干去掉 Markov 风险（λ_m=0）：证明 Markov 创新是否挣得了它的位置。
    "mpas_drank_u0_nomarkov": {"algorithm": "fedavg", "selection_strategy": "mpas",
                               "deficit_norm": "rank", "lambda_u": 0.0, "lambda_d": 1.0,
                               "lambda_m": 0.0, "run_tag": "drank_u0_nomarkov"},
    # 候选主干去掉年龄（λ_a=0）：证明年龄增强是否有用。
    "mpas_drank_u0_noage": {"algorithm": "fedavg", "selection_strategy": "mpas",
                            "deficit_norm": "rank", "lambda_u": 0.0, "lambda_d": 1.0,
                            "lambda_a": 0.0, "run_tag": "drank_u0_noage"},

    # === Plan A：Markov 解耦判定 ===
    # 把一切剥到只剩 rank-deficit，唯一变量是 λ_m（是否加 Markov 风险）。
    # 跨 {ratio/inverse} × {30轮/80轮} 找 Markov 能否在任何 regime 下超过纯 deficit。
    # 同 horizon 内比 dm_* 是否 > d_only，即为 Markov 的边际价值。
    # 控制项：rank-deficit only（λ_m=0）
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

    # ===================== P0：Markov-best 决定性实验 =====================
    # 5 臂 × horizon{30,80}，配对跑同一批 seed。run_tag 含 horizon 防 CSV 覆盖。
    # markov-best = oracle 真参数(--markov_oracle) + R_i(H) 特征(markov_risk_mode rh, H=num_rounds)。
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
    # 精确缺口队列（§5.1 MaxWeight）—— 正文用的就是命题里那个策略本身。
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

    # ===================== P1：FedAPQ（DPP + 可用性投影）主实验 =====================
    # 主方法 = drift-plus-penalty 选择（Q + V·u）+ 可行性投影（rho* <= beta*pi_hat）。
    # (1) V 扫描：给出 fairness-accuracy Pareto 前沿（主图）。V=0 即纯 MaxWeight。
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
    # (2) 投影 2x2 消融：{V=0,1} x {proj none,avail}。
    #     V0+none = p0_dqueue_h80（复用已有 CSV）；V1+avail = p1_apq_v1_h80。
    "p1_dqueue_proj_h80": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                           "rho_projection": "avail", "num_rounds": 80, "run_tag": "dqproj_h80"},
    "p1_apq_v1_noproj_h80": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                             "rho_projection": "none", "num_rounds": 80, "run_tag": "apqv1np_h80"},

    # === P1b：修正投影（只截断、不再分配；均值 cap，beta=0.9）===
    # P1 发现：water-filling 把 Intermittent 被截断的目标转移给 Stable（簇选择率
    # 0.326 vs 0.175），强 non-IID 下尾部精度掉 0.024。P1b 验证 cap-only 投影能
    # 同时拿到有界队列（投影臂 max_Q~5 vs 无投影 ~23）与不掉的精度。
    "p1b_apq_v0_proj2": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                         "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                         "rho_redistribute": 0, "num_rounds": 80, "run_tag": "apqv0p2_h80"},
    "p1b_apq_v1_proj2": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                         "rho_projection": "avail", "rho_beta": 0.9, "rho_lcb_z": 0.0,
                         "rho_redistribute": 0, "num_rounds": 80, "run_tag": "apqv1p2_h80"},

    # ===================== P2：real-trace 泛化（FLASH 真实设备轨迹） =====================
    # 无 oracle 参数（真实 trace 没有真值转移概率），故不含 mbest 臂。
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

    # ===================== P3：选择端 x 聚合端 2x2（MIFA 交互） =====================
    # {random-k, FedAPQ} x {fedavg, mifa_fedavg}；fedavg 两臂复用 p0_random_h80 / p1_apq_v1_h80。
    "p3_mifa_random": {"algorithm": "mifa_fedavg", "selection_strategy": "random-k",
                       "num_rounds": 80, "run_tag": "mifa_h80",
                       "requires_files": ["strategies/mifa_fedavg.py"]},
    "p3_mifa_apq": {"algorithm": "mifa_fedavg", "selection_strategy": "dpp", "dpp_V": 1.0,
                    "rho_projection": "avail", "num_rounds": 80, "run_tag": "mifa_apqv1_h80",
                    "requires_files": ["strategies/mifa_fedavg.py"]},

    # ===================== M3：扩规模主实验（论文 Tab.3） =====================
    # N=100、K=10、200 轮；跑前把 SEEDS 换成 10 个（见 SEEDS 注释）。
    # FedAPQ 主配置（P1b 定版）：dpp V=1 + cap-only 投影（beta=0.9, z=0, no redistribute）。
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
    # N=100 的 V 扫描（Fig.3 M3 版 + V/ρ 尺度交互分析；V=1 即 m3_c10_apq 已跑）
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
    # CIFAR-100 / ResNet10（同七臂；先跑 CIFAR-10，达标后复制这三个关键臂起步）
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
    # Gate 2 / R'：协议 v2 正式实验（docs/gate_plan.md）。文件名含 dataset/model，
    # 与 pilot 不冲突。FedAPQ 主表行 = R'2 V 扫描中按预注册规则选出的臂。
    # ======================================================================
    # --- Gate 1 canary（SEEDS 临时改为 [42] 单 seed）---
    "rp0_canary_c10": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                       **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    "rp0_canary_c100": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                        "dataset": "Cifar100", "model": "ResNet10", "num_classes": 100,
                        **N100, **PV2, **APQ_PROJ, "run_tag": "rp_v01"},
    # --- R'1 主表 CIFAR-10（10 seed）---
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
    # full participation 上界：单独用 SEEDS=[42,1,2] 跑，不参与排名
    "rp1_full": {"algorithm": "fedavg", "selection_strategy": "full",
                 "num_clients": 100, "selection_budget": 0, "num_rounds": 200,
                 **PV2, "run_tag": "rp_full"},
    # --- R'2 机制消融（10 seed）---
    # V 扫描（avail 投影）；v01 同时是主表 FedAPQ 候选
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
    # budget-only 投影（分离总 slack 与 availability cap）× V∈{0, .1}
    "rp2_budget_v0": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                      **N100, **PV2, "rho_projection": "budget", "rho_slack": 0.05,
                      "rho_warmup": 40, "rho_refresh_mode": "freeze", "run_tag": "rp_bud_v0"},
    "rp2_budget_v01": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.1,
                       **N100, **PV2, "rho_projection": "budget", "rho_slack": 0.05,
                       "rho_warmup": 40, "rho_refresh_mode": "freeze", "run_tag": "rp_bud_v01"},
    # 预注册压力场景：数据量与低可用簇负相关（size-adversarial）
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
    # 跨规模 V·N/K 归一化检查（N=20, K=5, T=80；VN/K ∈ {0,1,2} → V ∈ {0,.25,.5}）
    "rp2_n20_v0": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.0,
                   "num_rounds": 80, **PV2, **APQ_PROJ, "rho_warmup": 16, "run_tag": "rp_n20_v0"},
    "rp2_n20_v025": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.25,
                     "num_rounds": 80, **PV2, **APQ_PROJ, "rho_warmup": 16, "run_tag": "rp_n20_v025"},
    "rp2_n20_v05": {"algorithm": "fedavg", "selection_strategy": "dpp", "dpp_V": 0.5,
                    "num_rounds": 80, **PV2, **APQ_PROJ, "rho_warmup": 16, "run_tag": "rp_n20_v05"},
    # --- R'3 CIFAR-100（10 seed；apq 的 V 待 R'2 规则选定后如需调整再改）---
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
    # --- R'4 real-trace（预检锁定 K=6；10 seed）---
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
    # --- R'5 MIFA 2×2（FedAvg 两格复用 rp1_random / R'2 选定臂）---
    "rp5_mifa_random": {"algorithm": "mifa_fedavg", "selection_strategy": "random-k",
                        **N100, **PV2, "run_tag": "rp_mifa"},
    "rp5_mifa_apq": {"algorithm": "mifa_fedavg", "selection_strategy": "dpp", "dpp_V": PRIMARY_DPP_V,
                     **N100, **PV2, **APQ_PROJ, "run_tag": "rp_mifa_v01"},
    # --- R'6 oracle 消融重跑（N=20, T=80, K=5；SEEDS 临时改 [42,1,2,3,4]）---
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

    # ================= Revision Tier-C（2026-07 修订批次；见 docs/paper/
    # revision_advice_20260716.md）。全部 10 paired seed（SEEDS 保持 10 个）。
    # GLOBAL_CONFIG 需与 rp 批次一致：Cifar10/SimpleCNN、N=100（N100 已内含）、
    # alpha=0.1、participation_hetero=True。=================================
    # --- RC1 公平战场：CS-UCB-Q 套用与 FedAPQ 完全相同的投影层（最高优先）---
    "rc1_csucbq_proj_c10": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                            **N100, **PV2, **APQ_PROJ, "run_tag": "rc_proj"},
    "rc1_csucbq_proj_rt": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                           **RT_P2, **PV2, **APQ_PROJ, "run_tag": "rc_proj"},
    # --- RC2 FedAPQ 方法变体（若显著更优且精度非劣 -> 提升为主配置并重跑主臂）---
    #     c10 三变体 + real-trace 三变体：freeze 队列处理 / LCB 保守 caps /
    #     证书引导 subset caps（Level-III；纯调度模拟 B1/B2 的训练版验证）。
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
    # --- RC3 common-shock（Level-III 主场战区）：最大数据的 20% 客户端共享一个
    #     粘性开关门控（B2 模拟的训练版）。CS-UCB-Q 的 i.i.d. 可用性假设在此失效。---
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
    # --- RC4 real-trace 稳健性：换 round 时长（600s/2400s）与起始窗偏移。
    #     注意：cohort 已随 seed 变化（real-trace 用 seed+2 采样设备），论文应
    #     明确说明 10 seed = 10 cohort。启动前先跑 scripts/p2_precheck.py 确认
    #     每个配置有足够长的可用轨迹。---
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
    # --- RC5 held-out FLASH 确认实验（预注册；见 final_execution_plan §阶段2）。
    #     必须用未看过的 SEEDS = [10,11,12,13,14,15,16,17,18,19]（新 cohort 重采样）。
    #     预注册唯一主比较：FedAPQ vs CS-UCB-Q；唯一主指标：last-10 accuracy；
    #     主检验：配对精确符号翻转置换；跑完前不得增删 seed、不得改指标。---
    "rc5_heldout_rt_csucbq": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                              **RT_P2, **PV2, "run_tag": "rc_ho"},
    "rc5_heldout_rt_apq": {"algorithm": "fedavg", "selection_strategy": "dpp",
                           "dpp_V": PRIMARY_DPP_V, **RT_P2, **PV2, **APQ_PROJ,
                           "run_tag": "rc_ho"},
    # dqueue 臂仅用于 backlog/shortfall 列的连续性，不参与主检验
    "rc5_heldout_rt_dqueue": {"algorithm": "fedavg", "selection_strategy": "deficit-queue",
                              **RT_P2, **PV2, "run_tag": "rc_ho"},

    # ================= Phase C（2026-07-19）：FedAPQ-Track 开发性训练批次。
    # 台账：docs/paper/fedapq_adaptive_projection_validation_plan_20260719.md
    # （E1 PASS → 阶段 A → 阶段 B PASS；锁定候选 EWMA-L40 / refresh-10）。
    # 规则（§C1–C3、§9）：全部仍属 development，不进论文主表；rt 臂 SEEDS 用
    # [42,1,...,9]；先跑 canary（SEEDS=[42]，仅 aptrack_dev_rt_ewma）测速校准
    # 预算后再排全批；配对精度门槛只在同机跑齐的臂之间做——rp_v01 云 GPU 的
    # Frozen 结果仅作参考，不与本地 Track 结果直接配对（rc1 硬件告诫沿用）。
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
    # 可选（§C1）：投影层可移植性对照——CS-UCB-Q 套用同一 Track 投影
    "aptrack_dev_rt_csucbq_ewma": {"algorithm": "fedavg", "selection_strategy": "cs-ucb-q",
                                   **RT_P2, **PV2, **APQ_PROJ, **TRACK_ONLINE,
                                   "run_tag": "track_ewma"},
    # C10 稳态回归（§C2）：近平稳环境下 Track 应接近 Frozen；
    # 守门 = 精度非劣、retention 降幅 ≤0.02、目标波动小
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
