"""Run matched FedAvg and Weighted-MIFA comparisons for CIFAR-10 and FLASH.

Wave 1 covers calibrated Weighted-MIFA, wave 2 the remaining Weighted-MIFA
arms, and wave 3 the FedAvg controls. Existing completed runs are reused.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedapq.utils.csv_naming import budget_csv_name

MAIN_PY = ROOT / "main.py"
CSV_DIR = ROOT / "log" / "csv"
LOG_DIR = ROOT / "log" / "r20"

DEV_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]

COMMON_BASE: dict[str, Any] = {
    "dataset": "Cifar10",
    "model": "SimpleCNN",
    "num_clients": 100,
    "num_rounds": 200,
    "num_epochs": 1,
    "batch_size": 64,
    "alpha": 0.1,
    "augmentation": 0,
    "participation_hetero": True,
    "aggregation_weighting": "uniform",
    "local_steps": 8,
}

RT_CFG: dict[str, Any] = {
    "dynamic_type": "real-trace",
    "selection_budget": 6,
    "real_trace_round_seconds": 1200.0,
    "real_trace_min_available_seconds": 200.0,
}

C10_CFG: dict[str, Any] = {
    "dynamic_type": "markov",
    "selection_budget": 10,
}

CAL_ON: dict[str, Any] = {
    "rho_projection": "avail",
    "rho_beta": 0.9,
    "rho_lcb_z": 0.0,
    "rho_redistribute": 0,
    "rho_slack": 0.05,
    "rho_warmup": 40,
    "rho_refresh_mode": "freeze",
}

CAL_OFF: dict[str, Any] = {
    "rho_projection": "none",
}

ARM_SPECS: dict[str, tuple[dict[str, Any], list[int]]] = {
    # Wave 1: calibrated Weighted-MIFA arms
    "wm_apq_cal": (
        {
            **COMMON_BASE, **RT_CFG, **CAL_ON,
            "algorithm": "weighted_mifa_fedavg",
            "selection_strategy": "dpp",
            "dpp_V": 0.1,
            "run_tag": "accs1_wm_bnfix_apq",
        },
        DEV_SEEDS,
    ),
    "wm_cs_cal": (
        {
            **COMMON_BASE, **RT_CFG, **CAL_ON,
            "algorithm": "weighted_mifa_fedavg",
            "selection_strategy": "cs-ucb-q",
            "run_tag": "accs1_wm_bnfix_cs",
        },
        DEV_SEEDS,
    ),
    # Wave 2: Uncalibrated & Random-K baselines under Weighted-MIFA on FLASH
    "wm_dpp_nom": (
        {
            **COMMON_BASE, **RT_CFG, **CAL_OFF,
            "algorithm": "weighted_mifa_fedavg",
            "selection_strategy": "dpp",
            "dpp_V": 0.1,
            "run_tag": "r20_wm_dpp_nom",
        },
        DEV_SEEDS,
    ),
    "wm_cs_nom": (
        {
            **COMMON_BASE, **RT_CFG, **CAL_OFF,
            "algorithm": "weighted_mifa_fedavg",
            "selection_strategy": "cs-ucb-q",
            "run_tag": "r20_wm_cs_nom",
        },
        DEV_SEEDS,
    ),
    "wm_rand": (
        {
            **COMMON_BASE, **RT_CFG,
            "algorithm": "weighted_mifa_fedavg",
            "selection_strategy": "random-k",
            "run_tag": "r20_wm_rand",
        },
        DEV_SEEDS,
    ),
    # Wave 3: Symmetric +/-Cal twins under FedAvg on FLASH & CIFAR-10
    "fa_rt_dpp_nom": (
        {
            **COMMON_BASE, **RT_CFG, **CAL_OFF,
            "algorithm": "fedavg",
            "selection_strategy": "dpp",
            "dpp_V": 0.1,
            "run_tag": "r20_rt_dpp_nom",
        },
        DEV_SEEDS,
    ),
    "fa_rt_dq_cal": (
        {
            **COMMON_BASE, **RT_CFG, **CAL_ON,
            "algorithm": "fedavg",
            "selection_strategy": "dpp",
            "dpp_V": 0.0,
            "run_tag": "r20_rt_dq_cal",
        },
        DEV_SEEDS,
    ),
    "fa_c10_dpp_nom": (
        {
            **COMMON_BASE, **C10_CFG, **CAL_OFF,
            "algorithm": "fedavg",
            "selection_strategy": "dpp",
            "dpp_V": 0.1,
            "run_tag": "r20_c10_dpp_nom",
        },
        DEV_SEEDS,
    ),
}

WAVES = {
    "wave1": ["wm_apq_cal", "wm_cs_cal"],
    "wave2": ["wm_dpp_nom", "wm_cs_nom", "wm_rand"],
    "wave3": ["fa_rt_dpp_nom", "fa_rt_dq_cal", "fa_c10_dpp_nom"],
    "all": [
        "wm_apq_cal", "wm_cs_cal",
        "wm_dpp_nom", "wm_cs_nom", "wm_rand",
        "fa_rt_dpp_nom", "fa_rt_dq_cal", "fa_c10_dpp_nom",
    ],
}


def config_to_cli(cfg: dict[str, Any]) -> list[str]:
    out = []
    for k, v in cfg.items():
        if v is None or v is False:
            continue
        out.append("--" + k)
        if v is not True:
            out.append(str(v))
    return out


def target_csv_path(cfg: dict[str, Any], seed: int) -> Path:
    return CSV_DIR / budget_csv_name(
        cfg["algorithm"],
        cfg["selection_strategy"],
        cfg["run_tag"],
        cfg["dataset"],
        cfg["model"],
        cfg["selection_budget"],
        cfg["dynamic_type"],
        seed,
    )


def run_one_job(arm: str, cfg: dict[str, Any], seed: int, threads_per_worker: int) -> tuple[str, int, str, float]:
    full_cfg = dict(cfg)
    full_cfg["seed"] = seed
    csv_path = target_csv_path(full_cfg, seed)
    if csv_path.exists() and csv_path.stat().st_size > 10_000:
        return (arm, seed, "skipped_exists", 0.0)

    log_path = LOG_DIR / f"{arm}_seed{seed}.log"
    cmd = [sys.executable, str(MAIN_PY), *config_to_cli(full_cfg)]
    env = os.environ.copy()
    t_str = str(threads_per_worker)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = t_str

    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        lf.write(f"arm={arm}\nseed={seed}\nstarted={datetime.now().isoformat(timespec='seconds')}\n")
        lf.write("command=" + subprocess.list2cmdline(cmd) + "\n\n")
        lf.flush()
        res = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
        dt = time.perf_counter() - t0
        lf.write(f"\nreturn_code={res.returncode}\nelapsed_sec={dt:.2f}\n")
    status = "ok" if (res.returncode == 0 and csv_path.exists()) else f"failed_rc{res.returncode}"
    return (arm, seed, status, dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="Training device, e.g. cpu or cuda:0")
    ap.add_argument("--wave", choices=list(WAVES.keys()), default="wave1")
    ap.add_argument("--arms", nargs="+", choices=list(ARM_SPECS.keys()))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    selected_arms = args.arms if args.arms else WAVES[args.wave]

    jobs = []
    for arm in selected_arms:
        cfg, seeds = ARM_SPECS[arm]
        cfg = dict(cfg, cuda=args.device)
        for sd in seeds:
            csv_p = target_csv_path(cfg, sd)
            if csv_p.exists() and csv_p.stat().st_size > 10_000:
                print(f"[EXISTS] {arm} seed={sd} -> {csv_p.name}", flush=True)
            else:
                jobs.append((arm, cfg, sd))

    print(f"Total pending jobs: {len(jobs)} (workers={args.workers}, threads/worker={args.threads})", flush=True)
    if args.dry_run or not jobs:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_batch = time.perf_counter()
    done_cnt = 0
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_map = {
            pool.submit(run_one_job, arm, cfg, sd, args.threads): (arm, sd)
            for (arm, cfg, sd) in jobs
        }
        for fut in as_completed(fut_map):
            arm, sd, status, dt = fut.result()
            done_cnt += 1
            wall = time.perf_counter() - t_batch
            print(
                f"[{done_cnt}/{len(jobs)}] {arm} seed={sd} -> {status} "
                f"(job={dt/60.0:.1f}m, wall={wall/60.0:.1f}m)",
                flush=True,
            )
            if not status.startswith("ok"):
                failures.append((arm, sd, status))

    total_min = (time.perf_counter() - t_batch) / 60.0
    print(f"Batch finished in {total_min:.2f} min. Failures: {len(failures)}", flush=True)
    if failures:
        print("Failed jobs:", failures, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
