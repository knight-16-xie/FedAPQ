"""Experiment 1: zero-GPU prequential audit for adaptive target projection.

This experiment is deliberately training-free.  It reuses the logged FLASH
active sets and selected clients to answer a go/no-go question before the
selector is modified:

    Can a causal, forgetting-aware availability estimate improve next-block
    target calibration without winning merely by collapsing target mass?

The fixed-selection queue results are diagnostics, not algorithm results,
because changing the target sequence would also change future selections in a
real run.  Configuration selection uses only the development seeds and the
prequential projection-calibration error (PCE), never accuracy or backlog.

Run from the repository root with python -m reproduce.analysis.adaptive_projection_trace_eval.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np


N_CLIENTS = 100
N_ROUNDS = 200
WARMUP = 40
PCE_EVALUATION_HORIZON = 10
BUDGET = 6
BETA = 0.9
SLACK = 0.05
EPS = 1e-12
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

OLD_FED = "fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K6_real-trace"
OLD_DATA_DONOR = "fedavg_cs-ucb-q_rp_Cifar10_SimpleCNN_K6_real-trace"
HELDOUT_FED = "fedavg_dpp_rc_ho_Cifar10_SimpleCNN_K6_real-trace"
HELDOUT_DATA_DONOR = "fedavg_cs-ucb-q_rc_ho_Cifar10_SimpleCNN_K6_real-trace"


@dataclass(frozen=True)
class RunData:
    seed: int
    rows: list[dict[str, str]]
    rho_data: np.ndarray
    active: np.ndarray
    selected: np.ndarray
    pi_logged: np.ndarray
    input_files: tuple[Path, Path]


def parse_int_list(value: str) -> list[int]:
    out = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not out:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated integer list")
    if len(out) != len(set(out)):
        raise argparse.ArgumentTypeError(f"duplicate values in '{value}'")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-seeds",
        type=parse_int_list,
        default=parse_int_list("42,1,2,3,4"),
        help="development seeds used to select one EWMA configuration",
    )
    parser.add_argument(
        "--validation-seeds",
        type=parse_int_list,
        default=parse_int_list("5,6,7,8,9,10,11,12,13,14,15,16,17,18,19"),
        help="already-seen seeds used only for internal directional validation",
    )
    parser.add_argument(
        "--effective-windows",
        type=parse_int_list,
        default=parse_int_list("40,80"),
        help="EWMA effective-window candidates; alpha=2/(L+1)",
    )
    parser.add_argument(
        "--refresh-intervals",
        type=parse_int_list,
        default=parse_int_list("10,20"),
        help="target refresh interval candidates",
    )
    parser.add_argument(
        "--output-prefix",
        default="output/revision/adaptive_projection_exp1",
        help="path prefix for .json and .md outputs",
    )
    parser.add_argument(
        "--repo-root",
        default=DEFAULT_REPO_ROOT,
        help=(
            "repository root containing log/csv; defaults to the parent of "
            "the script directory"
        ),
    )
    return parser.parse_args()


def json_array(value: str) -> np.ndarray:
    return np.asarray(json.loads(value), dtype=float)


def json_ids(value: str) -> list[int]:
    return [int(x) for x in json.loads(value)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bases_for_seed(seed: int) -> tuple[str, str]:
    if seed in {42, 1, 2, 3, 4, 5, 6, 7, 8, 9}:
        return OLD_FED, OLD_DATA_DONOR
    if 10 <= seed <= 19:
        return HELDOUT_FED, HELDOUT_DATA_DONOR
    raise ValueError(
        f"seed {seed} is unavailable in Experiment 1; only existing seeds "
        "{42,1,...,19} are allowed so future confirmatory seeds remain unseen"
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["round"]))
    return rows


def load_run(csv_dir: Path, seed: int) -> RunData:
    fed_base, donor_base = bases_for_seed(seed)
    fed_path = csv_dir / f"{fed_base}_seed{seed}.csv"
    donor_path = csv_dir / f"{donor_base}_seed{seed}.csv"
    rows = read_rows(fed_path)
    donor = read_rows(donor_path)

    expected_rounds = list(range(1, N_ROUNDS + 1))
    if [int(row["round"]) for row in rows] != expected_rounds:
        raise ValueError(f"{fed_path.name}: expected rounds 1..{N_ROUNDS}")
    if [int(row["round"]) for row in donor] != expected_rounds:
        raise ValueError(f"{donor_path.name}: expected rounds 1..{N_ROUNDS}")

    active = np.zeros((N_ROUNDS, N_CLIENTS), dtype=float)
    selected = np.zeros((N_ROUNDS, N_CLIENTS), dtype=float)
    pi_logged = np.zeros((N_ROUNDS, N_CLIENTS), dtype=float)
    for t, row in enumerate(rows):
        active_ids = json_ids(row["true_active_ids"])
        selected_ids = json_ids(row["selected_ids"])
        if not set(selected_ids).issubset(active_ids):
            raise ValueError(f"{fed_path.name}: selected client outside active set at round {t + 1}")
        if len(selected_ids) > int(row["budget_K"]):
            raise ValueError(f"{fed_path.name}: budget violation at round {t + 1}")
        active[t, active_ids] = 1.0
        selected[t, selected_ids] = 1.0
        pi_logged[t] = json_array(row["pi_hat"])

    donor_active = [row["true_active_ids"] for row in donor]
    if donor_active != [row["true_active_ids"] for row in rows]:
        raise ValueError(f"seed {seed}: FedAPQ and donor active traces are not paired")

    rho_data = json_array(donor[-1]["rho_star"])
    if rho_data.shape != (N_CLIENTS,):
        raise ValueError(f"{donor_path.name}: rho_data has shape {rho_data.shape}")

    return RunData(
        seed=seed,
        rows=rows,
        rho_data=rho_data,
        active=active,
        selected=selected,
        pi_logged=pi_logged,
        input_files=(fed_path, donor_path),
    )


def project_rho(rho_data: np.ndarray, availability: np.ndarray) -> np.ndarray:
    """Protocol-v2 cap-only projection; no water-filling redistribution."""
    cap = np.clip(BETA * np.asarray(availability, dtype=float), 0.0, 1.0)
    rho = np.minimum(rho_data, cap)
    total = BUDGET * (1.0 - SLACK)
    if rho.sum() > total:
        rho = rho * (total / rho.sum())
    return rho


def refresh_indices(interval: int) -> list[int]:
    # Selector observes and freezes/refreshes at one-based round W.
    start = WARMUP - 1
    return list(range(start, N_ROUNDS, interval))


def frozen_targets(run: RunData) -> np.ndarray:
    targets = np.vstack([json_array(row["rho_star"]) for row in run.rows])
    if targets.shape != (N_ROUNDS, N_CLIENTS):
        raise ValueError(f"seed {run.seed}: malformed logged rho_star history")
    return targets


def expanding_targets(run: RunData, interval: int) -> np.ndarray:
    targets = np.repeat(run.rho_data[None, :], N_ROUNDS, axis=0)
    current = run.rho_data.copy()
    refresh = set(refresh_indices(interval))
    for t in range(N_ROUNDS):
        if t in refresh:
            current = project_rho(run.rho_data, run.pi_logged[t])
        targets[t] = current
    return targets


def ewma_targets(run: RunData, effective_window: int, interval: int) -> np.ndarray:
    if effective_window <= 0:
        raise ValueError("effective_window must be positive")
    alpha = 2.0 / (effective_window + 1.0)
    estimate = np.full(N_CLIENTS, 0.5, dtype=float)
    current = run.rho_data.copy()
    targets = np.empty((N_ROUNDS, N_CLIENTS), dtype=float)
    refresh = set(refresh_indices(interval))
    for t in range(N_ROUNDS):
        estimate = (1.0 - alpha) * estimate + alpha * run.active[t]
        if t in refresh:
            current = project_rho(run.rho_data, estimate)
        targets[t] = current
    return targets


def window_targets(run: RunData, window: int, interval: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be positive")
    current = run.rho_data.copy()
    targets = np.empty((N_ROUNDS, N_CLIENTS), dtype=float)
    refresh = set(refresh_indices(interval))
    for t in range(N_ROUNDS):
        if t in refresh:
            estimate = run.active[max(0, t - window + 1) : t + 1].mean(axis=0)
            current = project_rho(run.rho_data, estimate)
        targets[t] = current
    return targets


def oracle_post_targets(run: RunData) -> np.ndarray:
    availability = run.active[WARMUP:].mean(axis=0)
    oracle = project_rho(run.rho_data, availability)
    targets = np.repeat(run.rho_data[None, :], N_ROUNDS, axis=0)
    targets[WARMUP - 1 :] = oracle
    return targets


def fixed_selection_metrics(
    run: RunData,
    targets: np.ndarray,
    refresh_interval: int,
    evaluation_horizon: int = PCE_EVALUATION_HORIZON,
) -> dict[str, float]:
    post_targets = targets[WARMUP:]
    post_selected = run.selected[WARMUP:]
    rho_bar = post_targets.mean(axis=0)
    x_bar = post_selected.mean(axis=0)
    gap = np.maximum(rho_bar - x_bar, 0.0)
    positive = rho_bar > EPS

    q = np.zeros(N_CLIENTS, dtype=float)
    peak = 0.0
    for rho_t, x_t in zip(targets, run.selected):
        q = np.maximum(0.0, q + rho_t - x_t)
        peak = max(peak, float(q.max()))

    eval_points = []
    pce_values = []
    over_values = []
    under_values = []
    oracle_retention = []
    nominal_mass = max(float(run.rho_data.sum()), EPS)
    # Every strategy is scored on the same grid and prediction horizon.  Using
    # its own refresh interval here would compare different prediction tasks
    # (e.g. a 10-round oracle against a 20-round oracle) when selecting H.
    for t in refresh_indices(evaluation_horizon):
        future = run.active[t + 1 : t + 1 + evaluation_horizon]
        if len(future) != evaluation_horizon:
            continue
        oracle = project_rho(run.rho_data, future.mean(axis=0))
        candidate = targets[t]
        pce_values.append(float(np.abs(candidate - oracle).sum() / nominal_mass))
        over_values.append(float(np.maximum(candidate - oracle, 0.0).sum() / nominal_mass))
        under_values.append(float(np.maximum(oracle - candidate, 0.0).sum() / nominal_mass))
        oracle_retention.append(float(oracle.sum() / nominal_mass))
        eval_points.append(t)

    if not eval_points:
        raise ValueError(
            f"evaluation horizon {evaluation_horizon}: no complete prequential block"
        )

    refresh = refresh_indices(refresh_interval)
    target_deltas = [
        float(np.abs(targets[t] - targets[t - 1]).sum() / nominal_mass)
        for t in refresh
        if t > 0
    ]
    tv_per_refresh = float(np.mean(target_deltas)) if target_deltas else 0.0

    return {
        "target_retention": float(rho_bar.sum() / nominal_mass),
        "maxsf_own": float(gap.max()),
        "num_own": float(gap.sum() / max(float(rho_bar[positive].sum()), EPS)),
        "terminal_maxq": float(q.max()),
        "peak_maxq": peak,
        "pce": float(np.mean(pce_values)),
        "overcommitment": float(np.mean(over_values)),
        "undercommitment": float(np.mean(under_values)),
        "oracle_block_retention": float(np.mean(oracle_retention)),
        "tv_per_refresh": tv_per_refresh,
        "n_eval_blocks": len(eval_points),
    }


def mean_metrics(per_seed: dict[int, dict[str, float]]) -> dict[str, float]:
    keys = next(iter(per_seed.values())).keys()
    return {
        key: float(np.mean([metrics[key] for metrics in per_seed.values()]))
        for key in keys
    }


def evaluate_strategy(
    runs: dict[int, RunData],
    seeds: Iterable[int],
    target_builder,
    refresh_interval: int,
) -> dict[str, object]:
    per_seed: dict[int, dict[str, float]] = {}
    for seed in seeds:
        targets = target_builder(runs[seed])
        per_seed[seed] = fixed_selection_metrics(
            runs[seed], targets, refresh_interval, PCE_EVALUATION_HORIZON
        )
    return {
        "mean": mean_metrics(per_seed),
        "per_seed": {str(seed): metrics for seed, metrics in per_seed.items()},
    }


def relative_improvement(baseline: float, candidate: float) -> float:
    return float((baseline - candidate) / max(abs(baseline), EPS))


def gate_summary(
    frozen: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, object]:
    pce_improvement = relative_improvement(frozen["pce"], candidate["pce"])
    over_improvement = relative_improvement(
        frozen["overcommitment"], candidate["overcommitment"]
    )
    backlog_improvement = relative_improvement(
        frozen["terminal_maxq"], candidate["terminal_maxq"]
    )
    oracle_retention_ratio = candidate["target_retention"] / max(
        candidate["oracle_block_retention"], EPS
    )
    undercommitment_increase = candidate["undercommitment"] - frozen["undercommitment"]

    checks = {
        "pce_improvement_ge_15pct": pce_improvement >= 0.15,
        "overcommitment_improvement_ge_20pct": over_improvement >= 0.20,
        "retention_ge_90pct_oracle": oracle_retention_ratio >= 0.90,
        "undercommitment_increase_le_0.02": undercommitment_increase <= 0.02,
        "terminal_backlog_improvement_ge_10pct": backlog_improvement >= 0.10,
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "effects": {
            "pce_relative_improvement": pce_improvement,
            "overcommitment_relative_improvement": over_improvement,
            "terminal_backlog_relative_improvement": backlog_improvement,
            "candidate_to_oracle_retention_ratio": oracle_retention_ratio,
            "undercommitment_absolute_increase": undercommitment_increase,
        },
    }


def fmt(value: float) -> str:
    if not math.isfinite(value):
        return "—"
    return f"{value:.4f}"


def report_table(results: dict[str, dict[str, object]], names: list[str]) -> list[str]:
    columns = [
        "pce",
        "overcommitment",
        "undercommitment",
        "target_retention",
        "oracle_block_retention",
        "maxsf_own",
        "num_own",
        "terminal_maxq",
        "peak_maxq",
        "tv_per_refresh",
    ]
    lines = [
        "| strategy | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name in names:
        mean = results[name]["mean"]
        lines.append(
            f"| {name} | " + " | ".join(fmt(float(mean[col])) for col in columns) + " |"
        )
    return lines


def build_markdown(payload: dict[str, object]) -> str:
    chosen = payload["selection"]["chosen_strategy"]
    interval = int(payload["selection"]["refresh_interval"])
    frozen_name = f"frozen_H{interval}"
    dev_results = payload["results"]["development"]
    val_results = payload["results"]["validation"]
    display_names = [frozen_name, chosen, f"expanding_H{interval}", f"window40_H{interval}", "oracle_post"]

    lines = [
        "# Adaptive projection Experiment 1: zero-GPU prequential audit",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "Status: **diagnostic only; fixed-selection counterfactual, not a training result**.",
        "",
        "## Locked protocol",
        "",
        f"- Development seeds: `{payload['protocol']['dev_seeds']}`",
        f"- Internal-validation seeds: `{payload['protocol']['validation_seeds']}`",
        f"- Effective-window candidates: `{payload['protocol']['effective_windows']}`",
        f"- Refresh candidates: `{payload['protocol']['refresh_intervals']}`",
        f"- Common PCE evaluation horizon: `{payload['protocol']['pce_evaluation_horizon']}` rounds.",
        f"- Code SHA-256: `{payload['code']['sha256']}`",
        "- Selection criterion: minimum mean development PCE among EWMA candidates only.",
        "- Accuracy and backlog are not used for configuration selection.",
        "",
        "## Selected candidate",
        "",
        f"`{chosen}`",
        "",
        "## Development results",
        "",
        *report_table(dev_results, display_names),
        "",
        "## Internal-validation results",
        "",
        *report_table(val_results, display_names),
        "",
        "## Provisional gates",
        "",
    ]
    for split in ("development", "validation"):
        gate = payload["gates"][split]
        lines.append(f"### {split}: {'PASS' if gate['passed'] else 'FAIL'}")
        lines.append("")
        lines.append("| check | pass |")
        lines.append("|---|---:|")
        for key, passed in gate["checks"].items():
            lines.append(f"| {key} | {'yes' if passed else 'no'} |")
        lines.append("")
        lines.append("Effects: `" + json.dumps(gate["effects"], ensure_ascii=False) + "`")
        lines.append("")

    overall = payload["gates"]["overall_provisional_pass"]
    lines.extend(
        [
            "## Provisional decision",
            "",
            ("**PASS** — implementation Phase A may proceed."
             if overall
             else "**FAIL** — do not implement/promote FedAPQ-Track until the failed guardrails are resolved."),
            "",
            "This decision is pre-implementation and does not authorize formal adoption. Training development and a new held-out confirmation are still required.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    csv_dir = repo_root / "log" / "csv"
    dev_seeds = list(args.dev_seeds)
    validation_seeds = list(args.validation_seeds)
    if set(dev_seeds) & set(validation_seeds):
        raise ValueError("development and validation seed lists must be disjoint")
    all_seeds = dev_seeds + validation_seeds

    runs = {seed: load_run(csv_dir, seed) for seed in all_seeds}
    effective_windows = sorted(args.effective_windows)
    refresh_intervals = sorted(args.refresh_intervals)

    results: dict[str, dict[str, dict[str, object]]] = {
        "development": {},
        "validation": {},
    }
    for split, seeds in (("development", dev_seeds), ("validation", validation_seeds)):
        split_results = results[split]
        split_results["oracle_post"] = evaluate_strategy(
            runs, seeds, oracle_post_targets, refresh_intervals[0]
        )
        for interval in refresh_intervals:
            split_results[f"frozen_H{interval}"] = evaluate_strategy(
                runs, seeds, frozen_targets, interval
            )
            split_results[f"expanding_H{interval}"] = evaluate_strategy(
                runs,
                seeds,
                lambda run, interval=interval: expanding_targets(run, interval),
                interval,
            )
            split_results[f"window40_H{interval}"] = evaluate_strategy(
                runs,
                seeds,
                lambda run, interval=interval: window_targets(run, 40, interval),
                interval,
            )
            for window in effective_windows:
                name = f"ewma_L{window}_H{interval}"
                split_results[name] = evaluate_strategy(
                    runs,
                    seeds,
                    lambda run, window=window, interval=interval: ewma_targets(
                        run, window, interval
                    ),
                    interval,
                )

    ewma_candidates = [
        f"ewma_L{window}_H{interval}"
        for interval in refresh_intervals
        for window in effective_windows
    ]
    # Locked tie-break (2026-07-19 patch 3): min development PCE, then lower
    # target total variation, then SLOWER refresh (larger interval).
    chosen = min(
        ewma_candidates,
        key=lambda name: (
            results["development"][name]["mean"]["pce"],
            results["development"][name]["mean"]["tv_per_refresh"],
            -int(name.rsplit("H", 1)[1]),
        ),
    )
    chosen_interval = int(chosen.rsplit("H", 1)[1])
    frozen_name = f"frozen_H{chosen_interval}"

    dev_gate = gate_summary(
        results["development"][frozen_name]["mean"],
        results["development"][chosen]["mean"],
    )
    validation_gate = gate_summary(
        results["validation"][frozen_name]["mean"],
        results["validation"][chosen]["mean"],
    )

    inputs = []
    for seed in all_seeds:
        for path in runs[seed].input_files:
            inputs.append(
                {
                    "seed": seed,
                    "path": str(path.relative_to(repo_root)),
                    "sha256": sha256(path),
                }
            )

    payload: dict[str, object] = {
        "experiment": "adaptive_projection_exp1_zero_gpu_prequential_audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "dev_seeds": dev_seeds,
            "validation_seeds": validation_seeds,
            "effective_windows": effective_windows,
            "refresh_intervals": refresh_intervals,
            "pce_evaluation_horizon": PCE_EVALUATION_HORIZON,
            "pce_evaluation_grid": (
                "common 10-round grid from warmup for every refresh candidate"
            ),
            "warmup": WARMUP,
            "beta": BETA,
            "slack": SLACK,
            "budget": BUDGET,
            "ewma_alpha_rule": "2/(effective_window+1)",
            "configuration_selection": "minimum development PCE among EWMA candidates",
            "undercommitment_guardrail": "candidate - frozen <= 0.02 normalized target mass",
            "fixed_selection_warning": True,
        },
        "code": {
            "script": str(Path(__file__).resolve().relative_to(repo_root)),
            "sha256": sha256(Path(__file__).resolve()),
        },
        "selection": {
            "chosen_strategy": chosen,
            "refresh_interval": chosen_interval,
            "development_pce": results["development"][chosen]["mean"]["pce"],
        },
        "results": results,
        "gates": {
            "development": dev_gate,
            "validation": validation_gate,
            "overall_provisional_pass": bool(dev_gate["passed"] and validation_gate["passed"]),
        },
        "inputs": inputs,
    }

    output_prefix = Path(args.output_prefix)
    if not output_prefix.is_absolute():
        output_prefix = repo_root / output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    md_path = output_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_markdown(payload), encoding="utf-8")

    print("=" * 72)
    print("Adaptive projection Experiment 1: zero-GPU prequential audit")
    print("=" * 72)
    print("Chosen on development PCE:", chosen)
    print("Development gate:", "PASS" if dev_gate["passed"] else "FAIL")
    print("Validation gate:", "PASS" if validation_gate["passed"] else "FAIL")
    print(
        "Overall provisional gate:",
        "PASS" if payload["gates"]["overall_provisional_pass"] else "FAIL",
    )
    print("Saved:", json_path)
    print("Saved:", md_path)


if __name__ == "__main__":
    main()
