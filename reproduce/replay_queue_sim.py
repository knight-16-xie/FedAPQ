#!/usr/bin/env python3
"""Persist Figure 7 trajectories by replaying the ORIGINAL scheduling simulator.

No training is performed and no schematic curves are introduced. All scheduler
classes, scenario construction, RNG seeds, and queue recursion come directly
from scripts/queue_sim.py. Existing results are never overwritten.

Run from any directory:
    python docs/paper/new20261010/replay_queue_sim.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_sim as sim  # noqa: E402

SCENARIOS = ["feasible", "level1", "level2", "level3"]
METRICS = ["qmax_final", "qmax_peak", "slope", "maxSF_adv", "maxSF_nom"]
FORMATS = [".1f", ".1f", ".5f", ".4f", ".4f"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def published_values(path: Path) -> dict:
    """Read the original five rounded metrics for all 20 experiment arms."""
    result = {}
    scenario = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Scenario `"):
            scenario = line.split("`")[1]
        elif line.startswith("| "):
            cells = [part.strip() for part in line.strip("|").split("|")]
            if cells[0] in {cls.name for cls in sim.SCHEDULERS} | {
                "fedapq-cert", "fedapq-lcb", "fedapq-subset", "fedapq-subset-oracle"
            }:
                result[(scenario, cells[0])] = cells[1:]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    expected = published_values(ROOT / "output/revision/queue_sim.md")
    trajectories = {
        "seeds": np.asarray(sim.SEEDS, dtype=int),
        "rounds": np.arange(1, sim.T + 1, dtype=int),
    }
    summary = {
        "origin": "Deterministic replay of scripts/queue_sim.py; training-free simulation",
        "simulator": str((ROOT / "scripts/queue_sim.py").relative_to(ROOT)),
        "simulator_sha256": sha256(ROOT / "scripts/queue_sim.py"),
        "reference_summary": "output/revision/queue_sim.md",
        "reference_summary_sha256": sha256(ROOT / "output/revision/queue_sim.md"),
        "parameters": {
            "T": sim.T, "N": sim.N, "K": sim.K, "W": sim.W,
            "beta": sim.BETA, "delta": sim.DELTA, "seeds": sim.SEEDS,
            "availability_rng_seed": "1000 + seed", "scheduler_rng_seed": "seed",
            "oracle_probe_rng_seed": 7, "oracle_probe_rounds": 50_000,
        },
        "statistics": {
            "qmax_final": "max_i Q_i(T), after the final queue update",
            "qmax_peak": "maximum of max_i Q_i(t) over all 10000 rounds",
            "slope": "np.polyfit on rounds 5001 through 10000, identical to original run()",
            "maxSF_adv": "max_i max(advertised_final_target_i - selection_rate_i, 0)",
            "maxSF_nom": "max_i max(nominal_target_i - selection_rate_i, 0)",
            "ci": "pointwise Student t 95% confidence interval across the 5 independent seeds",
        },
        "arms": [],
        "all_reference_cells_match": True,
    }
    report_lines = [
        "# Figure 7: faithful replay of the original scheduling simulations",
        "",
        f"T={sim.T}, N={sim.N}, K={sim.K}, W={sim.W}, beta={sim.BETA}, "
        f"delta={sim.DELTA}, seeds={sim.SEEDS}.",
        "",
        "Source: `scripts/queue_sim.py`; reference: `output/revision/queue_sim.md`.",
        "All values and curves are simulation output, not neural-network training results.",
    ]
    matched_cells = 0
    for scenario in SCENARIOS:
        report_lines += [
            "", f"## Scenario `{scenario}`", "",
            "| scheduler | Qmax(T) | peak Qmax | slope (last half) | maxSF advertised | maxSF nominal | reference match |",
            "|---|---:|---:|---:|---:|---:|:---:|",
        ]
        scheduler_classes = sim.SCHEDULERS + (
            [sim.FedAPQSubset, sim.FedAPQSubsetOracle] if scenario == "level3"
            else [sim.FedAPQCert, sim.FedAPQLCB]
        )
        for cls in scheduler_classes:
            seed_results = []
            nominal_targets = []
            for seed in sim.SEEDS:
                rng = np.random.default_rng(1000 + seed)
                if scenario == "level3":
                    availability, target, groups = sim.make_level3(rng)
                    if cls is sim.FedAPQSubsetOracle:
                        # Keep original probe construction, horizon and RNG.
                        probe = sim.make_level3(np.random.default_rng(7))[0]
                        supplies = [
                            min(sim.K, int(probe.step()[groups[0]].sum()))
                            for _ in range(50_000)
                        ]
                        cls.oracle_supply = {0: float(np.mean(supplies))}
                else:
                    availability = sim.MarkovAvail(sim.N, rng)
                    target = sim.make_targets(availability.pi, rng, scenario)
                    groups = None
                nominal_targets.append(target.copy())
                result = sim.run(
                    cls, availability, target, np.random.default_rng(seed), groups=groups
                )
                seed_results.append(result)

            key = f"{scenario}__{cls.name}"
            trajectories[key] = np.asarray([result["curve"] for result in seed_results])
            trajectories[f"{key}__nominal_targets"] = np.asarray(nominal_targets)
            aggregate = {
                metric: float(np.mean([result[metric] for result in seed_results]))
                for metric in METRICS
            }
            rounded = [format(aggregate[metric], fmt) for metric, fmt in zip(METRICS, FORMATS)]
            reference = expected.get((scenario, cls.name))
            matches = [value == ref for value, ref in zip(rounded, reference or [])]
            all_match = len(matches) == 5 and all(matches)
            matched_cells += sum(matches)
            summary["all_reference_cells_match"] &= all_match
            summary["arms"].append({
                "scenario": scenario, "scheduler": cls.name, "npz_key": key,
                "mean_metrics": aggregate,
                "per_seed_metrics": [
                    {"seed": seed, **{metric: result[metric] for metric in METRICS}}
                    for seed, result in zip(sim.SEEDS, seed_results)
                ],
                "rounded_metrics": rounded, "reference_rounded_metrics": reference,
                "reference_match": all_match,
            })
            report_lines.append("| " + " | ".join([cls.name] + rounded + [str(all_match)]) + " |")
            print(f"{scenario:8s} {cls.name:23s} reference_match={all_match}", flush=True)

    # Preserve the original proposition-2 check, with its independent RNGs.
    rng = np.random.default_rng(1000)
    availability = sim.MarkovAvail(sim.N, rng)
    target = sim.make_targets(availability.pi, rng, "level1")
    gap = float(np.max(target - availability.pi))
    result = sim.run(sim.DQueue, availability, target, np.random.default_rng(0))
    proposition = (
        f"Proposition-2 check: max_i (rho_i - pi_i) = {gap:.4f}, "
        f"observed Qmax(T)/T = {result['qmax_final'] / sim.T:.4f} "
        f"(theory: >= {gap:.4f})"
    )
    reference_text = (ROOT / "output/revision/queue_sim.md").read_text(encoding="utf-8")
    summary["proposition_2_check"] = {
        "target_minus_true_availability_gap": gap,
        "observed_qmax_over_T": result["qmax_final"] / sim.T,
        "reference_match": proposition in reference_text,
    }
    summary["matched_reference_cells"] = matched_cells
    summary["expected_reference_cells"] = len(expected) * 5
    report_lines += ["", proposition, "", f"Reference comparison: {matched_cells}/{len(expected) * 5} rounded metric cells match."]

    trajectory_file = out_dir / "fig7_queue_trajectories.npz"
    np.savez_compressed(trajectory_file, **trajectories)

    raw_csv = out_dir / "fig7_queue_trajectories.csv"
    with raw_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "scheduler", "seed", "round", "max_queue"])
        for arm in summary["arms"]:
            curves = trajectories[arm["npz_key"]]
            for seed, curve in zip(sim.SEEDS, curves):
                writer.writerows(
                    (arm["scenario"], arm["scheduler"], seed, t, repr(float(value)))
                    for t, value in enumerate(curve, start=1)
                )

    stats_csv = out_dir / "fig7_queue_trajectory_stats.csv"
    critical = float(stats.t.ppf(0.975, len(sim.SEEDS) - 1))
    with stats_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "scheduler", "round", "n_seeds", "mean", "std_ddof1", "ci95_halfwidth", "ci95_lower", "ci95_upper"])
        for arm in summary["arms"]:
            curves = trajectories[arm["npz_key"]]
            means = curves.mean(axis=0)
            sd = curves.std(axis=0, ddof=1)
            hw = critical * sd / np.sqrt(len(sim.SEEDS))
            writer.writerows(
                (arm["scenario"], arm["scheduler"], t, len(sim.SEEDS),
                 repr(float(mean)), repr(float(std)), repr(float(ci)),
                 repr(float(mean - ci)), repr(float(mean + ci)))
                for t, (mean, std, ci) in enumerate(zip(means, sd, hw), start=1)
            )

    summary_csv = out_dir / "fig7_queue_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scenario", "scheduler", "seed"] + METRICS)
        writer.writeheader()
        for arm in summary["arms"]:
            writer.writerows(
                {"scenario": arm["scenario"], "scheduler": arm["scheduler"], **result}
                for result in arm["per_seed_metrics"]
            )
    summary["generated_files"] = {
        file.name: {"bytes": file.stat().st_size, "sha256": sha256(file)}
        for file in [trajectory_file, raw_csv, stats_csv, summary_csv]
    }
    (out_dir / "fig7_queue_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "fig7_queue_summary.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved {len(summary['arms'])} arms x {len(sim.SEEDS)} seeds x {sim.T} rounds to {out_dir}", flush=True)
    if not summary["all_reference_cells_match"] or not summary["proposition_2_check"]["reference_match"]:
        raise SystemExit("ERROR: replay differs from the original published summary; inspect JSON.")


if __name__ == "__main__":
    main()
