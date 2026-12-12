"""Phase B: zero-GPU production-code audit for FedAPQ-Track (locked EWMA-L40/H10).

Two deliverables, both required before any Phase-C GPU training:

1. EQUIVALENCE REPLAY.  The Experiment-1 verdict was produced by an inline
   EWMA implementation inside reproduce/analysis/adaptive_projection_trace_eval.py.
   Phase A implemented the production path (fedapq/selection/availability_estimator
   + selector._refresh_rho_star).  This audit drives the REAL production
   selector over the same 20 logged FLASH seeds and requires the resulting
   per-round target sequences to match the Experiment-1 targets bit-for-bit.
   Any mismatch is an implementation drift and stops Phase B.

2. JOINT-SUPPLY DECOMPOSITION (plan §B2 arm 6 / §B pass condition 7).
   Hindsight marginal-oracle targets are projected once more onto the
   REALIZED prefix-family subset supply
       sum_{i in prefix} rho_i <= beta * avg_t min(K, |A_t ∩ prefix|)
   (pi-ascending and rho/pi-descending families, mirroring the production
   certificate caps but with realized rather than model-based supply).  The
   remaining backlog gap between the marginal oracle and this joint-supply
   oracle is the Level-III component that NO marginal tracker (frozen or
   EWMA) can remove; it must be reported, never claimed as solved.

Everything is computed from logged traces; no training and no selection
changes.  Run from the repository root:

    python -m reproduce.analysis.phase_b_track_audit
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reproduce.analysis.adaptive_projection_trace_eval import (
    BETA,
    BUDGET,
    N_CLIENTS,
    N_ROUNDS,
    WARMUP,
    ewma_targets,
    fixed_selection_metrics,
    frozen_targets,
    load_run,
    oracle_post_targets,
)
from fedapq.selection.selector import DriftPlusPenaltySelector

DEV_SEEDS = [42, 1, 2, 3, 4]
VALIDATION_SEEDS = list(range(5, 20))
TRACK_WINDOW = 40   # locked candidate: EWMA effective window L=40
TRACK_REFRESH = 10  # locked candidate: refresh interval H=10
EPS = 1e-12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 1) equivalence replay: production selector vs Experiment-1 inline targets
# ---------------------------------------------------------------------------

def production_track_targets(run) -> np.ndarray:
    """Drive the REAL production selector (observe -> refresh) over the logged
    availability trace and record rho_star exactly as main.py would use it."""
    args = SimpleNamespace(
        seed=int(run.seed),
        num_clients=N_CLIENTS,
        num_rounds=N_ROUNDS,
        selection_budget=BUDGET,
        selection_strategy="dpp",
        dpp_V=0.1,
        rho_projection="avail",
        rho_beta=BETA,
        rho_slack=0.05,
        rho_warmup=WARMUP,
        rho_refresh=TRACK_REFRESH,
        rho_refresh_mode="online",
        rho_freeze_queue="keep",
        rho_lcb_z=0.0,
        rho_estimator="ewma-occupancy",
        rho_effective_window=TRACK_WINDOW,
    )
    sel = DriftPlusPenaltySelector(args)
    # inject the logged nominal targets (set_client_data_sizes semantics)
    sel.rho_data = run.rho_data.copy()
    sel.rho_star = run.rho_data.copy()
    targets = np.empty((N_ROUNDS, N_CLIENTS), dtype=float)
    for t in range(N_ROUNDS):
        active_ids = np.nonzero(run.active[t] == 1.0)[0]
        inactive_ids = np.nonzero(run.active[t] == 0.0)[0]
        sel.observe(active_ids, inactive_ids, round=t + 1)
        targets[t] = sel.rho_star
    return targets


# ---------------------------------------------------------------------------
# 2) realized prefix-family joint-supply oracle
# ---------------------------------------------------------------------------

def realized_prefix_supply(active_post: np.ndarray, order: np.ndarray) -> np.ndarray:
    """beta * avg_t min(K, |A_t ∩ prefix_m|) for every prefix of `order`."""
    cum = np.cumsum(active_post[:, order], axis=1)
    return BETA * np.minimum(cum, BUDGET).mean(axis=0)


def joint_supply_project(rho_start: np.ndarray, abar: np.ndarray,
                         active_post: np.ndarray, passes: int = 3) -> np.ndarray:
    """Scale violated prefixes down onto the realized subset supply (mirrors
    fedapq.selection.selector.apply_prefix_cert_caps, with realized supply)."""
    rho = np.asarray(rho_start, dtype=float).copy()
    for _ in range(max(1, passes)):
        changed = False
        for family in ("pi-asc", "ratio-desc"):
            for _inner in range(len(rho)):
                if family == "pi-asc":
                    order = np.argsort(abar, kind="stable")
                else:
                    order = np.argsort(-(rho / (abar + 1e-9)), kind="stable")
                supply = realized_prefix_supply(active_post, order)
                demand = np.cumsum(rho[order])
                viol = np.nonzero(demand > supply + 1e-12)[0]
                if not viol.size:
                    break
                m = int(viol[0]) + 1
                idx = order[:m]
                rho[idx] *= supply[m - 1] / max(demand[m - 1], 1e-12)
                changed = True
        if not changed:
            break
    return rho


def worst_prefix_slack(rho: np.ndarray, abar: np.ndarray,
                       active_post: np.ndarray) -> float:
    """min over both prefix families of (realized supply - demand)."""
    worst = np.inf
    for family in ("pi-asc", "ratio-desc"):
        if family == "pi-asc":
            order = np.argsort(abar, kind="stable")
        else:
            order = np.argsort(-(rho / (abar + 1e-9)), kind="stable")
        supply = realized_prefix_supply(active_post, order)
        demand = np.cumsum(rho[order])
        worst = min(worst, float((supply - demand).min()))
    return worst


def oracle_joint_targets(run) -> tuple[np.ndarray, np.ndarray]:
    """Marginal hindsight oracle further capped by realized joint supply."""
    active_post = run.active[WARMUP:]
    abar = active_post.mean(axis=0)
    marginal_vec = oracle_post_targets(run)[-1]
    joint_vec = joint_supply_project(marginal_vec, abar, active_post)
    targets = np.repeat(run.rho_data[None, :], N_ROUNDS, axis=0)
    targets[WARMUP - 1:] = joint_vec
    return targets, joint_vec


# ---------------------------------------------------------------------------
# per-seed audit
# ---------------------------------------------------------------------------

def audit_seed(run) -> dict:
    e1 = ewma_targets(run, TRACK_WINDOW, TRACK_REFRESH)
    prod = production_track_targets(run)
    bitwise_equal = bool(np.array_equal(prod, e1))
    max_abs_diff = float(np.max(np.abs(prod - e1)))

    active_post = run.active[WARMUP:]
    abar = active_post.mean(axis=0)
    frozen = frozen_targets(run)
    op = oracle_post_targets(run)
    oj, oj_vec = oracle_joint_targets(run)

    arms = {"frozen": frozen, "track": e1, "oracle_post": op, "oracle_joint": oj}
    queue = {}
    for name, targets in arms.items():
        m = fixed_selection_metrics(run, targets, TRACK_REFRESH)
        queue[name] = {
            "target_retention": m["target_retention"],
            "terminal_maxq": m["terminal_maxq"],
            "peak_maxq": m["peak_maxq"],
        }

    slack_vectors = {
        "rho_data": run.rho_data,
        "frozen": frozen[-1],
        "track_bar": e1[WARMUP:].mean(axis=0),
        "oracle_post": op[-1],
        "oracle_joint": oj_vec,
    }
    slack = {name: worst_prefix_slack(vec, abar, active_post)
             for name, vec in slack_vectors.items()}

    return {
        "equivalence": {"bitwise_equal": bitwise_equal, "max_abs_diff": max_abs_diff},
        "queue": queue,
        "worst_prefix_slack": slack,
        "level3_terminal_gap": queue["oracle_post"]["terminal_maxq"]
        - queue["oracle_joint"]["terminal_maxq"],
    }


def split_means(per_seed: dict[int, dict]) -> dict:
    out = {"queue": {}, "worst_prefix_slack": {}, "level3_terminal_gap": 0.0}
    seeds = list(per_seed)
    for arm in per_seed[seeds[0]]["queue"]:
        out["queue"][arm] = {
            k: float(np.mean([per_seed[s]["queue"][arm][k] for s in seeds]))
            for k in per_seed[seeds[0]]["queue"][arm]
        }
    for vec in per_seed[seeds[0]]["worst_prefix_slack"]:
        out["worst_prefix_slack"][vec] = float(
            np.mean([per_seed[s]["worst_prefix_slack"][vec] for s in seeds]))
    out["level3_terminal_gap"] = float(
        np.mean([per_seed[s]["level3_terminal_gap"] for s in seeds]))
    return out


def build_markdown(payload: dict) -> str:
    lines = [
        "# Phase B audit: production equivalence + joint-supply decomposition",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "Locked candidate: `EWMA-L40 / refresh-10`; fixed-selection counterfactual, not a training result.",
        "",
        "## 1) Production-code equivalence replay",
        "",
        f"- Seeds bitwise-equal to Experiment-1 targets: "
        f"**{payload['equivalence']['n_equal']}/{payload['equivalence']['n_total']}**",
        f"- Max |diff| across all seeds/rounds/clients: `{payload['equivalence']['max_abs_diff']:.3e}`",
        "",
    ]
    for split in ("development", "validation"):
        m = payload["results"][split]
        lines += [f"## 2) Joint-supply decomposition — {split}", ""]
        lines.append("| arm | retention | terminal maxQ | peak maxQ |")
        lines.append("|---|---:|---:|---:|")
        for arm in ("frozen", "track", "oracle_post", "oracle_joint"):
            q = m["queue"][arm]
            lines.append(
                f"| {arm} | {q['target_retention']:.4f} | "
                f"{q['terminal_maxq']:.4f} | {q['peak_maxq']:.4f} |")
        lines.append("")
        lines.append("| target vector | mean worst prefix-family slack |")
        lines.append("|---|---:|")
        for vec, val in m["worst_prefix_slack"].items():
            lines.append(f"| {vec} | {val:+.4f} |")
        lines.append("")
        lines.append(
            f"Level-III terminal-backlog gap (oracle_post − oracle_joint): "
            f"`{m['level3_terminal_gap']:.4f}`")
        lines.append("")
    lines += [
        "## Verdict",
        "",
        ("**PASS** — production Track path reproduces the Experiment-1 targets "
         "bit-for-bit; the joint-supply (Level-III) component is quantified above "
         "and remains outside the scope of marginal tracking."
         if payload["passed"]
         else "**FAIL** — production targets diverge from Experiment 1; do not "
              "proceed to Phase C until the drift is explained and fixed."),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    csv_dir = repo_root / "log" / "csv"
    all_seeds = DEV_SEEDS + VALIDATION_SEEDS
    runs = {seed: load_run(csv_dir, seed) for seed in all_seeds}

    per_seed = {seed: audit_seed(runs[seed]) for seed in all_seeds}
    n_equal = sum(per_seed[s]["equivalence"]["bitwise_equal"] for s in all_seeds)
    max_diff = max(per_seed[s]["equivalence"]["max_abs_diff"] for s in all_seeds)

    payload = {
        "experiment": "phase_b_production_equivalence_and_joint_supply",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "locked_candidate": {"estimator": "ewma-occupancy",
                             "effective_window": TRACK_WINDOW,
                             "refresh": TRACK_REFRESH},
        "code": {
            "phase_b_script_sha256": sha256(Path(__file__).resolve()),
            "trace_eval_script_sha256": sha256(
                repo_root / "scripts" / "adaptive_projection_trace_eval.py"),
        },
        "equivalence": {"n_equal": int(n_equal), "n_total": len(all_seeds),
                        "max_abs_diff": float(max_diff)},
        "results": {
            "development": split_means({s: per_seed[s] for s in DEV_SEEDS}),
            "validation": split_means({s: per_seed[s] for s in VALIDATION_SEEDS}),
        },
        "per_seed": {str(s): per_seed[s] for s in all_seeds},
        "passed": bool(n_equal == len(all_seeds)),
    }

    out_prefix = repo_root / "output" / "revision" / "phase_b_track_audit"
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_prefix.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_prefix.with_suffix(".md").write_text(build_markdown(payload), encoding="utf-8")

    print("=" * 72)
    print("Phase B audit: production equivalence + joint-supply decomposition")
    print("=" * 72)
    print(f"Equivalence: {n_equal}/{len(all_seeds)} seeds bitwise equal "
          f"(max |diff| {max_diff:.3e})")
    for split in ("development", "validation"):
        m = payload["results"][split]
        q = m["queue"]
        print(f"[{split}] terminal maxQ: frozen {q['frozen']['terminal_maxq']:.2f} "
              f"-> track {q['track']['terminal_maxq']:.2f} "
              f"-> oracle_post {q['oracle_post']['terminal_maxq']:.2f} "
              f"-> oracle_joint {q['oracle_joint']['terminal_maxq']:.2f} "
              f"(Level-III gap {m['level3_terminal_gap']:.2f})")
    print("Verdict:", "PASS" if payload["passed"] else "FAIL")
    print("Saved:", out_prefix.with_suffix(".json"))
    print("Saved:", out_prefix.with_suffix(".md"))


if __name__ == "__main__":
    main()
