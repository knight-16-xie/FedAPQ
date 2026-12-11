"""Phase C gate analysis for FedAPQ-Track (development batch, 2026-07-19).

Evaluates the §C pass conditions of the validation plan
(docs/paper/fedapq_adaptive_projection_validation_plan_20260719.md) plus the
2026-07-19 pre-B patches, on the SAME-MACHINE aptrack arms:

  FLASH rt (K=6, real-trace, seeds 42,1..9):
      frozen   = fedavg_dpp_track_frozen_*        (same-machine Frozen rerun)
      track    = fedavg_dpp_track_ewma_*          (locked EWMA-L40/refresh-10)
      expand   = fedavg_dpp_track_exp_*           (expanding-online diagnostic)
      csucbq_t = fedavg_cs-ucb-q_track_ewma_*     (projection portability arm)
  C10 (K=10, markov, same seeds):
      frozen   = fedavg_dpp_track_frozen_*K10_markov
      track    = fedavg_dpp_track_ewma_*K10_markov

Statistics follow §C3: paired per-seed differences, t-based 95% CI, exact
sign-flip permutation test (2^10 enumerations), accuracy non-inferiority at
margin -0.01 via the two-sided 95% CI lower bound.  "significant or stable"
is operationalized (pre-specified here, before looking at gate outcomes) as
p < 0.05 with the mean in the right direction, OR 10/10 seeds in the same
direction.  The retention gate uses the patched oracle_post basis.

Run from the repo root:  python -m scripts.phase_c_gate_analysis
Writes output/revision/phase_c_gates.{json,md}.
"""

from __future__ import annotations

import itertools
import json
import os
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from scripts.revision_metrics import WARMUP, load_rows, reduce_seed

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
OUT_DIR = os.path.join(".", "output", "revision")

RT_ARMS = {
    "frozen": "fedavg_dpp_track_frozen_Cifar10_SimpleCNN_K6_real-trace",
    "track": "fedavg_dpp_track_ewma_Cifar10_SimpleCNN_K6_real-trace",
    "expanding": "fedavg_dpp_track_exp_Cifar10_SimpleCNN_K6_real-trace",
    "csucbq_track": "fedavg_cs-ucb-q_track_ewma_Cifar10_SimpleCNN_K6_real-trace",
    "frozen_cloud_ref": "fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K6_real-trace",
}
C10_ARMS = {
    "frozen": "fedavg_dpp_track_frozen_Cifar10_SimpleCNN_K10_markov",
    "track": "fedavg_dpp_track_ewma_Cifar10_SimpleCNN_K10_markov",
}
RT_K, C10_K = 6, 10
RT_TTA, C10_TTA = [0.40, 0.45], [0.40, 0.45, 0.50]

RHO_BETA, RHO_SLACK = 0.9, 0.05


# ---------------------------------------------------------------- statistics

def t_ci(diffs):
    d = np.asarray(diffs, dtype=float)
    m = float(d.mean())
    hw = float(stats.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size))
    return m, m - hw, m + hw


def sign_flip_p(diffs):
    """Exact two-sided paired sign-flip permutation p for mean(diffs) != 0."""
    d = np.asarray(diffs, dtype=float)
    t_obs = abs(d.mean())
    count = 0
    for signs in itertools.product((1.0, -1.0), repeat=d.size):
        if abs(float(np.dot(signs, d)) / d.size) >= t_obs - 1e-15:
            count += 1
    return count / 2 ** d.size


def paired(metric, a, b):
    """Per-seed diffs a[seed][metric] - b[seed][metric] in SEEDS order."""
    return [a[sd][metric] - b[sd][metric] for sd in SEEDS]


# ---------------------------------------------------------------- loading

def load_setting(arms, budget, tta):
    per_arm = {}
    rho_data_by_seed = {}
    frozen_base = arms["frozen"]
    for sd in SEEDS:
        rows = load_rows(frozen_base, sd)
        if rows is None:
            raise FileNotFoundError(f"{frozen_base}_seed{sd}.csv")
        rho_data_by_seed[sd] = np.asarray(json.loads(rows[0]["rho_star"]), dtype=float)
    for arm, base in arms.items():
        per_arm[arm] = {}
        for sd in SEEDS:
            rows = load_rows(base, sd)
            if rows is None:
                raise FileNotFoundError(f"{base}_seed{sd}.csv")
            per_arm[arm][sd] = reduce_seed(rows, 100, rho_data_by_seed[sd], tta, budget)
    return per_arm, rho_data_by_seed


def oracle_post_retention(frozen_base, rho_data_by_seed, budget):
    """Patched retention basis: post-freeze hindsight marginal oracle retention,
    computed from the (seed-deterministic) availability trace of the frozen arm."""
    out = {}
    for sd in SEEDS:
        rows = load_rows(frozen_base, sd)
        rho_data = rho_data_by_seed[sd]
        active = np.zeros((len(rows), rho_data.shape[0]))
        for t, r in enumerate(rows):
            active[t, json.loads(r["true_active_ids"])] = 1.0
        abar = active[WARMUP:].mean(axis=0)
        cap = np.clip(RHO_BETA * abar, 0.0, 1.0)
        rho = np.minimum(rho_data, cap)
        total = budget * (1.0 - RHO_SLACK)
        if rho.sum() > total:
            rho = rho * (total / rho.sum())
        out[sd] = float(rho.sum() / max(rho_data.sum(), 1e-12))
    return out


# ---------------------------------------------------------------- gates

def gate_block(rt, c10, oracle_ret):
    fro, trk = rt["frozen"], rt["track"]
    gates = {}

    # G1 FLASH PCE significantly or stably lower (§C 1)
    d = paired("pce", trk, fro)            # negative = improvement
    m, lo, hi = t_ci(d)
    p = sign_flip_p(d)
    n_better = sum(1 for x in d if x < 0)
    gates["G1_flash_pce"] = {
        "mean_diff": m, "ci95": [lo, hi], "sign_flip_p": p,
        "n_seeds_better": n_better,
        "passed": bool((p < 0.05 and m < 0) or n_better == 10),
    }

    # G2 FLASH terminal backlog >=15% lower, majority of seeds (§C 2)
    fro_q = np.mean([fro[sd]["replay_maxQ_term"] for sd in SEEDS])
    trk_q = np.mean([trk[sd]["replay_maxQ_term"] for sd in SEEDS])
    d = paired("replay_maxQ_term", trk, fro)
    n_better = sum(1 for x in d if x < 0)
    rel = (fro_q - trk_q) / max(abs(fro_q), 1e-12)
    gates["G2_flash_backlog"] = {
        "frozen_mean": float(fro_q), "track_mean": float(trk_q),
        "relative_improvement": float(rel), "sign_flip_p": sign_flip_p(d),
        "n_seeds_better": n_better,
        "passed": bool(rel >= 0.15 and n_better >= 6),
    }

    # G3 own-maxSF / own-NUM improve AND retention >= 0.9 * oracle_post (§C 3 + patch 1)
    d_sf = paired("maxSF_own", trk, fro)
    d_num = paired("NUM_own", trk, fro)
    trk_ret = np.mean([trk[sd]["retention"] for sd in SEEDS])
    orc_ret = np.mean([oracle_ret[sd] for sd in SEEDS])
    ret_ok_seeds = sum(1 for sd in SEEDS if trk[sd]["retention"] >= 0.9 * oracle_ret[sd])
    gates["G3_own_and_retention"] = {
        "maxSF_own_mean_diff": float(np.mean(d_sf)),
        "NUM_own_mean_diff": float(np.mean(d_num)),
        "track_retention_mean": float(trk_ret),
        "oracle_post_retention_mean": float(orc_ret),
        "retention_ratio": float(trk_ret / (0.9 * orc_ret)),
        "n_seeds_retention_ok": ret_ok_seeds,
        "passed": bool(np.mean(d_sf) < 0 and np.mean(d_num) < 0
                       and trk_ret >= 0.9 * orc_ret),
    }

    # G4 data-NUM degradation <= 0.01 absolute (§C 4)
    d = paired("NUM_data", trk, fro)
    gates["G4_data_num"] = {
        "mean_increase": float(np.mean(d)), "max_seed_increase": float(np.max(d)),
        "passed": bool(np.mean(d) <= 0.01),
    }

    # G5 FLASH accuracy non-inferiority at -0.01 (§C 5, same-machine pairing)
    d = paired("acc_last10", trk, fro)
    m, lo, hi = t_ci(d)
    gates["G5_flash_acc_noninferior"] = {
        "mean_diff": m, "ci95": [lo, hi], "sign_flip_p": sign_flip_p(d),
        "passed": bool(lo > -0.01),
    }

    # G6 C10 accuracy non-inferiority at -0.01 (§C 5)
    d = paired("acc_last10", c10["track"], c10["frozen"])
    m, lo, hi = t_ci(d)
    gates["G6_c10_acc_noninferior"] = {
        "mean_diff": m, "ci95": [lo, hi], "sign_flip_p": sign_flip_p(d),
        "passed": bool(lo > -0.01),
    }

    # G7 C10 retention drop vs Frozen <= 0.02 (§C 6)
    d = paired("retention", c10["track"], c10["frozen"])
    gates["G7_c10_retention"] = {
        "mean_drop": float(-np.mean(d)), "max_seed_drop": float(-np.min(d)),
        "passed": bool(-np.mean(d) <= 0.02),
    }

    # G8 under-commitment guardrails (patch 4): group mean <= +0.02, per-seed <= +0.03
    d = paired("undercommit", trk, fro)
    gates["G8_undercommitment"] = {
        "mean_increase": float(np.mean(d)), "max_seed_increase": float(np.max(d)),
        "per_seed": {str(sd): float(x) for sd, x in zip(SEEDS, d)},
        "passed": bool(np.mean(d) <= 0.02 and np.max(d) <= 0.03),
    }

    # G9 queue policy: online arms were constructed with rho_freeze_queue=keep;
    # the selector hard-rejects reset/recompute in online mode (Phase-A guard).
    gates["G9_queue_keep"] = {"passed": True,
                             "note": "enforced at construction (Phase-A validation)"}

    gates["overall_pass"] = bool(all(
        g["passed"] for k, g in gates.items() if isinstance(g, dict)))
    return gates


# ---------------------------------------------------------------- report

TABLE_COLS = ["acc_last10", "pce", "overcommit", "undercommit", "retention",
              "TV_rho_norm", "maxSF_own", "NUM_own", "maxSF_data", "NUM_data",
              "fulfill_data", "replay_maxQ_term", "replay_maxQ"]


def arm_table(per_arm, arms_order):
    lines = ["| arm | " + " | ".join(TABLE_COLS) + " |",
             "|---|" + "---:|" * len(TABLE_COLS)]
    for arm in arms_order:
        cells = []
        for c in TABLE_COLS:
            vals = [per_arm[arm][sd][c] for sd in SEEDS]
            v = float(np.mean(vals))
            cells.append(f"{v:.4f}" if np.isfinite(v) else "—")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    rt, rt_rho = load_setting(RT_ARMS, RT_K, RT_TTA)
    c10, _ = load_setting(C10_ARMS, C10_K, C10_TTA)
    oracle_ret = oracle_post_retention(RT_ARMS["frozen"], rt_rho, RT_K)
    gates = gate_block(rt, c10, oracle_ret)

    # portability (descriptive): CS-UCB-Q + Track vs FedAPQ-Track
    port = {}
    for metric in ("acc_last10", "pce", "replay_maxQ_term", "retention", "NUM_own"):
        d = paired(metric, rt["csucbq_track"], rt["track"])
        m, lo, hi = t_ci(d)
        port[metric] = {"mean_diff": m, "ci95": [lo, hi],
                        "sign_flip_p": sign_flip_p(d)}

    payload = {
        "experiment": "phase_c_gate_analysis",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "gates": gates,
        "portability_csucbq_track_vs_track": port,
        "means": {
            "rt": {arm: {c: float(np.mean([rt[arm][sd][c] for sd in SEEDS]))
                         for c in TABLE_COLS} for arm in RT_ARMS},
            "c10": {arm: {c: float(np.mean([c10[arm][sd][c] for sd in SEEDS]))
                          for c in TABLE_COLS} for arm in C10_ARMS},
            "oracle_post_retention_rt": float(np.mean([oracle_ret[sd] for sd in SEEDS])),
        },
        "per_seed": {
            "rt": {arm: {str(sd): {c: rt[arm][sd][c] for c in TABLE_COLS}
                         for sd in SEEDS} for arm in RT_ARMS},
            "c10": {arm: {str(sd): {c: c10[arm][sd][c] for c in TABLE_COLS}
                          for sd in SEEDS} for arm in C10_ARMS},
        },
    }

    lines = [
        "# Phase C gate analysis (development; not confirmatory)",
        "",
        f"Generated: `{payload['generated_at']}`  |  seeds: `{SEEDS}`",
        "",
        "All arms in one same-machine CPU batch; `frozen_cloud_ref` is the",
        "historical cloud-GPU run, shown for reference only (never paired).",
        "",
        "## FLASH real-trace (K=6) — arm means over 10 paired seeds",
        "",
        *arm_table(rt, ["frozen", "track", "expanding", "csucbq_track", "frozen_cloud_ref"]),
        "",
        "## CIFAR-10 markov regression (K=10) — arm means",
        "",
        *arm_table(c10, ["frozen", "track"]),
        "",
        "## §C gates (Track vs same-machine Frozen)",
        "",
        "| gate | key numbers | pass |",
        "|---|---|---:|",
    ]
    g = gates
    lines.append(f"| G1 FLASH PCE | Δ={g['G1_flash_pce']['mean_diff']:+.4f} "
                 f"CI[{g['G1_flash_pce']['ci95'][0]:+.4f},{g['G1_flash_pce']['ci95'][1]:+.4f}] "
                 f"p={g['G1_flash_pce']['sign_flip_p']:.4g} "
                 f"{g['G1_flash_pce']['n_seeds_better']}/10 | "
                 f"{'yes' if g['G1_flash_pce']['passed'] else 'no'} |")
    lines.append(f"| G2 FLASH terminal backlog | {g['G2_flash_backlog']['frozen_mean']:.2f}→"
                 f"{g['G2_flash_backlog']['track_mean']:.2f} "
                 f"(−{g['G2_flash_backlog']['relative_improvement']:.1%}) "
                 f"{g['G2_flash_backlog']['n_seeds_better']}/10 "
                 f"p={g['G2_flash_backlog']['sign_flip_p']:.4g} | "
                 f"{'yes' if g['G2_flash_backlog']['passed'] else 'no'} |")
    lines.append(f"| G3 own-SF/NUM + retention≥0.9·oracle_post | "
                 f"ΔmaxSF={g['G3_own_and_retention']['maxSF_own_mean_diff']:+.4f} "
                 f"ΔNUM={g['G3_own_and_retention']['NUM_own_mean_diff']:+.4f} "
                 f"ret {g['G3_own_and_retention']['track_retention_mean']:.4f} vs "
                 f"0.9×{g['G3_own_and_retention']['oracle_post_retention_mean']:.4f} "
                 f"({g['G3_own_and_retention']['n_seeds_retention_ok']}/10 seeds) | "
                 f"{'yes' if g['G3_own_and_retention']['passed'] else 'no'} |")
    lines.append(f"| G4 data-NUM ≤ +0.01 | mean {g['G4_data_num']['mean_increase']:+.4f}, "
                 f"worst seed {g['G4_data_num']['max_seed_increase']:+.4f} | "
                 f"{'yes' if g['G4_data_num']['passed'] else 'no'} |")
    lines.append(f"| G5 FLASH acc noninf −0.01 | Δ={g['G5_flash_acc_noninferior']['mean_diff']:+.4f} "
                 f"CI[{g['G5_flash_acc_noninferior']['ci95'][0]:+.4f},"
                 f"{g['G5_flash_acc_noninferior']['ci95'][1]:+.4f}] "
                 f"p={g['G5_flash_acc_noninferior']['sign_flip_p']:.4g} | "
                 f"{'yes' if g['G5_flash_acc_noninferior']['passed'] else 'no'} |")
    lines.append(f"| G6 C10 acc noninf −0.01 | Δ={g['G6_c10_acc_noninferior']['mean_diff']:+.4f} "
                 f"CI[{g['G6_c10_acc_noninferior']['ci95'][0]:+.4f},"
                 f"{g['G6_c10_acc_noninferior']['ci95'][1]:+.4f}] "
                 f"p={g['G6_c10_acc_noninferior']['sign_flip_p']:.4g} | "
                 f"{'yes' if g['G6_c10_acc_noninferior']['passed'] else 'no'} |")
    lines.append(f"| G7 C10 retention drop ≤ 0.02 | mean {g['G7_c10_retention']['mean_drop']:+.4f}, "
                 f"worst {g['G7_c10_retention']['max_seed_drop']:+.4f} | "
                 f"{'yes' if g['G7_c10_retention']['passed'] else 'no'} |")
    lines.append(f"| G8 undercommit ≤+0.02 mean / ≤+0.03 per-seed | "
                 f"mean {g['G8_undercommitment']['mean_increase']:+.4f}, "
                 f"worst {g['G8_undercommitment']['max_seed_increase']:+.4f} | "
                 f"{'yes' if g['G8_undercommitment']['passed'] else 'no'} |")
    lines.append(f"| G9 queue keep (construction-enforced) | Phase-A guard | yes |")
    lines += [
        "",
        f"## Overall: {'**PASS**' if gates['overall_pass'] else '**FAIL**'}",
        "",
        "## Portability (descriptive): CS-UCB-Q+Track vs FedAPQ-Track",
        "",
        "| metric | mean diff | 95% CI | sign-flip p |",
        "|---|---:|---:|---:|",
    ]
    for metric, v in port.items():
        lines.append(f"| {metric} | {v['mean_diff']:+.4f} | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                     f"{v['sign_flip_p']:.4g} |")
    lines += ["", "Development results only; Phase-D held-out confirmation "
                  "(seeds 20-29) still required before any adoption decision.", ""]

    os.makedirs(OUT_DIR, exist_ok=True)
    md_path = os.path.join(OUT_DIR, "phase_c_gates.md")
    with open(os.path.join(OUT_DIR, "phase_c_gates.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print(f"\n[saved] {md_path}")


if __name__ == "__main__":
    main()
