"""Revision analysis (2026-07): offline re-analysis of the formal protocol-v2 CSVs.

Produces, per setting (CIFAR-10 / CIFAR-100 / FLASH real-trace), for every arm:

  A0  sanity check      : accuracy / Jain / shortfall reproduced against Tab.3-4;
  A1  queue replay      : deficit/virtual-queue backlog replayed from selected_ids
                          + per-round rho_star (fills CS-UCB-Q's missing backlog);
  A2  target-normalized : Jain over xbar_i/rho_i (own + data target), Jain over
      fairness            xbar_i/avail_i, satisfaction CV, total weighted shortfall;
  A3  paired tests      : FedAPQ vs dqueue / CS-UCB-Q / F3AST paired diff, 95% CI,
                          two-sided p, sign counts (acc, Jain, J_norm);
  A4  projection        : target retention ratio, capped-client fraction, L1/Linf
      transparency        distortion; FLASH shortfall decomposition (target
                          lowering vs scheduling improvement);
  A5  time-to-accuracy  : first round whose trailing-5 mean acc crosses thresholds;
                          mean round wall seconds;
  A6  95% CIs           : mean +/- t-based 95% CI for all headline metrics;
  A7  adaptive targets  : Phase-A locked semantics for time-varying targets --
                          own-target metrics use the post-warmup average
                          bar_rho (NOT the final-round target), plus target
                          total variation and the causal prequential
                          projection-calibration error (PCE) on the common
                          10-round grid locked in Experiment 1.  Frozen runs
                          are bit-for-bit unchanged because their post-warmup
                          target is constant.

Everything is computed from ./log/csv per-round records; no training is re-run.
Run from the repo root:  python -m reproduce.analysis.revision_metrics
Writes markdown + json to ./output/revision/.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

from fedapq.selection.selector import project_rho  # cap-only projection (redistribute=False)

csv.field_size_limit(10_000_000)

CSV_DIR = os.path.join(".", "log", "csv")
OUT_DIR = os.path.join(".", "output", "revision")
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
WARMUP = 40  # protocol-v2 freeze round W; rates measured on rounds > W

SETTINGS = {
    "c10": {
        "num_clients": 100,
        "K": 10,
        "tta_thresholds": [0.40, 0.45, 0.50],
        "arms": {
            "random-k": "fedavg_random-k_rp_Cifar10_SimpleCNN_K10_markov",
            "loss-k": "fedavg_loss-k_rp_Cifar10_SimpleCNN_K10_markov",
            "aoi-k": "fedavg_aoi-k_rp_Cifar10_SimpleCNN_K10_markov",
            "dqueue": "fedavg_deficit-queue_rp_Cifar10_SimpleCNN_K10_markov",
            "f3ast": "fedavg_f3ast_rp_Cifar10_SimpleCNN_K10_markov",
            "cs-ucb-q": "fedavg_cs-ucb-q_rp_Cifar10_SimpleCNN_K10_markov",
            # rc1 fair battlefield: CS-UCB-Q behind the SAME projection layer.
            # NOTE: rc1 arms were trained locally (CPU) while the rp arms ran
            # on the cloud GPU; selection-layer metrics are hardware-robust,
            # accuracy comparisons across the two carry a hardware caveat.
            "cs-ucb-q+proj": "fedavg_cs-ucb-q_rc_proj_Cifar10_SimpleCNN_K10_markov",
            "FedAPQ": "fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K10_markov",
        },
    },
    "c100": {
        "num_clients": 100,
        "K": 10,
        "tta_thresholds": [0.20, 0.25, 0.28],
        "arms": {
            "random-k": "fedavg_random-k_rp_Cifar100_ResNet10_K10_markov",
            "dqueue": "fedavg_deficit-queue_rp_Cifar100_ResNet10_K10_markov",
            "f3ast": "fedavg_f3ast_rp_Cifar100_ResNet10_K10_markov",
            "cs-ucb-q": "fedavg_cs-ucb-q_rp_Cifar100_ResNet10_K10_markov",
            "FedAPQ": "fedavg_dpp_rp_v01_Cifar100_ResNet10_K10_markov",
        },
    },
    "rt": {
        "num_clients": 100,
        "K": 6,
        "tta_thresholds": [0.40, 0.45],
        "arms": {
            "random-k": "fedavg_random-k_rp_Cifar10_SimpleCNN_K6_real-trace",
            "dqueue": "fedavg_deficit-queue_rp_Cifar10_SimpleCNN_K6_real-trace",
            "f3ast": "fedavg_f3ast_rp_Cifar10_SimpleCNN_K6_real-trace",
            "cs-ucb-q": "fedavg_cs-ucb-q_rp_Cifar10_SimpleCNN_K6_real-trace",
            "cs-ucb-q+proj": "fedavg_cs-ucb-q_rc_proj_Cifar10_SimpleCNN_K6_real-trace",
            "FedAPQ": "fedavg_dpp_rp_v01_Cifar10_SimpleCNN_K6_real-trace",
        },
    },
    # rc5 held-out confirmation batch: NEW seeds 10-19, all three arms run in
    # the same local batch (no cross-hardware confound within this setting).
    # Descriptives only here; the preregistered primary test lives in
    # reproduce/analysis/rc5_confirmatory.py.
    "rt_ho": {
        "num_clients": 100,
        "K": 6,
        "seeds": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        "tta_thresholds": [0.40, 0.45],
        "arms": {
            "dqueue": "fedavg_deficit-queue_rc_ho_Cifar10_SimpleCNN_K6_real-trace",
            "cs-ucb-q": "fedavg_cs-ucb-q_rc_ho_Cifar10_SimpleCNN_K6_real-trace",
            "FedAPQ": "fedavg_dpp_rc_ho_Cifar10_SimpleCNN_K6_real-trace",
        },
    },
}

# arm used to recover rho_data for arms that do not log rho_star (random-k):
RHO_DATA_DONOR = "dqueue"
# queue arms whose replayed backlog is the method's actual internal state:
QUEUE_ARMS = {"dqueue", "cs-ucb-q", "cs-ucb-q+proj", "FedAPQ"}
PAIRED_BASELINES = ["dqueue", "cs-ucb-q", "cs-ucb-q+proj", "f3ast"]

EPS = 1e-12


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_rows(base: str, seed: int):
    path = os.path.join(CSV_DIR, f"{base}_seed{seed}.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["round"]))
    return rows


def jain(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0 or np.sum(v ** 2) <= EPS:
        return float("nan")
    return float(v.sum() ** 2 / (v.size * np.sum(v ** 2)))


def mean_ci(vals):
    """(mean, half-width of t-based 95% CI, sd) over seeds."""
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float("nan"), float("nan")
    hw = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return float(v.mean()), hw, float(v.std(ddof=1))


# --------------------------------------------------------------------------
# per-seed reduction
# --------------------------------------------------------------------------

def replay_queue(rows, num_clients):
    """Replay Q(t+1) = [Q(t) + rho_star(t) - x(t)]_+ from the logged trajectory.

    Uses each round's own rho_star column, so the warm-up (rho_data) -> frozen
    (projected) switch is reproduced exactly. This is the same recursion for
    the deficit queue (dqueue / FedAPQ) and CS-UCB-Q's virtual queue D.
    Returns (peak_maxQ, last10_mean_maxQ, terminal_maxQ, per_round_maxQ).
    NOTE: the published Table 4 backlog column (42.8 / 23.9) uses the
    TERMINAL definition (final-round max_i Q_i(T), mean over seeds).
    """
    Q = np.zeros(num_clients)
    per_round_max = []
    for r in rows:
        rho_json = r.get("rho_star", "")
        if not rho_json:
            return float("nan"), float("nan"), float("nan"), []
        rho = np.asarray(json.loads(rho_json), dtype=float)
        x = np.zeros(num_clients)
        x[json.loads(r["selected_ids"])] = 1.0
        Q = np.maximum(0.0, Q + rho - x)
        per_round_max.append(float(Q.max()))
    pm = np.asarray(per_round_max)
    return float(pm.max()), float(pm[-10:].mean()), float(pm[-1]), per_round_max


RHO_BETA = 0.9   # availability-cap margin used by the formal protocol
RHO_SLACK = 0.05  # budget slack delta: sum(rho) <= K*(1-delta)
PCE_EVAL_HORIZON = 10  # Experiment-1 locked common evaluation grid/horizon


def rho_star_history(rows, rho_data):
    """Per-round rho_star vectors; rows without the column fall back to rho_data."""
    hist = []
    for r in rows:
        s = r.get("rho_star", "")
        hist.append(np.asarray(json.loads(s), dtype=float) if s else np.asarray(rho_data, dtype=float))
    return hist


def bar_rho_from_rows(rows, rho_data, warmup=WARMUP):
    """Post-warmup time-averaged target bar_rho (Phase-A locked semantics).

    When the post-warmup target is constant (all frozen runs), the constant
    vector itself is returned, so the legacy final-round convention and
    bar_rho coincide exactly (bitwise regression guarantee).  Online runs get
    the true time average: the final-round target can no longer rewrite the
    whole horizon (Phase-A unit test 7).
    """
    hist = rho_star_history(rows, rho_data)
    post = [rho for r, rho in zip(rows, hist) if int(r["round"]) > warmup]
    if not post:
        return np.asarray(rho_data, dtype=float)
    last = post[-1]
    if all(np.array_equal(rho, last) for rho in post):
        return last
    return np.mean(np.stack(post, axis=0), axis=0)


def target_total_variation(rows, rho_data):
    """TV_rho = sum_t ||rho(t) - rho(t-1)||_1 over the full logged trajectory."""
    hist = rho_star_history(rows, rho_data)
    return float(sum(np.abs(cur - prev).sum() for prev, cur in zip(hist[:-1], hist[1:])))


def prequential_calibration(rows, rho_data, budget,
                            warmup=WARMUP, horizon=PCE_EVAL_HORIZON):
    """Experiment-1 PCE from a run log: candidate target at each common-grid
    round vs the hindsight block oracle built from the NEXT `horizon` rounds
    only (causal; the oracle is never available to the algorithm)."""
    nan = {"pce": float("nan"), "overcommit": float("nan"),
           "undercommit": float("nan"), "oracle_block_ret": float("nan")}
    if any(int(r["round"]) != t + 1 for t, r in enumerate(rows)):
        return nan
    rho_data = np.asarray(rho_data, dtype=float)
    hist = rho_star_history(rows, rho_data)
    active = np.zeros((len(rows), rho_data.shape[0]))
    for t, r in enumerate(rows):
        active[t, json.loads(r["true_active_ids"])] = 1.0
    nominal = max(float(rho_data.sum()), EPS)
    total = budget * (1.0 - RHO_SLACK)
    pce, over, under, oret = [], [], [], []
    for t0 in range(warmup - 1, len(rows), horizon):
        future = active[t0 + 1: t0 + 1 + horizon]
        if len(future) != horizon:
            continue
        cap = RHO_BETA * future.mean(axis=0)
        oracle = project_rho(rho_data, cap, total, redistribute=False)
        cand = hist[t0]
        pce.append(float(np.abs(cand - oracle).sum() / nominal))
        over.append(float(np.maximum(cand - oracle, 0.0).sum() / nominal))
        under.append(float(np.maximum(oracle - cand, 0.0).sum() / nominal))
        oret.append(float(oracle.sum() / nominal))
    if not pce:
        return nan
    return {"pce": float(np.mean(pce)), "overcommit": float(np.mean(over)),
            "undercommit": float(np.mean(under)), "oracle_block_ret": float(np.mean(oret))}


def pi_hat_at_freeze(rows, warmup=WARMUP):
    """pi_hat column at the freeze round (projection input), if logged."""
    for r in rows:
        if int(r["round"]) == warmup:
            s = r.get("pi_hat", "")
            return np.asarray(json.loads(s), dtype=float) if s else None
    return None


def reduce_seed(rows, num_clients, rho_data, tta_thresholds, budget, warmup=WARMUP):
    """Reduce one (arm, seed) run to scalar metrics."""
    out = {}
    acc = np.asarray([float(r["total_acc"]) for r in rows])
    out["acc_last10"] = float(acc[-10:].mean())
    out["jain_final"] = float(rows[-1]["sel_rate_jain"])
    # published Tab.3/4 convention: mean of the last-10 cumulative-Jain values
    out["jain_last10"] = float(np.mean([float(r["sel_rate_jain"]) for r in rows[-10:]]))
    out["wall_s"] = float(np.mean([float(r["round_wall_seconds"]) for r in rows]))

    # trailing-5 moving average for time-to-accuracy
    trail = np.convolve(acc, np.ones(5) / 5.0, mode="valid")  # index i -> round i+5
    for thr in tta_thresholds:
        hit = np.nonzero(trail >= thr)[0]
        out[f"tta_{thr:g}"] = float(hit[0] + 5) if hit.size else float("nan")

    post = [r for r in rows if int(r["round"]) > warmup]
    T = len(post)
    sel = np.zeros(num_clients)
    avail = np.zeros(num_clients)
    for r in post:
        sel[json.loads(r["selected_ids"])] += 1.0
        avail[json.loads(r["true_active_ids"])] += 1.0
    xbar = sel / T
    abar = avail / T
    out["_xbar"] = xbar
    out["_abar"] = abar

    # Phase-A locked semantics: time-varying targets are scored by their
    # post-warmup average bar_rho.  Frozen runs are unchanged (constant target
    # short-circuits to the exact frozen vector inside bar_rho_from_rows).
    rho_own = bar_rho_from_rows(rows, rho_data, warmup)
    out["_rho_own"] = rho_own

    for tag, rho in (("own", rho_own), ("data", rho_data)):
        gap = np.maximum(rho - xbar, 0.0)
        out[f"maxSF_{tag}"] = float(gap.max())
        out[f"unmet_{tag}"] = float(gap.sum())
        pos = rho > EPS
        # normalized unmet mass: scale-free primary fulfillment endpoint
        out[f"NUM_{tag}"] = float(gap.sum() / max(rho[pos].sum(), EPS))
        ratio = xbar[pos] / rho[pos]
        # capped fulfillment Jain (primary uniformity-of-fulfillment measure):
        # capping at 1 removes the over-service blow-up (ratios reach 85-224
        # on FLASH), which otherwise conflates unmet promises with
        # over-service. The uncapped variant is kept ONLY as a
        # proportional-tracking sensitivity metric.
        out[f"Jcap_{tag}"] = jain(np.minimum(ratio, 1.0))
        out[f"Jnorm_{tag}"] = jain(ratio)
        out[f"satCV_{tag}"] = float(ratio.std() / (ratio.mean() + EPS))
        out[f"fulfill_{tag}"] = float(
            np.sum(np.minimum(xbar[pos], rho[pos])) / np.sum(rho[pos])
        )

    ok = abar > EPS
    out["Jain_availnorm"] = jain(xbar[ok] / abar[ok])

    # projection transparency (identical to rho_data for unprojected arms).
    # Separate the two mechanisms: the uniform budget rescale multiplies every
    # target by the same factor, whereas an availability cap pushes a client's
    # ratio rho_own/rho_data strictly below that common factor.
    out["retention"] = float(rho_own.sum() / max(rho_data.sum(), EPS))
    capped = rho_own < rho_data - 1e-9
    out["capped_frac"] = float(capped.mean())
    # cap-binding = Level-I violation: the nominal target exceeds the
    # availability cap beta*pi_hat estimated at the freeze round. This is
    # robust to the 4-decimal rounding of the logged rho_star column.
    pi_hat = pi_hat_at_freeze(rows)
    if pi_hat is not None:
        cap = RHO_BETA * pi_hat
        cap_binding = rho_data > cap + 1e-6
        out["cap_binding_frac"] = float(cap_binding.mean())
        out["budget_scale"] = float(
            rho_own.sum() / max(np.minimum(rho_data, cap).sum(), EPS))
    else:
        cap_binding = capped
        out["cap_binding_frac"] = float("nan")
        out["budget_scale"] = float("nan")
    out["dist_L1"] = float(np.abs(rho_data - rho_own).sum())
    out["dist_Linf"] = float(np.abs(rho_data - rho_own).max())
    out["_capped_mask"] = cap_binding

    # A7 adaptive-target diagnostics (identical for frozen runs; informative
    # for rho_refresh_mode=online arms)
    out["TV_rho"] = target_total_variation(rows, rho_data)
    out["TV_rho_norm"] = out["TV_rho"] / max(float(np.asarray(rho_data).sum()), EPS)
    out.update(prequential_calibration(rows, rho_data, budget, warmup))

    # queue replay (A1)
    (out["replay_maxQ"], out["replay_maxQ_last10"],
     out["replay_maxQ_term"], _) = replay_queue(rows, num_clients)
    # validation against logged selector.Q where present
    logged = [float(r["max_Q"]) for r in rows if r.get("max_Q") not in ("", "nan")]
    out["logged_maxQ"] = float(np.max(logged)) if logged else float("nan")
    return out


# --------------------------------------------------------------------------
# main per-setting analysis
# --------------------------------------------------------------------------

SCALARS = [
    "acc_last10", "jain_final", "jain_last10", "maxSF_own", "maxSF_data",
    "unmet_own", "unmet_data", "NUM_own", "NUM_data", "Jcap_own", "Jcap_data",
    "Jnorm_own", "Jnorm_data", "satCV_data",
    "fulfill_own", "fulfill_data", "Jain_availnorm", "retention",
    "capped_frac", "cap_binding_frac", "budget_scale", "dist_L1",
    "dist_Linf", "replay_maxQ", "replay_maxQ_last10", "replay_maxQ_term",
    "logged_maxQ", "wall_s",
    "TV_rho", "TV_rho_norm", "pce", "overcommit", "undercommit",
    "oracle_block_ret",
]


def analyze_setting(name: str, cfg: dict, lines: list):
    N = cfg["num_clients"]
    seeds = cfg.get("seeds", SEEDS)
    lines.append(f"\n\n# Setting `{name}`  (N={N}, K={cfg['K']}, seeds={seeds})\n")

    # rho_data per seed from the donor arm's first round
    rho_data_by_seed = {}
    for sd in seeds:
        rows = load_rows(cfg["arms"][RHO_DATA_DONOR], sd)
        if rows is None:
            print(f"[{name}] missing donor CSV for seed {sd}", file=sys.stderr)
            continue
        rho_data_by_seed[sd] = np.asarray(json.loads(rows[0]["rho_star"]), dtype=float)

    per_arm = {}       # arm -> {metric: [per-seed values]}
    per_seed_raw = {}  # arm -> {seed: full dict incl. arrays}
    for arm, base in cfg["arms"].items():
        vals = defaultdict(list)
        raw = {}
        for sd in seeds:
            rows = load_rows(base, sd)
            if rows is None or sd not in rho_data_by_seed:
                print(f"[{name}/{arm}] missing seed {sd}", file=sys.stderr)
                continue
            m = reduce_seed(rows, N, rho_data_by_seed[sd], cfg["tta_thresholds"], cfg["K"])
            raw[sd] = m
            for k, v in m.items():
                if not k.startswith("_"):
                    vals[k].append(v)
        per_arm[arm] = vals
        per_seed_raw[arm] = raw

    # ---- headline table with CIs -------------------------------------------
    lines.append("## Headline metrics (mean +/- 95% CI over paired seeds)\n")
    cols = ["acc_last10", "maxSF_own", "maxSF_data", "NUM_data",
            "Jcap_own", "jain_last10", "replay_maxQ_term"]
    lines.append("| arm | " + " | ".join(cols) + " |")
    lines.append("|---|" + "---:|" * len(cols))
    for arm, vals in per_arm.items():
        cells = []
        for c in cols:
            m, hw, _ = mean_ci(vals.get(c, []))
            cells.append(f"{m:.4f} ± {hw:.4f}" if np.isfinite(hw) else
                         (f"{m:.4f}" if np.isfinite(m) else "—"))
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    # secondary table
    lines.append("\n## Secondary metrics\n")
    cols2 = ["unmet_own", "unmet_data", "NUM_own", "Jcap_data", "Jnorm_own",
             "Jnorm_data", "fulfill_data", "retention", "cap_binding_frac",
             "dist_L1", "dist_Linf", "replay_maxQ", "wall_s"]
    lines.append("| arm | " + " | ".join(cols2) + " |")
    lines.append("|---|" + "---:|" * len(cols2))
    for arm, vals in per_arm.items():
        cells = []
        for c in cols2:
            m, _, _ = mean_ci(vals.get(c, []))
            cells.append(f"{m:.4f}" if np.isfinite(m) else "—")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    # A7 adaptive-target diagnostics
    lines.append("\n## A7 adaptive-target diagnostics (bar_rho; PCE on the common 10-round grid)\n")
    cols3 = ["retention", "TV_rho", "TV_rho_norm", "pce", "overcommit",
             "undercommit", "oracle_block_ret"]
    lines.append("| arm | " + " | ".join(cols3) + " |")
    lines.append("|---|" + "---:|" * len(cols3))
    for arm, vals in per_arm.items():
        cells = []
        for c in cols3:
            m, _, _ = mean_ci(vals.get(c, []))
            cells.append(f"{m:.4f}" if np.isfinite(m) else "—")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    # queue replay validation
    lines.append("\n## A1 queue-replay validation (replayed vs logged max_Q)\n")
    for arm in QUEUE_ARMS & set(per_arm):
        r, _, _ = mean_ci(per_arm[arm].get("replay_maxQ", []))
        l, _, _ = mean_ci(per_arm[arm].get("logged_maxQ", []))
        note = "(no logged Q — replay fills the gap)" if not np.isfinite(l) else ""
        lines.append(f"- {arm}: replayed {r:.2f} vs logged {l if np.isfinite(l) else float('nan'):.2f} {note}")

    # ---- time-to-accuracy ---------------------------------------------------
    lines.append("\n## A5 time-to-accuracy (rounds; trailing-5 mean crossing)\n")
    tta_cols = [f"tta_{thr:g}" for thr in cfg["tta_thresholds"]]
    lines.append("| arm | " + " | ".join(tta_cols) + " | never-reached |")
    lines.append("|---|" + "---:|" * (len(tta_cols) + 1))
    for arm, vals in per_arm.items():
        cells, censored = [], 0
        for c in tta_cols:
            v = vals.get(c, [])
            censored += sum(1 for x in v if not np.isfinite(x))
            m, hw, _ = mean_ci(v)
            cells.append(f"{m:.0f} ± {hw:.0f}" if np.isfinite(hw) else
                         (f"{m:.0f}" if np.isfinite(m) else "—"))
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {censored} |")

    # ---- paired tests: FedAPQ vs baselines ----------------------------------
    lines.append("\n## A3 paired FedAPQ-vs-baseline tests (per-seed differences)\n")
    lines.append("| baseline | metric | mean diff | 95% CI | p (two-sided) | sign (+/-) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for base_arm in PAIRED_BASELINES:
        if base_arm not in per_seed_raw or "FedAPQ" not in per_seed_raw:
            continue
        common = sorted(set(per_seed_raw["FedAPQ"]) & set(per_seed_raw[base_arm]),
                        key=seeds.index)
        for metric in ["acc_last10", "maxSF_own", "NUM_data", "Jcap_own",
                       "jain_last10"]:
            a = np.asarray([per_seed_raw["FedAPQ"][sd][metric] for sd in common])
            b = np.asarray([per_seed_raw[base_arm][sd][metric] for sd in common])
            d = a - b
            m, hw, _ = mean_ci(d)
            try:
                p = float(stats.ttest_rel(a, b).pvalue)
            except Exception:
                p = float("nan")
            pos, neg = int((d > 0).sum()), int((d < 0).sum())
            lines.append(
                f"| {base_arm} | {metric} | {m:+.4f} | [{m-hw:+.4f}, {m+hw:+.4f}] "
                f"| {p:.4g} | {pos}/{neg} |")

    # ---- A4 shortfall decomposition (projection arms) -----------------------
    if "FedAPQ" in per_seed_raw and "dqueue" in per_seed_raw:
        lines.append("\n## A4 shortfall decomposition: FedAPQ vs dqueue on capped clients\n")
        rows_out = []
        for sd in sorted(set(per_seed_raw["FedAPQ"]) & set(per_seed_raw["dqueue"]),
                         key=seeds.index):
            fa, dq = per_seed_raw["FedAPQ"][sd], per_seed_raw["dqueue"][sd]
            capped = fa["_capped_mask"]
            if not capped.any():
                continue
            rows_out.append({
                "seed": sd,
                "capped_n": int(capped.sum()),
                "xbar_capped_FedAPQ": float(fa["_xbar"][capped].mean()),
                "xbar_capped_dqueue": float(dq["_xbar"][capped].mean()),
                "unmet_data_FedAPQ": fa["unmet_data"],
                "unmet_data_dqueue": dq["unmet_data"],
            })
        if rows_out:
            ks = [k for k in rows_out[0] if k != "seed"]
            lines.append("| seed | " + " | ".join(ks) + " |")
            lines.append("|---|" + "---:|" * len(ks))
            for r in rows_out:
                lines.append(f"| {r['seed']} | " +
                             " | ".join(f"{r[k]:.4f}" if isinstance(r[k], float)
                                        else str(r[k]) for k in ks) + " |")
            agg = {k: float(np.mean([r[k] for r in rows_out])) for k in ks}
            lines.append("| **mean** | " +
                         " | ".join(f"{agg[k]:.4f}" for k in ks) + " |")
        else:
            lines.append("(no capped clients in this setting)")

    return {arm: {k: v for k, v in vals.items()} for arm, vals in per_arm.items()}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = ["# Revision offline re-analysis (protocol-v2 CSVs)",
             f"seeds={SEEDS}, warmup W={WARMUP}"]
    dump = {}
    for name, cfg in SETTINGS.items():
        dump[name] = analyze_setting(name, cfg, lines)
    report = "\n".join(lines)
    md_path = os.path.join(OUT_DIR, "revision_metrics.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(OUT_DIR, "revision_metrics.json"), "w") as f:
        json.dump(dump, f, indent=1)
    print(report)
    print(f"\n[saved] {md_path}")


if __name__ == "__main__":
    main()
