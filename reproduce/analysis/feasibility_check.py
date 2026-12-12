"""Checkable feasibility certificate for target rates under independent
two-state Markov availability (paper Sec. 5 / Appendix).

The exact capacity region requires sum_{i in S} rho_i <= E[min(K, |A ∩ S|)]
for every S. Under Assumption 1 the stationary joint law is a product of
Bernoulli(pi_i), so E[min(K, |A ∩ S|)] is a Poisson-binomial functional,
computable exactly by DP. Checking all 2^N subsets is hopeless, but the
binding families in practice are the low-availability prefixes: sort clients
by pi ascending and check every prefix, plus the high-target prefixes
(sorted by rho descending). This yields a *certificate* (necessary checks
passed) rather than a proof of membership; a failed check is a definite
infeasibility witness for that subset.

Usage:
    from reproduce.analysis.feasibility_check import check_certificate
    ok, report = check_certificate(rho, pi, K)
"""

from __future__ import annotations

import numpy as np


def expected_min_k(pis, K) -> float:
    """E[min(K, X)] with X = sum of independent Bernoulli(pi) (exact DP)."""
    pmf = np.zeros(len(pis) + 1)
    pmf[0] = 1.0
    for p in pis:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    ks = np.minimum(np.arange(len(pmf)), K)
    return float(np.sum(pmf * ks))


FAMILIES = {
    "pi-ascending":   lambda rho, pi: np.argsort(pi, kind="stable"),
    "rho-descending": lambda rho, pi: np.argsort(-rho, kind="stable"),
    # 外审2/3 增补：最可能成为瓶颈的另外两族
    "gap-descending":   lambda rho, pi: np.argsort(-(rho - pi), kind="stable"),
    "ratio-descending": lambda rho, pi: np.argsort(-(rho / (pi + 1e-9)), kind="stable"),
}


def check_certificate(rho, pi, K, margin=0.0):
    """Check prefix families of practically binding subsets.

    Families: pi ascending, rho descending, (rho - pi) descending,
    rho/pi descending. Returns (all_ok, violations). A violated prefix is a
    definite infeasibility WITNESS; passing certifies only the CHECKED
    families, not full capacity-region membership.
    """
    rho = np.asarray(rho, dtype=float)
    pi = np.asarray(pi, dtype=float)
    violations = []
    for fam, orderer in FAMILIES.items():
        order = orderer(rho, pi)
        r_sorted = rho[order]
        p_sorted = pi[order]
        csum = 0.0
        for m in range(1, len(rho) + 1):
            csum += r_sorted[m - 1]
            rhs = expected_min_k(p_sorted[:m], K)
            if csum > rhs - margin + 1e-12:
                violations.append((fam, m, round(csum, 4), round(rhs, 4)))
                break  # first violated prefix in this family is enough
    return (len(violations) == 0), violations


def check_certificate_hp(rho, pi_hat, n_obs, K, alpha=0.05, margin=0.0):
    """High-probability variant with strictly scoped semantics.

    Builds a JOINT lower confidence band on the availabilities (Bonferroni
    across the N clients: per-client one-sided level alpha/N via a normal
    approximation with n_obs effective observations each), then runs the
    prefix-family check against the pessimistic availabilities.

    If it passes, the valid claim is:
        "With probability >= 1 - alpha, ALL capacity constraints in the
         CHECKED families hold."
    It does NOT establish Pr(rho in Lambda) >= 1 - alpha: subsets outside
    the checked families remain unverified (reviewer-3 item 12 scoping).
    """
    from scipy.stats import norm

    pi_hat = np.asarray(pi_hat, dtype=float)
    n = np.maximum(np.asarray(n_obs, dtype=float), 1.0)
    z = norm.ppf(1.0 - alpha / len(pi_hat))
    pi_lcb = np.clip(pi_hat - z * np.sqrt(pi_hat * (1 - pi_hat) / n), 1e-6, 1.0)
    ok, viol = check_certificate(rho, pi_lcb, K, margin=margin)
    return ok, viol, pi_lcb


if __name__ == "__main__":
    import csv as _csv
    import json as _json
    import os as _os

    # Self-check on the M3 pilot: unprojected data targets should FAIL the
    # certificate (known infeasible Intermittent clients), projected targets
    # should PASS.
    CSV_DIR = _os.path.join(".", "log", "csv")
    K = 10
    for name, base in (
        ("dqueue (unprojected)", "fedavg_deficit-queue_n100_h200_K10_markov"),
        ("FedAPQ (projected)", "fedavg_dpp_apq_n100_h200_K10_markov"),
    ):
        path = _os.path.join(CSV_DIR, f"{base}_seed42.csv")
        rows = list(_csv.DictReader(open(path)))
        rho = np.asarray(_json.loads(rows[-1]["rho_star"]), dtype=float)
        pi = np.asarray(_json.loads(rows[-1]["pi_hat"]), dtype=float)
        ok, viol = check_certificate(rho, pi, K)
        print(f"{name:24s} certificate {'PASS' if ok else 'FAIL'} {viol[:2]}")
