"""Tests for the revision Tier-C selector flags:
certificate-guided subset caps, freeze-time queue policies, and the
projection layer running behind CS-UCB-Q (fair-battlefield arm)."""

import types

import numpy as np

from fedapq.selection.selector import (
    CSUCBQSelector,
    DriftPlusPenaltySelector,
    apply_prefix_cert_caps,
    _prefix_supplies,
)


def make_args(**over):
    base = dict(
        seed=0,
        num_clients=6,
        selection_budget=2,
        rho_projection="avail",
        rho_beta=0.9,
        rho_slack=0.05,
        rho_warmup=5,
        rho_refresh_mode="freeze",
        rho_lcb_z=0.0,
        rho_redistribute=0,
        dpp_V=0.0,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def drive(selector, rounds, active_sets):
    """Run observe/select/update cycles with scripted active sets."""
    n = selector.num_clients
    for t in range(1, rounds + 1):
        active = active_sets(t)
        inactive = sorted(set(range(n)) - set(active))
        selector.observe(active, inactive, t)
        sel = selector.select(active, t)
        selector.update(sel, {int(i): 1.0 for i in sel}, t)
    return selector


# ---------------------------------------------------------------------------
# certificate caps
# ---------------------------------------------------------------------------

def test_prefix_supplies_matches_direct_dp():
    pis = [0.2, 0.5, 0.9, 0.4]
    K = 2
    out = _prefix_supplies(pis, K)
    # direct enumeration for the full prefix
    from itertools import product
    exp = 0.0
    for bits in product([0, 1], repeat=len(pis)):
        p = np.prod([pi if b else 1 - pi for pi, b in zip(pis, bits)])
        exp += p * min(K, sum(bits))
    assert abs(out[-1] - exp) < 1e-9


def test_cert_caps_identity_when_feasible():
    pi = np.array([0.9, 0.9, 0.9, 0.9])
    rho = np.array([0.1, 0.1, 0.1, 0.1])
    out = apply_prefix_cert_caps(rho, pi, budget=2, beta=0.9)
    assert np.allclose(out, rho)


def test_cert_caps_enforce_prefix_constraints_and_never_increase():
    rng = np.random.default_rng(3)
    pi = rng.uniform(0.05, 0.95, size=12)
    rho = rng.uniform(0.0, 0.6, size=12)
    K, beta = 3, 0.9
    out = apply_prefix_cert_caps(rho, pi, budget=K, beta=beta)
    assert np.all(out <= rho + 1e-12)
    for order in (np.argsort(pi), np.argsort(-(out / (pi + 1e-9)))):
        demand = np.cumsum(out[order])
        supply = beta * _prefix_supplies(pi[order], K)
        assert np.all(demand <= supply + 1e-9)


# ---------------------------------------------------------------------------
# freeze-time queue policies
# ---------------------------------------------------------------------------

def all_active(t):
    return list(range(6))


def test_freeze_queue_keep_is_default_and_nonzero():
    sel = DriftPlusPenaltySelector(make_args())
    sel.set_client_data_sizes([100, 1, 1, 1, 1, 1])  # skew -> deficits build
    drive(sel, 6, all_active)
    assert sel.rho_frozen
    assert sel.Q.max() > 0.0


def test_freeze_queue_reset_zeroes_at_freeze():
    args = make_args(rho_freeze_queue="reset", rho_warmup=5)
    sel = DriftPlusPenaltySelector(args)
    sel.set_client_data_sizes([100, 1, 1, 1, 1, 1])
    # rounds 1..4: warm-up accumulates deficits; round 5 observe() freezes
    for t in range(1, 5):
        sel.observe(all_active(t), [], t)
        s = sel.select(all_active(t), t)
        sel.update(s, {int(i): 1.0 for i in s}, t)
    assert sel.Q.max() > 0.0
    sel.observe(all_active(5), [], 5)  # freeze happens here
    assert sel.rho_frozen and sel.Q.max() == 0.0


def test_freeze_queue_recompute_replays_history():
    args = make_args(rho_freeze_queue="recompute", rho_warmup=5)
    sel = DriftPlusPenaltySelector(args)
    sel.set_client_data_sizes([100, 1, 1, 1, 1, 1])
    xs = []
    for t in range(1, 5):
        sel.observe(all_active(t), [], t)
        s = sel.select(all_active(t), t)
        x = np.zeros(6)
        x[s] = 1.0
        xs.append(x)
        sel.update(s, {int(i): 1.0 for i in s}, t)
    sel.observe(all_active(5), [], 5)  # freeze + recompute
    Q = np.zeros(6)
    for x in xs:
        Q = np.maximum(0.0, Q + sel.rho_star - x)
    assert np.allclose(sel.Q, Q)


# ---------------------------------------------------------------------------
# fair-battlefield: CS-UCB-Q behind the projection layer
# ---------------------------------------------------------------------------

def test_csucbq_projection_caps_rho_star():
    args = make_args(rho_warmup=10)
    sel = CSUCBQSelector(args)
    sel.set_client_data_sizes([100, 1, 1, 1, 1, 1])
    # client 0 is online only 20% of rounds -> its cap must bite.
    # Drive exactly rho_warmup rounds so the estimator state still matches
    # the freeze-time snapshot used by the projection.
    def some_active(t):
        base = [1, 2, 3, 4, 5]
        return base + ([0] if t % 5 == 0 else [])
    drive(sel, 10, some_active)
    assert sel.rho_frozen
    pi_hat = sel._pi_hat_for_projection()
    assert np.all(sel.rho_star <= 0.9 * pi_hat + 1e-9)
    assert sel.rho_star[0] < sel.rho_data[0]  # the infeasible promise was cut


def test_csucbq_freeze_reset_zeroes_virtual_queue():
    args = make_args(rho_warmup=5, rho_freeze_queue="reset")
    sel = CSUCBQSelector(args)
    sel.set_client_data_sizes([100, 1, 1, 1, 1, 1])
    for t in range(1, 5):
        sel.observe(all_active(t), [], t)
        s = sel.select(all_active(t), t)
        sel.update(s, {int(i): 1.0 for i in s}, t)
    assert sel.D.max() > 0.0
    sel.observe(all_active(5), [], 5)
    assert sel.D.max() == 0.0
