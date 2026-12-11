"""Unit tests for the FedAPQ selection layer.

Run from the repo root:
    python -m selection.test_projection
or  python -m pytest selection/

Covers:
  (a) project_rho feasibility: caps, budget sum, degenerate cases;
  (b) water-filling redistribution semantics;
  (c) regression: DriftPlusPenaltySelector with V=0 and rho_projection=none
      reproduces DeficitQueueSelector's selection sequence exactly;
  (d) availability projection drives deficit-queue targets into the feasible
      region (no unbounded queue for low-availability clients).
"""

from types import SimpleNamespace

import numpy as np

from selection.selector import (
    DeficitQueueSelector,
    DriftPlusPenaltySelector,
    project_rho,
)


def _args(**overrides):
    base = dict(
        seed=42,
        num_clients=6,
        num_rounds=80,
        selection_budget=2,
        selection_strategy="dpp",
        dpp_V=0.0,
        rho_projection="none",
        rho_beta=1.0,
        rho_slack=0.0,
        rho_warmup=5,
        rho_refresh=1,
        rho_refresh_mode="online",
        rho_lcb_z=1.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------- project_rho

def test_projection_respects_caps_and_budget():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(2, 30)
        target = rng.random(n)
        cap = rng.random(n)
        total = float(rng.random() * n)
        rho = project_rho(target, cap, total)
        assert np.all(rho >= -1e-12), "negative rate"
        assert np.all(rho <= cap + 1e-9), "cap violated"
        assert rho.sum() <= total + 1e-6, "budget violated"
    print("[ok] projection feasible on 200 random instances")


def test_projection_scales_down_when_infeasible():
    target = np.array([0.9, 0.9, 0.9])
    cap = np.ones(3)
    rho = project_rho(target, cap, total=1.5)
    assert np.allclose(rho.sum(), 1.5, atol=1e-9)
    # proportional scaling keeps relative shares
    assert np.allclose(rho, rho[0]), "uniform targets must stay uniform"
    print("[ok] proportional scale-down when capped targets exceed budget")


def test_projection_identity_when_fully_feasible():
    target = np.array([0.3, 0.2, 0.1])
    cap = np.ones(3)
    rho = project_rho(target, cap, total=2.0, redistribute=False)
    assert np.allclose(rho, target), "feasible targets must pass through"
    print("[ok] identity when targets already feasible (no redistribution)")


def test_projection_waterfills_surplus():
    # client 0 capped hard by availability; surplus flows to 1 and 2
    target = np.array([0.8, 0.4, 0.4])
    cap = np.array([0.2, 1.0, 1.0])
    rho = project_rho(target, cap, total=1.6)
    assert abs(rho[0] - 0.2) < 1e-9, "capped client pinned at cap"
    assert rho[1] > 0.4 and rho[2] > 0.4, "surplus redistributed"
    assert rho.sum() <= 1.6 + 1e-9
    assert abs(rho[1] - rho[2]) < 1e-9, "equal targets get equal surplus"
    print("[ok] water-filling redistributes surplus under caps")


# ------------------------------------------------- V=0 regression vs MaxWeight

def _run_selection_loop(selector, num_rounds=60, num_clients=6, seed=7):
    """Simulate a Markov availability process and drive the selector lifecycle."""
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 2, size=num_clients)
    picks = []
    for r in range(1, num_rounds + 1):
        # sticky availability chain
        flip = rng.random(num_clients) < 0.2
        state = np.where(flip, 1 - state, state)
        if state.sum() == 0:
            state[rng.integers(num_clients)] = 1
        active = np.flatnonzero(state == 1)
        inactive = np.flatnonzero(state == 0)
        selector.observe(active, inactive, round=r)
        sel = selector.select(active, round=r)
        losses = {int(i): float(rng.random() + 0.5) for i in sel}
        selector.update([int(i) for i in sel], losses, round=r)
        picks.append(tuple(int(i) for i in sel))
    return picks


def test_v0_matches_deficit_queue_exactly():
    a1 = _args(selection_strategy="deficit-queue")
    a2 = _args(selection_strategy="dpp", dpp_V=0.0)
    ref = _run_selection_loop(DeficitQueueSelector(a1))
    got = _run_selection_loop(DriftPlusPenaltySelector(a2))
    assert ref == got, "V=0 DPP must reproduce DeficitQueueSelector round-for-round"
    print("[ok] V=0 drift-plus-penalty == deficit-queue (60-round sequence)")


def test_positive_v_changes_selection():
    a = _args(selection_strategy="dpp", dpp_V=50.0)
    ref = _run_selection_loop(DeficitQueueSelector(_args()))
    got = _run_selection_loop(DriftPlusPenaltySelector(a))
    assert ref != got, "large V should alter at least one round's selection"
    print("[ok] V>0 utility term actually shifts selections")


# ------------------------------------------- availability projection end-to-end

def test_budget_mode_only_scales_sum():
    """rho_projection='budget' applies the sum constraint but no availability caps."""
    args = _args(num_clients=4, selection_budget=1, rho_projection="budget",
                 rho_slack=0.5, rho_warmup=1)
    sel = DeficitQueueSelector(args)
    sel.set_client_data_sizes([400, 300, 200, 100])  # rho_data sums to 1.0
    rng = np.random.default_rng(11)
    for r in range(1, 6):
        active = np.arange(4)
        sel.observe(active, np.array([], dtype=int), round=r)
        chosen = sel.select(active, round=r)
        sel.update([int(i) for i in chosen], {int(i): 1.0 for i in chosen}, round=r)
    assert sel.rho_star.sum() <= 1 * (1 - 0.5) + 1e-9, "sum constraint violated"
    # shares preserved (no per-client caps in budget mode)
    ratio = sel.rho_star / np.array([0.4, 0.3, 0.2, 0.1])
    assert np.allclose(ratio, ratio[0]), "budget mode must scale proportionally"
    print("[ok] budget mode scales sum only, preserving proportions")


def test_freeze_mode_holds_targets():
    """freeze: rho* projected once at round W and held thereafter."""
    args = _args(num_clients=4, selection_budget=1, rho_projection="avail",
                 rho_warmup=3, rho_refresh_mode="freeze")
    sel = DeficitQueueSelector(args)
    sel.set_client_data_sizes([100, 100, 100, 100])
    rng = np.random.default_rng(5)
    frozen = None
    for r in range(1, 40):
        state = (rng.random(4) < 0.6).astype(int)
        if state.sum() == 0:
            state[0] = 1
        active = np.flatnonzero(state == 1)
        sel.observe(active, np.flatnonzero(state == 0), round=r)
        chosen = sel.select(active, round=r)
        sel.update([int(i) for i in chosen], {int(i): 1.0 for i in chosen}, round=r)
        if r == 3:
            frozen = sel.rho_star.copy()
    assert frozen is not None and np.array_equal(sel.rho_star, frozen), \
        "freeze mode must hold rho* fixed after round W"
    print("[ok] freeze mode projects once at W and holds")


def test_projection_bounds_queue_of_rare_client():
    """Client 0 is almost never available; without projection its deficit queue
    grows ~linearly, with projection its target rate is capped so Q stays bounded."""

    def run(projection):
        args = _args(
            num_clients=4,
            selection_budget=1,
            selection_strategy="deficit-queue",
            rho_projection=projection,
            rho_warmup=5,
            rho_refresh_mode="online",  # W=5 estimates too noisy to freeze
        )
        sel = DeficitQueueSelector(args)
        sel.set_client_data_sizes([100, 100, 100, 100])
        rng = np.random.default_rng(3)
        for r in range(1, 301):
            # client 0 available ~2% of rounds; others always available
            state = np.array([1 if rng.random() < 0.02 else 0, 1, 1, 1])
            active = np.flatnonzero(state == 1)
            inactive = np.flatnonzero(state == 0)
            sel.observe(active, inactive, round=r)
            chosen = sel.select(active, round=r)
            sel.update([int(i) for i in chosen], {int(i): 1.0 for i in chosen}, round=r)
        return sel.Q[0]

    q_none = run("none")
    q_proj = run("avail")
    print(f"[info] rare client queue after 300 rounds: none={q_none:.2f}, avail={q_proj:.2f}")
    assert q_proj < q_none * 0.5, "projection should cut the infeasible client's backlog"
    print("[ok] availability projection keeps infeasible deficit queues bounded")


if __name__ == "__main__":
    test_projection_respects_caps_and_budget()
    test_projection_scales_down_when_infeasible()
    test_projection_identity_when_fully_feasible()
    test_projection_waterfills_surplus()
    test_v0_matches_deficit_queue_exactly()
    test_positive_v_changes_selection()
    test_budget_mode_only_scales_sum()
    test_freeze_mode_holds_targets()
    test_projection_bounds_queue_of_rare_client()
    print("\nAll FedAPQ selection-layer tests passed.")
