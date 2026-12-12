"""CPU tests for the fixed-K K-Vib-inspired probability sampler."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from fedapq.selection.selector import (
    CSUCBQSelector,
    DriftPlusPenaltySelector,
    KVibCSUCBQSelector,
    KVibDriftPlusPenaltySelector,
    dependent_round,
    kvib_ftrl_probabilities,
)


def _args(**overrides):
    base = dict(
        seed=42,
        num_clients=6,
        num_rounds=80,
        selection_budget=2,
        selection_strategy="dpp-kvib",
        dpp_V=0.1,
        rho_projection="none",
        rho_beta=1.0,
        rho_slack=0.0,
        rho_warmup=5,
        rho_refresh=1,
        rho_refresh_mode="freeze",
        rho_lcb_z=0.0,
        csucbq_eta=1.0,
        csucbq_loss_cap=3.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_ftrl_closed_form_without_saturation():
    probabilities = kvib_ftrl_probabilities([1.0, 4.0, 9.0], budget=1)
    assert np.allclose(probabilities, np.asarray([1.0, 2.0, 3.0]) / 6.0)
    assert np.isclose(probabilities.sum(), 1.0)


def test_dependent_rounding_is_fixed_size_and_preserves_marginals():
    marginals = np.asarray([0.2, 0.3, 0.5, 1.0])
    rng = np.random.default_rng(123)
    counts = np.zeros(marginals.size, dtype=float)
    trials = 20000
    for _ in range(trials):
        selected = dependent_round(marginals, rng)
        assert selected.size == 2
        counts[selected] += 1.0
    assert np.allclose(counts / trials, marginals, atol=0.015)


def _exercise_candidate(selector):
    selector.set_client_data_sizes([1, 2, 3, 4, 5, 6])
    active = np.arange(6, dtype=int)
    selector.observe(active, np.asarray([], dtype=int), round=1)
    selected = selector.select(active, round=1)
    probabilities = selector.inclusion_probabilities(selected)
    assert selected.size == 2
    assert set(map(int, selected)).issubset(set(map(int, active)))
    assert all(0.0 < value <= 1.0 for value in probabilities.values())
    assert np.isclose(selector._kvib_last_probabilities[active].sum(), 2.0)
    selector.update(selected, {int(cid): 1.0 for cid in selected}, round=1)
    selector.update_sampling_feedback(
        selected, {int(cid): 2.0 + int(cid) for cid in selected}, round=1
    )
    assert selector.kvib_gamma is not None and selector.kvib_gamma > 0.0
    assert np.count_nonzero(selector.kvib_omega) == selected.size
    diagnostics = selector.round_diagnostics()
    assert diagnostics["kvib_enabled"] == 1
    assert diagnostics["kvib_feedback_count"] == selected.size
    assert np.isfinite(diagnostics["kvib_ht_factor_max"])


def test_fedapq_and_cs_candidates_produce_valid_probabilities():
    _exercise_candidate(KVibDriftPlusPenaltySelector(_args()))
    _exercise_candidate(
        KVibCSUCBQSelector(_args(selection_strategy="cs-ucb-q-kvib"))
    )


def test_candidate_queue_recursions_match_parent_given_same_service():
    base_apq = DriftPlusPenaltySelector(_args(selection_strategy="dpp"))
    kvib_apq = KVibDriftPlusPenaltySelector(_args())
    base_cs = CSUCBQSelector(_args(selection_strategy="cs-ucb-q"))
    kvib_cs = KVibCSUCBQSelector(_args(selection_strategy="cs-ucb-q-kvib"))
    sizes = [1, 2, 3, 4, 5, 6]
    selected = np.asarray([1, 4], dtype=int)
    losses = {1: 0.5, 4: 1.5}
    for selector in (base_apq, kvib_apq, base_cs, kvib_cs):
        selector.set_client_data_sizes(sizes)
        selector.update(selected, losses, round=1)
    assert np.array_equal(base_apq.Q, kvib_apq.Q)
    assert np.array_equal(base_cs.D, kvib_cs.D)
    assert np.array_equal(base_apq.rho_star, kvib_apq.rho_star)
    assert np.array_equal(base_cs.rho_star, kvib_cs.rho_star)


def main():
    tests = [
        test_ftrl_closed_form_without_saturation,
        test_dependent_rounding_is_fixed_size_and_preserves_marginals,
        test_fedapq_and_cs_candidates_produce_valid_probabilities,
        test_candidate_queue_recursions_match_parent_given_same_service,
    ]
    for test in tests:
        test()
        print("[ok]", test.__name__)
    print("All K-Vib sampling tests passed.")


if __name__ == "__main__":
    main()
