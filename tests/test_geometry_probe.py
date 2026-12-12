"""Checks for the read-only ranked candidate-pool inspection hook."""

from types import SimpleNamespace

import numpy as np

from fedapq.selection.selector import DriftPlusPenaltySelector


def test_ranked_candidate_pool_preserves_original_selection():
    args = SimpleNamespace(
        num_clients=8,
        num_rounds=20,
        selection_budget=2,
        seed=123,
        dpp_V=0.1,
    )
    selector = DriftPlusPenaltySelector(args)
    selector.Q[:] = np.asarray([0.2, 0.9, 0.4, 0.8, 0.1, 0.7, 0.3, 0.6])
    active = np.arange(8, dtype=int)

    selected = selector.select(active, round=5)
    pool = selector.ranked_candidate_pool(multiplier=2)

    assert pool.tolist() == [1, 3, 5, 7]
    assert sorted(selected.tolist()) == sorted(pool[:2].tolist())
    pool[0] = 99
    assert selector.ranked_candidate_pool(multiplier=2)[0] == 1


def main():
    test_ranked_candidate_pool_preserves_original_selection()
    print("[ok] test_ranked_candidate_pool_preserves_original_selection")
    print("All geometry-probe selector tests passed.")


if __name__ == "__main__":
    main()
