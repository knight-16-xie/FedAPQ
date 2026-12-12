"""Unit tests for the external baseline selectors (G0.6).

Run from repo root:
    python -m tests.test_baselines
"""

from types import SimpleNamespace

import numpy as np

from fedapq.selection.selector import CSUCBQSelector, F3ASTSelector


def _args(**overrides):
    base = dict(
        seed=42,
        num_clients=6,
        num_rounds=80,
        selection_budget=2,
        rho_projection="none",
        f3ast_beta=0.1,
        csucbq_eta=1.0,
        csucbq_loss_cap=3.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_f3ast_score_and_rate_update():
    sel = F3ASTSelector(_args())
    sel.set_client_data_sizes([600, 100, 100, 100, 50, 50])
    active = np.arange(6)
    sel.observe(active, np.array([], dtype=int), round=1)
    chosen = sel.select(active, round=1)
    assert len(chosen) == 2 and set(chosen).issubset(set(range(6)))
    # equal initial rates -> largest-data client must be picked (score p^2/r^2)
    assert 0 in chosen, "largest-data client should top the F3AST score at equal rates"
    r_before = sel.r_rate.copy()
    sel.update([int(i) for i in chosen], {int(i): 1.0 for i in chosen}, round=1)
    for i in range(6):
        if i in chosen:
            assert sel.r_rate[i] > r_before[i], "selected rate must rise"
        else:
            assert sel.r_rate[i] < r_before[i], "unselected rate must decay"
    w = sel.aggregation_weights([int(i) for i in chosen])
    assert all(v > 0 for v in w.values()), "unbiased weights must be positive"
    i0 = int(list(chosen)[0])
    p = sel._p()
    assert abs(w[i0] - p[i0] / max(sel.r_rate[i0], sel.r_min)) < 1e-12
    print("[ok] F3AST: greedy -gradH score, EMA rate, p/r weights")


def test_f3ast_rate_tracks_selection_frequency():
    sel = F3ASTSelector(_args(num_clients=4, selection_budget=1, f3ast_beta=0.05))
    sel.set_client_data_sizes([400, 300, 200, 100])
    rng = np.random.default_rng(0)
    for r in range(1, 400):
        active = np.arange(4)
        sel.observe(active, np.array([], dtype=int), round=r)
        chosen = sel.select(active, round=r)
        sel.update([int(i) for i in chosen], {int(i): 1.0 for i in chosen}, round=r)
    assert abs(sel.r_rate.sum() - 1.0) < 0.05, "rates of K=1 selection sum to ~1"
    # data-heavier clients should earn higher long-run rates under H = sum p^2/r
    assert sel.r_rate[0] > sel.r_rate[3], "p_0 > p_3 must imply r_0 > r_3"
    print("[ok] F3AST: long-run rates ordered by data weight")


def test_csucbq_forced_exploration_and_queue():
    N, K = 6, 2
    sel = CSUCBQSelector(_args(num_clients=N, selection_budget=K))
    sel.set_client_data_sizes([100] * N)
    seen = set()
    for r in range(1, N // K + 1):
        active = np.arange(N)
        sel.observe(active, np.array([], dtype=int), round=r)
        chosen = sel.select(active, round=r)
        assert not (set(int(i) for i in chosen) & seen), \
            "forced exploration must not repeat before covering everyone"
        seen |= set(int(i) for i in chosen)
        sel.update([int(i) for i in chosen], {int(i): 2.0 for i in chosen}, round=r)
    assert seen == set(range(N)), "all clients explored in first N/K rounds"
    # rewards bounded in [0,1]
    means = sel.reward_sum[sel.m > 0] / sel.m[sel.m > 0]
    assert np.all((means >= 0) & (means <= 1))
    # a client that is never active accumulates virtual-queue backlog
    sel2 = CSUCBQSelector(_args(num_clients=3, selection_budget=1))
    sel2.set_client_data_sizes([100, 100, 100])
    for r in range(1, 30):
        active = np.array([0, 1])         # client 2 never available
        sel2.observe(active, np.array([2]), round=r)
        chosen = sel2.select(active, round=r)
        sel2.update([int(i) for i in chosen], {int(i): 1.0 for i in chosen}, round=r)
    assert sel2.D[2] > sel2.D[0] and sel2.D[2] > sel2.D[1], \
        "unavailable client's virtual queue must grow"
    print("[ok] CS-UCB-Q: forced exploration, bounded rewards, virtual queue")


if __name__ == "__main__":
    test_f3ast_score_and_rate_update()
    test_f3ast_rate_tracks_selection_frequency()
    test_csucbq_forced_exploration_and_queue()
    print("\nAll baseline-selector tests passed.")
