"""Synthetic-data unit test for MarkovAvailabilityEstimator.

Run from the repo root:
    python -m tests.test_markov_estimator

No FL / torch needed. Verifies (a) cold-start neutrality (p01 == 0.5 with no
observations) and (b) convergence to the true transition probabilities under a
known two-state Markov chain.
"""

import numpy as np

from fedapq.selection.markov_estimator import MarkovAvailabilityEstimator


def _simulate_chain(p01_true, p10_true, num_steps, seed=0):
    """Generate one client's state trajectory. 1 == active, 0 == inactive."""
    rng = np.random.default_rng(seed)
    states = np.zeros(num_steps, dtype=int)
    states[0] = rng.integers(0, 2)
    for t in range(1, num_steps):
        if states[t - 1] == 0:
            states[t] = 1 if rng.random() < p01_true else 0
        else:
            states[t] = 0 if rng.random() < p10_true else 1
    return states


def test_cold_start_is_neutral():
    est = MarkovAvailabilityEstimator(num_clients=3, beta=1.0)
    # no observations yet -> uniform Beta(1,1) posterior mean
    assert abs(est.p01(0) - 0.5) < 1e-9
    assert abs(est.p10(0) - 0.5) < 1e-9
    # one observation does not yet form a transition
    est.observe([1, 0, 1])
    assert abs(est.p01(1) - 0.5) < 1e-9
    print("[ok] cold-start neutral: p01 == p10 == 0.5")


def test_convergence_to_truth():
    p01_true, p10_true = 0.1, 0.4
    num_steps = 20000
    traj = _simulate_chain(p01_true, p10_true, num_steps, seed=42)

    est = MarkovAvailabilityEstimator(num_clients=1, beta=1.0)
    for t in range(num_steps):
        est.observe([traj[t]])

    p01_hat, p10_hat = est.p01(0), est.p10(0)
    print(f"[info] p01: true={p01_true}, hat={p01_hat:.4f}")
    print(f"[info] p10: true={p10_true}, hat={p10_hat:.4f}")
    assert abs(p01_hat - p01_true) < 0.02, f"p01 off: {p01_hat}"
    assert abs(p10_hat - p10_true) < 0.02, f"p10 off: {p10_hat}"
    print("[ok] estimates converge to ground truth")


def test_multi_client_independence():
    specs = [(0.1, 0.4), (0.5, 0.5), (0.7, 0.2)]
    num_steps = 20000
    trajs = [
        _simulate_chain(p01, p10, num_steps, seed=100 + k)
        for k, (p01, p10) in enumerate(specs)
    ]
    est = MarkovAvailabilityEstimator(num_clients=len(specs), beta=1.0)
    for t in range(num_steps):
        est.observe([trajs[k][t] for k in range(len(specs))])

    for k, (p01_true, _) in enumerate(specs):
        assert abs(est.p01(k) - p01_true) < 0.02, (k, est.p01(k))
    # vectorized accessor must match the scalar one
    assert np.allclose(est.p01_all(), [est.p01(k) for k in range(len(specs))])
    print("[ok] per-client estimates independent and vectorized accessor matches")


if __name__ == "__main__":
    test_cold_start_is_neutral()
    test_convergence_to_truth()
    test_multi_client_independence()
    print("\nAll MarkovAvailabilityEstimator tests passed.")
