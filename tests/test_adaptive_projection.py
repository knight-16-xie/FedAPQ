"""Phase-A unit tests for the adaptive projection layer (FedAPQ-Track).

The ten tests locked in the validation plan
(docs/paper/fedapq_adaptive_projection_validation_plan_20260719.md, §A2):

  T1  steady-state Bernoulli/Markov: EWMA has no material long-run bias;
  T2  high->low availability switch: EWMA tracks down faster than the
      expanding Markov estimator;
  T3  low->high recovery: targets recover, no monotone collapse to zero;
  T4  every refreshed rho_star satisfies the marginal caps and the aggregate
      budget;
  T5  online refresh never resets/refreezes the historical queues;
  T6  online queue trajectory equals the offline replay bit-for-bit;
  T7  time-varying metrics use bar_rho: changing the final-round target
      cannot rewrite the whole horizon;
  T8  rho_refresh_mode=freeze reproduces the golden fixture bit-for-bit
      (formal frozen configuration unchanged);
  T9  steady-state online refresh does not produce meaningless target jitter
      (drift produces much more variation than steady state);
  T10 online mode keeps _x_hist bounded and rejects reset/recompute queue
      policies.

Run from the repo root:
    python -m tests.test_adaptive_projection
or  python -m pytest tests/test_adaptive_projection.py -v

Regenerate the T8 golden fixture ONLY on a commit where the freeze path is
known-good (it pins the formal frozen behavior):
    python -c "from tests.test_adaptive_projection import regen_fixture; regen_fixture()"
"""

import json
import os
from types import SimpleNamespace

import numpy as np

from fedapq.selection.availability_estimator import (
    EWMAOccupancyEstimator,
    WindowOccupancyEstimator,
)
from fedapq.selection.markov_estimator import MarkovAvailabilityEstimator
from fedapq.selection.selector import DriftPlusPenaltySelector

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "freeze_golden.json")


def _args(**overrides):
    base = dict(
        seed=7,
        num_clients=10,
        num_rounds=500,
        selection_budget=3,
        selection_strategy="dpp",
        dpp_V=0.0,
        rho_projection="avail",
        rho_beta=0.9,
        rho_slack=0.05,
        rho_warmup=20,
        rho_refresh=10,
        rho_refresh_mode="online",
        rho_freeze_queue="keep",
        rho_lcb_z=0.0,
        rho_estimator="ewma-occupancy",
        rho_effective_window=40,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _drive(selector, active_matrix, loss_fn=None):
    """Drive observe/select/update exactly in main.py order; return history."""
    hist = {"rho_star": [], "selected": [], "Q": [], "pi_proj": []}
    for t in range(active_matrix.shape[0]):
        rnd = t + 1
        active_ids = np.nonzero(active_matrix[t] == 1)[0]
        inactive_ids = np.nonzero(active_matrix[t] == 0)[0]
        selector.observe(active_ids, inactive_ids, round=rnd)
        selected = np.asarray(selector.select(active_ids, round=rnd), dtype=int)
        hist["rho_star"].append(selector.rho_star.copy())
        hist["pi_proj"].append(selector._pi_hat_for_projection().copy())
        losses = {}
        if loss_fn is not None:
            losses = {int(c): float(loss_fn(rnd, int(c))) for c in selected}
        selector.update(selected.tolist(), losses, round=rnd)
        hist["selected"].append(selected.tolist())
        hist["Q"].append(selector.Q.copy())
    return hist


def _bernoulli_matrix(rng, probs, rounds):
    probs = np.asarray(probs, dtype=float)
    return (rng.random((rounds, probs.shape[0])) < probs[None, :]).astype(float)


# ---------------------------------------------------------------- T1

def test_t1_ewma_unbiased_in_steady_state():
    rng = np.random.default_rng(11)
    n, rounds = 40, 2000
    # (a) i.i.d. Bernoulli(p)
    p = 0.3
    est = EWMAOccupancyEstimator(n, effective_window=40)
    tail = []
    states = _bernoulli_matrix(rng, np.full(n, p), rounds)
    for t in range(rounds):
        est.observe(states[t])
        if t >= rounds // 2:
            tail.append(est.pi_hat_all())
    # systematic bias = signed deviation averaged across independent clients;
    # the per-client max only bounds sampling noise and stays a loose sentinel.
    dev = np.mean(tail, axis=0) - p
    assert abs(dev.mean()) < 0.02, f"EWMA biased under Bernoulli: mean dev {dev.mean():+.4f}"
    assert np.abs(dev).max() < 0.12, f"Bernoulli sampling noise too large: {np.abs(dev).max():.4f}"

    # (b) two-state Markov chain, stationary pi = p01/(p01+p10) = 2/3
    p01, p10 = 0.2, 0.1
    state = np.ones(n)
    est = EWMAOccupancyEstimator(n, effective_window=40)
    tail = []
    for t in range(rounds):
        u = rng.random(n)
        state = np.where(state == 1, (u >= p10).astype(float), (u < p01).astype(float))
        est.observe(state)
        if t >= rounds // 2:
            tail.append(est.pi_hat_all())
    dev = np.mean(tail, axis=0) - p01 / (p01 + p10)
    assert abs(dev.mean()) < 0.02, f"EWMA biased under Markov: mean dev {dev.mean():+.4f}"
    assert np.abs(dev).max() < 0.15, f"Markov sampling noise too large: {np.abs(dev).max():.4f}"
    print("[ok] T1 EWMA unbiased in steady state (Bernoulli + Markov)")


# ---------------------------------------------------------------- T2

def test_t2_ewma_tracks_downshift_faster_than_expanding():
    rng = np.random.default_rng(12)
    n = 20
    ewma = EWMAOccupancyEstimator(n, effective_window=40)
    expanding = MarkovAvailabilityEstimator(n)
    for t in range(450):
        p = 0.8 if t < 300 else 0.2
        state = (rng.random(n) < p).astype(int)
        ewma.observe(state)
        expanding.observe(state)
    e = ewma.pi_hat_all()
    m = expanding.pi_hat_all()
    assert e.mean() < 0.30, f"EWMA failed to track down: {e.mean():.3f}"
    assert m.mean() > 0.45, f"expanding estimator unexpectedly fast: {m.mean():.3f}"
    assert e.mean() < m.mean() - 0.15
    print(f"[ok] T2 downshift tracking: EWMA {e.mean():.3f} << expanding {m.mean():.3f}")


# ---------------------------------------------------------------- T3

def test_t3_targets_recover_after_availability_returns():
    rng = np.random.default_rng(13)
    n, k = 10, 2
    probs = np.concatenate([
        np.full((100, n), 0.7),
        np.full((150, n), 0.05),
        np.full((200, n), 0.7),
    ])
    states = (rng.random(probs.shape) < probs).astype(float)
    sel = DriftPlusPenaltySelector(_args(num_clients=n, selection_budget=k))
    hist = _drive(sel, states)
    sums = np.asarray([r.sum() for r in hist["rho_star"]])
    trough = sums[249]     # end of the low-availability phase
    recovered = sums[-1]
    nominal = sel.rho_data.sum()
    assert trough < 0.6 * nominal, (
        f"cap never engaged: trough {trough:.3f} vs nominal {nominal:.3f}")
    assert recovered > 2.0 * trough, f"no recovery: {recovered:.3f} vs trough {trough:.3f}"
    assert recovered > 0.9 * nominal, f"target stuck low after recovery: {recovered:.3f}"
    print(f"[ok] T3 recovery: nominal {nominal:.2f} -> trough {trough:.2f} -> back {recovered:.2f}")


# ---------------------------------------------------------------- T4

def test_t4_refreshed_targets_always_feasible():
    rng = np.random.default_rng(14)
    n, k = 12, 3
    probs = rng.uniform(0.05, 0.9, size=n)
    states = _bernoulli_matrix(rng, probs, 240)
    args = _args(num_clients=n, selection_budget=k)
    sel = DriftPlusPenaltySelector(args)
    sel.set_client_data_sizes(rng.integers(50, 500, size=n))
    total = k * (1.0 - args.rho_slack)
    checked = 0
    for t in range(states.shape[0]):
        rnd = t + 1
        active = np.nonzero(states[t] == 1)[0]
        inactive = np.nonzero(states[t] == 0)[0]
        sel.observe(active, inactive, round=rnd)
        if rnd >= args.rho_warmup and (rnd - args.rho_warmup) % args.rho_refresh == 0:
            cap = args.rho_beta * sel._pi_hat_for_projection()
            assert np.all(sel.rho_star <= cap + 1e-9), f"cap violated at round {rnd}"
            assert sel.rho_star.sum() <= total + 1e-6, f"budget violated at round {rnd}"
            assert np.all(sel.rho_star >= -1e-12)
            checked += 1
        sel.update(sel.select(active, round=rnd).tolist(), {}, round=rnd)
    assert checked >= 20, f"too few refresh checks: {checked}"
    print(f"[ok] T4 feasibility held at all {checked} refresh rounds")


# ---------------------------------------------------------------- T5

def test_t5_online_refresh_keeps_queues():
    rng = np.random.default_rng(15)
    n, k = 10, 2
    states = _bernoulli_matrix(rng, np.full(n, 0.3), 60)
    args = _args(num_clients=n, selection_budget=k)
    sel = DriftPlusPenaltySelector(args)
    refresh_rounds = []
    for t in range(states.shape[0]):
        rnd = t + 1
        active = np.nonzero(states[t] == 1)[0]
        inactive = np.nonzero(states[t] == 0)[0]
        q_before = sel.Q.copy()
        rho_before = sel.rho_star.copy()
        sel.observe(active, inactive, round=rnd)
        assert np.array_equal(sel.Q, q_before), f"observe/refresh touched Q at round {rnd}"
        assert sel.rho_frozen is False, "online mode must never set rho_frozen"
        if rnd > args.rho_warmup and not np.array_equal(sel.rho_star, rho_before):
            refresh_rounds.append(rnd)
            assert q_before.max() > 0, "scenario too easy: no queue debt at refresh"
        sel.update(sel.select(active, round=rnd).tolist(), {}, round=rnd)
    assert refresh_rounds, "scenario never produced a target refresh"
    print(f"[ok] T5 queues kept across {len(refresh_rounds)} online refreshes")


# ---------------------------------------------------------------- T6

def test_t6_online_queue_equals_offline_replay():
    rng = np.random.default_rng(16)
    n, k = 10, 3
    states = _bernoulli_matrix(rng, rng.uniform(0.1, 0.8, size=n), 150)
    sel = DriftPlusPenaltySelector(_args(num_clients=n, selection_budget=k))
    sel.set_client_data_sizes(rng.integers(50, 500, size=n))
    hist = _drive(sel, states, loss_fn=lambda r, c: ((c * 31 + r * 17) % 97) / 97 * 3.0)
    q = np.zeros(n)
    for t in range(states.shape[0]):
        x = np.zeros(n)
        x[hist["selected"][t]] = 1.0
        q = np.maximum(0.0, q + hist["rho_star"][t] - x)
        assert np.array_equal(q, hist["Q"][t]), f"replay diverged at round {t + 1}"
    print("[ok] T6 online queue == offline replay, bit-for-bit over 150 rounds")


# ---------------------------------------------------------------- T7

def test_t7_bar_rho_metrics_ignore_final_round_rewrite():
    from reproduce.analysis.revision_metrics import bar_rho_from_rows

    warmup, total_rounds = 10, 30
    base = [0.3, 0.2]
    rows = [{"round": r, "rho_star": json.dumps(base)} for r in range(1, total_rounds + 1)]
    rho_data = np.asarray([0.5, 0.5])

    bar = bar_rho_from_rows(rows, rho_data, warmup=warmup)
    assert np.array_equal(bar, np.asarray(base)), "constant target must be returned exactly"

    rows_mod = [dict(r) for r in rows]
    rows_mod[-1]["rho_star"] = json.dumps([0.9, 0.2])
    bar_mod = bar_rho_from_rows(rows_mod, rho_data, warmup=warmup)
    n_post = total_rounds - warmup
    expected = 0.3 + (0.9 - 0.3) / n_post
    assert abs(bar_mod[0] - expected) < 1e-12, f"bar_rho wrong: {bar_mod[0]} vs {expected}"
    assert bar_mod[0] < 0.35, "final-round rewrite leaked into the horizon metric"
    assert abs(bar_mod[0] - 0.9) > 0.5, "metric must not use the final-round target"
    print("[ok] T7 bar_rho metrics ignore final-round target rewrites")


# ---------------------------------------------------------------- T8

def _freeze_scenario_args():
    return _args(
        seed=123,
        num_clients=8,
        selection_budget=3,
        num_rounds=100,
        dpp_V=0.5,
        rho_warmup=20,
        rho_refresh=1,
        rho_refresh_mode="freeze",
        rho_freeze_queue="keep",
        rho_estimator="markov-expanding",
    )


def _run_freeze_scenario():
    """Deterministic frozen-configuration run used as the bitwise regression."""
    rng = np.random.default_rng(202607)
    n, rounds = 8, 100
    p_stay_active = rng.uniform(0.55, 0.95, size=n)
    p_stay_inactive = rng.uniform(0.3, 0.9, size=n)
    state = (rng.random(n) < 0.5).astype(float)
    states = np.empty((rounds, n))
    for t in range(rounds):
        u = rng.random(n)
        state = np.where(
            state == 1,
            (u < p_stay_active).astype(float),
            (u >= p_stay_inactive).astype(float),
        )
        states[t] = state
    sel = DriftPlusPenaltySelector(_freeze_scenario_args())
    sel.set_client_data_sizes(rng.integers(50, 500, size=n))
    hist = _drive(sel, states, loss_fn=lambda r, c: ((c * 31 + r * 17) % 97) / 97 * 3.0)
    return {
        "rho_star": [list(map(float, v)) for v in hist["rho_star"]],
        "selected": hist["selected"],
        "Q": [list(map(float, v)) for v in hist["Q"]],
    }


def regen_fixture():
    """Write the golden freeze fixture. Run ONLY on a known-good freeze commit."""
    os.makedirs(os.path.dirname(FIXTURE_PATH), exist_ok=True)
    with open(FIXTURE_PATH, "w", encoding="utf-8") as f:
        json.dump(_run_freeze_scenario(), f)
    print(f"[fixture] wrote {FIXTURE_PATH}")


def test_t8_freeze_path_matches_golden_fixture():
    assert os.path.exists(FIXTURE_PATH), (
        "golden fixture missing; regenerate on a known-good freeze commit via "
        "python -c \"from tests.test_adaptive_projection import regen_fixture; regen_fixture()\""
    )
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        golden = json.load(f)
    now = _run_freeze_scenario()
    assert now["selected"] == golden["selected"], "frozen selection sequence changed"
    for t, (a, b) in enumerate(zip(now["rho_star"], golden["rho_star"])):
        assert a == b, f"frozen rho_star changed at round {t + 1}"
    for t, (a, b) in enumerate(zip(now["Q"], golden["Q"])):
        assert a == b, f"frozen queue trajectory changed at round {t + 1}"
    print("[ok] T8 freeze path matches the golden fixture bit-for-bit")


# ---------------------------------------------------------------- T9

def _refresh_tv(hist, warmup):
    """Mean L1 target change across post-warmup refresh events."""
    rho = hist["rho_star"]
    deltas = [
        float(np.abs(rho[t] - rho[t - 1]).sum())
        for t in range(warmup, len(rho))
        if not np.array_equal(rho[t], rho[t - 1])
    ]
    return float(np.mean(deltas)) if deltas else 0.0


def test_t9_steady_state_targets_do_not_jitter():
    n, k = 20, 3
    args_kw = dict(num_clients=n, selection_budget=k)

    rng = np.random.default_rng(19)
    steady = _bernoulli_matrix(rng, np.full(n, 0.25), 300)
    sel_s = DriftPlusPenaltySelector(_args(**args_kw))
    hist_s = _drive(sel_s, steady)
    nominal = float(sel_s.rho_data.sum())
    tv_steady = _refresh_tv(hist_s, 20) / nominal

    rng = np.random.default_rng(19)
    drift = np.concatenate([
        _bernoulli_matrix(rng, np.full(n, 0.55), 150),
        _bernoulli_matrix(rng, np.full(n, 0.05), 150),
    ])
    sel_d = DriftPlusPenaltySelector(_args(**args_kw))
    hist_d = _drive(sel_d, drift)
    tv_drift = _refresh_tv(hist_d, 20) / nominal

    assert tv_drift > 0, "drift scenario produced no target movement"
    assert tv_steady < 0.5 * tv_drift, (
        f"steady-state jitter {tv_steady:.4f} not clearly below drift response {tv_drift:.4f}")
    assert tv_steady < 0.10, f"steady-state jitter too large: {tv_steady:.4f}"
    print(f"[ok] T9 target jitter: steady {tv_steady:.4f} << drift {tv_drift:.4f}")


# ---------------------------------------------------------------- T10

def _assert_raises_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError, none raised")


def test_t10_online_mode_keeps_x_hist_bounded():
    rng = np.random.default_rng(20)
    n, k = 10, 2
    states = _bernoulli_matrix(rng, np.full(n, 0.4), 200)

    sel = DriftPlusPenaltySelector(_args(num_clients=n, selection_budget=k))
    _drive(sel, states)
    assert len(sel._x_hist) == 0, "online mode must not accumulate _x_hist"

    for policy in ("reset", "recompute"):
        _assert_raises_value_error(
            lambda policy=policy: DriftPlusPenaltySelector(
                _args(num_clients=n, selection_budget=k, rho_freeze_queue=policy)
            ),
            f"online + rho_freeze_queue={policy}",
        )

    # freeze + recompute keeps its historical semantics: the history buffer
    # stops growing at the freeze round and stays bounded afterwards.
    warm = 10
    sel_f = DriftPlusPenaltySelector(_args(
        num_clients=n, selection_budget=k,
        rho_refresh_mode="freeze", rho_freeze_queue="recompute", rho_warmup=warm,
    ))
    _drive(sel_f, states[:80])
    assert len(sel_f._x_hist) == warm - 1, (
        f"freeze/recompute history must stop at W-1, got {len(sel_f._x_hist)}")
    print("[ok] T10 _x_hist bounded online; reset/recompute rejected in online mode")


# ---------------------------------------------------------------- estimator sanity

def test_estimator_module_validation():
    est = EWMAOccupancyEstimator(4, effective_window=40)
    assert abs(est.alpha - 2.0 / 41.0) < 1e-15, "locked alpha rule 2/(L+1) violated"
    w = WindowOccupancyEstimator(4, window=3)
    assert np.allclose(w.pi_hat_all(), 0.5), "empty window must return the 0.5 prior"
    for bad in (lambda: EWMAOccupancyEstimator(4, effective_window=0),
                lambda: EWMAOccupancyEstimator(4, alpha=1.5),
                lambda: WindowOccupancyEstimator(0),
                lambda: est.observe([1, 0, 1]),
                lambda: est.observe([1, 0, 2, 0])):
        _assert_raises_value_error(bad, "estimator input validation")
    print("[ok] estimator module validation")


if __name__ == "__main__":
    test_t1_ewma_unbiased_in_steady_state()
    test_t2_ewma_tracks_downshift_faster_than_expanding()
    test_t3_targets_recover_after_availability_returns()
    test_t4_refreshed_targets_always_feasible()
    test_t5_online_refresh_keeps_queues()
    test_t6_online_queue_equals_offline_replay()
    test_t7_bar_rho_metrics_ignore_final_round_rewrite()
    test_t8_freeze_path_matches_golden_fixture()
    test_t9_steady_state_targets_do_not_jitter()
    test_t10_online_mode_keeps_x_hist_bounded()
    test_estimator_module_validation()
    print("\nAll Phase-A adaptive-projection tests passed.")
