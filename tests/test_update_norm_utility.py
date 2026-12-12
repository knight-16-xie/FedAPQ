"""Focused tests for the FedAPQ-UN experimental candidate."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from fedapq.selection.selector import (
    DriftPlusPenaltySelector,
    UpdateNormDriftPlusPenaltySelector,
    build_selector,
)
from fedapq.selection.update_utility import model_update_l2_norm


def _args(**overrides):
    values = dict(
        num_clients=3,
        selection_budget=2,
        seed=17,
        num_rounds=20,
        dpp_V=0.1,
        rho_projection="none",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_model_update_norm_uses_trainable_parameters_only():
    reference = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=True),
        torch.nn.BatchNorm1d(2),
    )
    updated = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=True),
        torch.nn.BatchNorm1d(2),
    )
    updated.load_state_dict(reference.state_dict())
    with torch.no_grad():
        for parameter in updated.parameters():
            parameter.add_(1.0)
        # A large buffer-only change must not affect the parameter update norm.
        updated[1].running_mean.add_(1000.0)
    parameter_count = sum(parameter.numel() for parameter in updated.parameters())
    measured = model_update_l2_norm(reference, updated)
    assert np.isclose(measured, np.sqrt(parameter_count), rtol=0, atol=1e-6)


def test_selector_routes_update_norm_and_ranks_it():
    selector = build_selector(_args(selection_strategy="fedapq-un"))
    assert isinstance(selector, UpdateNormDriftPlusPenaltySelector)
    assert selector.feedback_kind == "update_norm"
    assert selector.last_update_norm is selector.last_loss

    selector.update([0, 1], {0: 1.0, 1: 4.0}, round=1)
    assert selector.selected_before.tolist() == [True, True, False]
    assert selector.last_update_norm.tolist()[:2] == [1.0, 4.0]

    # Equal queues isolate the penalty.  The unseen client receives the
    # median imputation, so client 1 (largest cached norm) must be selected.
    selector.Q[:] = 0.0
    selected = selector.select([0, 1, 2], round=2)
    assert 1 in selected
    assert 0 not in selected


def test_queue_recursion_is_identical_to_formal_fedapq():
    formal = DriftPlusPenaltySelector(_args())
    candidate = UpdateNormDriftPlusPenaltySelector(_args())
    scripted = ([0, 2], [1, 2], [0, 1])
    for round_number, selected in enumerate(scripted, start=1):
        formal.update(selected, {cid: float(cid + round_number) for cid in selected}, round_number)
        candidate.update(selected, {cid: float(10 * cid + round_number) for cid in selected}, round_number)
        assert np.array_equal(formal.Q, candidate.Q)
        assert np.array_equal(formal.rho_star, candidate.rho_star)


def test_nonfinite_update_norm_is_not_promoted_to_observed_utility():
    selector = UpdateNormDriftPlusPenaltySelector(_args())
    selector.update([0], {0: float("nan")}, round=1)
    assert not selector.selected_before[0]
    assert np.isnan(selector.last_update_norm[0])


if __name__ == "__main__":
    test_model_update_norm_uses_trainable_parameters_only()
    test_selector_routes_update_norm_and_ranks_it()
    test_queue_recursion_is_identical_to_formal_fedapq()
    test_nonfinite_update_norm_is_not_promoted_to_observed_utility()
    print("All FedAPQ-UN tests passed.")
