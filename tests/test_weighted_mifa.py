"""CPU checks for objective-consistent weighted MIFA aggregation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import json
import torch
from torch import nn

from fedapq.strategies.mifa import MIFA
from fedapq.strategies.weighted_mifa_fedavg import WeightedMIFAFedAvg


class TinyNet(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(value)]))


class TinyVectorNet(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(values, dtype=torch.float32))


class TinyBNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2, bias=False)
        self.bn = nn.BatchNorm1d(2)


class TinyGroupedNet(nn.Module):
    def __init__(self, representation=0.0, head=0.0):
        super().__init__()
        self.feature = nn.Linear(1, 1, bias=False)
        self.head = nn.Linear(1, 1, bias=False)
        self.feature.weight.data.fill_(representation)
        self.head.weight.data.fill_(head)


class DummyClient:
    def __init__(self, cid, value, size=None):
        self.cid = cid
        self.model = TinyNet(value)
        if size is not None:
            self.trainLoader = SimpleNamespace(dataset=list(range(size)))


def args(num_clients=2, lr=0.5):
    return SimpleNamespace(num_clients=num_clients, lr=lr)


def scalar(parameters):
    return float(parameters[0].item())


def test_weighted_full_participation_matches_weighted_fedavg():
    global_model = TinyNet(2.0)
    mifa = MIFA(global_model, torch.device("cpu"), args(), params={"mifa_weight_decay": 0.0})
    mifa.update_mifa(DummyClient(0, 4.0), global_model, rounds=1)
    mifa.update_mifa(DummyClient(1, 8.0), global_model, rounds=1)
    result = mifa.aggregation_mifa(global_model, rounds=1, client_weights=[0.25, 0.75])
    assert np.isclose(scalar(result), 7.0)


def test_cold_cache_mass_is_not_renormalized():
    global_model = TinyNet(2.0)
    mifa = MIFA(global_model, torch.device("cpu"), args(), params={"mifa_weight_decay": 0.0})
    mifa.update_mifa(DummyClient(0, 4.0), global_model, rounds=3)
    result = mifa.aggregation_mifa(global_model, rounds=3, client_weights=[0.25, 0.75])
    assert np.isclose(scalar(result), 2.5)
    assert np.isclose(mifa.last_diagnostics["cache_weight_mass"], 0.25)
    assert mifa.last_diagnostics["cache_client_coverage"] == 1
    assert np.isclose(mifa.last_diagnostics["cache_p95_age"], 0.0)


def test_legacy_uniform_behavior_is_preserved():
    global_model = TinyNet(2.0)
    mifa = MIFA(global_model, torch.device("cpu"), args(), params={"mifa_weight_decay": 0.0})
    mifa.update_mifa(DummyClient(0, 4.0), global_model, rounds=1)
    mifa.update_mifa(DummyClient(1, 8.0), global_model, rounds=1)
    result = mifa.aggregation_mifa(global_model, rounds=1)
    assert np.isclose(scalar(result), 6.0)


def test_strategy_derives_fixed_data_fractions():
    strategy = WeightedMIFAFedAvg(torch.device("cpu"), args(), params={})
    clients = [DummyClient(0, 2.0, size=1), DummyClient(1, 2.0, size=3)]
    strategy._initialization(global_model=TinyNet(2.0), client_list=clients)
    assert np.allclose(strategy.client_weights, [0.25, 0.75])


def test_invalid_weights_fail_loudly():
    global_model = TinyNet(2.0)
    mifa = MIFA(global_model, torch.device("cpu"), args(), params={})
    try:
        mifa.aggregation_mifa(global_model, rounds=1, client_weights=[0.2, 0.2])
    except ValueError as exc:
        assert "sum to 1" in str(exc)
    else:
        raise AssertionError("invalid client weights were accepted")


def test_batchnorm_buffers_use_fresh_absolute_average():
    global_model = TinyBNNet()
    clients = []
    for cid, running_var in enumerate((0.2, 0.6)):
        local = TinyBNNet()
        local.load_state_dict(global_model.state_dict())
        local.bn.running_var.fill_(running_var)
        clients.append(SimpleNamespace(cid=cid, model=local))

    mifa = MIFA(global_model, torch.device("cpu"), args(), params={"mifa_weight_decay": 0.0})
    for client in clients:
        mifa.update_mifa(client, global_model, rounds=1)
    result = mifa.aggregation_mifa(global_model, rounds=1, client_weights=[0.25, 0.75])
    state_names = list(global_model.state_dict())
    running_var = result[state_names.index("bn.running_var")]
    assert torch.allclose(running_var, torch.full_like(running_var, 0.5))
    assert np.isclose(mifa.last_diagnostics["min_running_var"], 0.5)
    assert mifa.last_diagnostics["nonfinite_aggregate_tensors"] == 0

    # Only fresh buffers participate next round; stale BN statistics are not
    # replayed as though they were gradients.
    clients[0].model.bn.running_var.fill_(0.3)
    mifa.update_mifa(clients[0], global_model, rounds=2)
    result = mifa.aggregation_mifa(global_model, rounds=2, client_weights=[0.25, 0.75])
    running_var = result[state_names.index("bn.running_var")]
    assert torch.allclose(running_var, torch.full_like(running_var, 0.3))


def test_conflict_probe_is_read_only_and_measures_known_geometry():
    global_model = TinyVectorNet([0.0, 0.0])
    base_args = args(num_clients=2, lr=0.5)
    probe_args = args(num_clients=2, lr=0.5)
    probe_args.mifa_conflict_probe = 1
    plain = MIFA(global_model, torch.device("cpu"), base_args, params={"mifa_weight_decay": 0.0})
    probe = MIFA(global_model, torch.device("cpu"), probe_args, params={"mifa_weight_decay": 0.0})

    first_round = [
        SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0])),
        SimpleNamespace(cid=1, model=TinyVectorNet([-0.5, 0.5])),
    ]
    for aggregator in (plain, probe):
        for client in first_round:
            aggregator.update_mifa(client, global_model, rounds=1)
        aggregator.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])

    # Round 2 refreshes only client 0.  Client 1 remains stale with update
    # [-1, 1], which is opposed to the fresh [1, 0] direction.
    fresh = SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0]))
    for aggregator in (plain, probe):
        aggregator.update_mifa(fresh, global_model, rounds=2)
    plain_result = plain.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])
    probe_result = probe.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])

    assert all(torch.equal(left, right) for left, right in zip(plain_result, probe_result))
    diag = probe.last_diagnostics
    assert diag["probe_stale_seen_count"] == 1
    assert diag["probe_stale_conflict_count"] == 1
    assert np.isclose(diag["probe_stale_conflict_weight_fraction"], 1.0)
    assert np.isclose(diag["probe_stale_cosine_weighted_mean"], -1.0 / np.sqrt(2.0))
    assert np.isclose(diag["probe_counterfactual_correction_ratio"], 1.0)


def test_conflict_probe_reports_zero_for_aligned_stale_cache():
    global_model = TinyVectorNet([0.0, 0.0])
    probe_args = args(num_clients=2, lr=0.5)
    probe_args.mifa_conflict_probe = 1
    probe = MIFA(global_model, torch.device("cpu"), probe_args, params={"mifa_weight_decay": 0.0})
    clients = [
        SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0])),
        SimpleNamespace(cid=1, model=TinyVectorNet([0.5, 0.5])),
    ]
    for client in clients:
        probe.update_mifa(client, global_model, rounds=1)
    probe.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])
    probe.update_mifa(clients[0], global_model, rounds=2)
    probe.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])
    diag = probe.last_diagnostics
    assert diag["probe_stale_conflict_count"] == 0
    assert np.isclose(diag["probe_stale_conflict_weight_fraction"], 0.0)
    assert np.isclose(diag["probe_counterfactual_correction_ratio"], 0.0)


def test_conflict_correction_matches_parameter_free_projection_formula():
    global_model = TinyVectorNet([0.0, 0.0])
    plain_args = args(num_clients=2, lr=0.5)
    cca_args = args(num_clients=2, lr=0.5)
    cca_args.mifa_conflict_correction = 1
    plain = MIFA(global_model, torch.device("cpu"), plain_args, params={"mifa_weight_decay": 0.0})
    cca = MIFA(global_model, torch.device("cpu"), cca_args, params={"mifa_weight_decay": 0.0})
    first_round = [
        SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0])),
        SimpleNamespace(cid=1, model=TinyVectorNet([-0.5, 0.5])),
    ]
    for aggregator in (plain, cca):
        for client in first_round:
            aggregator.update_mifa(client, global_model, rounds=1)
        aggregator.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])

    fresh = SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0]))
    for aggregator in (plain, cca):
        aggregator.update_mifa(fresh, global_model, rounds=2)
    plain_result = plain.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])
    cca_result = cca.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])

    # Original aggregate pseudo-update is [0, 0.5].  Projecting stale
    # [-1, 1] against fresh [1, 0] gives [0, 1], hence corrected aggregate
    # [0.5, 0.5].  Server lr is 0.5.
    assert torch.allclose(plain_result[0], torch.tensor([0.0, 0.25]))
    assert torch.allclose(cca_result[0], torch.tensor([0.25, 0.25]))
    assert cca.last_diagnostics["cca_applied"] == 1
    assert np.isclose(cca.last_diagnostics["cca_correction_scale"], 0.5)


def test_scale_normalized_cca_halves_a_unit_ratio_correction():
    global_model = TinyVectorNet([0.0, 0.0])
    sn_args = args(num_clients=2, lr=0.5)
    sn_args.mifa_conflict_correction = 1
    sn_args.cca_mode = "scale-normalized"
    sn = MIFA(global_model, torch.device("cpu"), sn_args, params={"mifa_weight_decay": 0.0})
    first_round = [
        SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0])),
        SimpleNamespace(cid=1, model=TinyVectorNet([-0.5, 0.5])),
    ]
    for client in first_round:
        sn.update_mifa(client, global_model, rounds=1)
    sn.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])
    sn.update_mifa(first_round[0], global_model, rounds=2)

    result = sn.aggregation_mifa(
        global_model, rounds=2, client_weights=[0.5, 0.5]
    )

    # Raw r=1 gives lambda=1/(1+r)=1/2.  Relative to the plain result
    # [0, 0.25], SN-CCA therefore adds [0.125, 0].
    assert torch.allclose(result[0], torch.tensor([0.125, 0.25]))
    diag = sn.last_diagnostics
    assert diag["cca_mode"] == "scale-normalized"
    assert np.isclose(diag["cca_raw_correction_ratio"], 1.0)
    assert np.isclose(diag["cca_soft_lambda"], 0.5)
    assert np.isclose(diag["cca_effective_correction_scale"], 0.25)
    assert np.isclose(diag["cca_effective_correction_ratio"], 0.5)


def test_scale_normalized_cca_multiplier_limits_every_finite_ratio():
    assert np.isclose(MIFA._cca_multiplier("scale-normalized", 0.0), 1.0)
    assert np.isclose(MIFA._cca_multiplier("scale-normalized", 1.0), 0.5)
    for ratio in (1e-12, 0.25, 1.0, 1e6):
        multiplier = MIFA._cca_multiplier("scale-normalized", ratio)
        assert 0.0 < multiplier <= 1.0
        assert ratio * multiplier < 1.0
    assert MIFA._cca_multiplier("hard", 1e6) == 1.0


def test_scale_normalized_cca_preserves_fresh_batchnorm_buffers():
    global_model = TinyBNNet()
    sn_args = args(num_clients=2, lr=0.5)
    sn_args.mifa_conflict_correction = 1
    sn_args.cca_mode = "scale-normalized"
    sn = MIFA(global_model, torch.device("cpu"), sn_args, params={"mifa_weight_decay": 0.0})

    first_round = []
    for cid, (offset, running_var) in enumerate(((0.5, 0.2), (-0.5, 0.6))):
        local = TinyBNNet()
        local.load_state_dict(global_model.state_dict())
        local.fc.weight.data.add_(offset)
        local.bn.running_var.fill_(running_var)
        first_round.append(SimpleNamespace(cid=cid, model=local))
        sn.update_mifa(first_round[-1], global_model, rounds=1)
    sn.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])

    fresh = TinyBNNet()
    fresh.load_state_dict(global_model.state_dict())
    fresh.fc.weight.data.add_(0.5)
    fresh.bn.running_var.fill_(0.3)
    sn.update_mifa(SimpleNamespace(cid=0, model=fresh), global_model, rounds=2)
    result = sn.aggregation_mifa(
        global_model, rounds=2, client_weights=[0.5, 0.5]
    )
    state_names = [name for name, _ in global_model.state_dict().items()]
    running_var = result[state_names.index("bn.running_var")]
    assert torch.allclose(running_var, torch.full_like(running_var, 0.3))


def test_subspace_normalized_cca_uses_previous_span_and_sn_cap():
    global_model = TinyVectorNet([0.0, 0.0])
    sub_args = args(num_clients=2, lr=0.5)
    sub_args.mifa_conflict_correction = 1
    sub_args.cca_mode = "subspace-normalized"
    sub = MIFA(
        global_model, torch.device("cpu"), sub_args,
        params={"mifa_weight_decay": 0.0},
    )
    e1 = torch.tensor([1.0, 0.0])
    sub.reference_history = [e1.clone() for _ in range(10)]
    sub.reference_history_gram = np.ones((10, 10), dtype=np.float64)
    sub.update_table[0][0] = torch.tensor([1.0, 1.0])
    sub.update_table[1][0] = torch.tensor([-1.0, 1.0])
    sub.seen[:] = True
    sub.updated_this_round = {0}

    result = sub.aggregation_mifa(
        global_model, rounds=11, client_weights=[0.5, 0.5]
    )

    # The current reference [1,1] is denoised to span(e1)=[1,0].  The
    # uncorrected aggregate is [0,1], raw scale=1/2, r=1/2 and therefore
    # lambda=2/3.  The effective correction is (1/3)*e1 before server lr.
    assert torch.allclose(result[0], torch.tensor([1.0 / 6.0, 0.5]), atol=1e-7)
    diag = sub.last_diagnostics
    assert diag["subspace_cca_ready"] == 1
    assert diag["subspace_cca_history_count"] == 10
    assert np.isclose(diag["subspace_cca_reference_norm"], 1.0)
    assert np.isclose(diag["subspace_cca_reference_norm_ratio"], 1.0 / np.sqrt(2.0))
    assert np.isclose(diag["subspace_cca_projection_residual"], 1.0 / np.sqrt(2.0))
    assert np.isclose(diag["cca_correction_scale"], 0.5)
    assert np.isclose(diag["cca_raw_correction_ratio"], 0.5)
    assert np.isclose(diag["cca_soft_lambda"], 2.0 / 3.0)
    assert np.isclose(diag["cca_effective_correction_scale"], 1.0 / 3.0)
    assert diag["cca_applied"] == 1


def test_subspace_normalized_cca_is_exactly_off_before_window_is_full():
    global_model = TinyVectorNet([0.0, 0.0])
    sub_args = args(num_clients=2, lr=0.5)
    sub_args.mifa_conflict_correction = 1
    sub_args.cca_mode = "subspace-normalized"
    sub = MIFA(
        global_model, torch.device("cpu"), sub_args,
        params={"mifa_weight_decay": 0.0},
    )
    e1 = torch.tensor([1.0, 0.0])
    sub.reference_history = [e1.clone() for _ in range(9)]
    sub.reference_history_gram = np.ones((9, 9), dtype=np.float64)
    sub.update_table[0][0] = torch.tensor([1.0, 1.0])
    sub.update_table[1][0] = torch.tensor([-1.0, 1.0])
    sub.seen[:] = True
    sub.updated_this_round = {0}

    result = sub.aggregation_mifa(
        global_model, rounds=10, client_weights=[0.5, 0.5]
    )
    assert torch.equal(result[0], torch.tensor([0.0, 0.5]))
    diag = sub.last_diagnostics
    assert diag["subspace_cca_ready"] == 0
    assert diag["subspace_cca_history_count"] == 9
    assert diag["cca_applied"] == 0
    assert np.isclose(diag["cca_effective_correction_scale"], 0.0)
    assert len(sub.reference_history) == 10


def test_cache_reliability_probe_matches_closed_form_and_is_read_only():
    orthogonal = MIFA._cache_reliability_event(
        cid=3,
        age=7,
        old_update=[torch.tensor([1.0, 0.0])],
        new_update=[torch.tensor([0.0, 1.0])],
    )
    assert orthogonal["cid"] == 3
    assert orthogonal["age"] == 7
    assert np.isclose(orthogonal["bounded_error"], 1.0 / np.sqrt(2.0))
    assert np.isclose(orthogonal["cosine"], 0.0)
    assert np.isclose(orthogonal["norm_drift"], 0.0)

    global_model = TinyVectorNet([0.0, 0.0])
    plain_args = args(num_clients=2, lr=0.5)
    probe_args = args(num_clients=2, lr=0.5)
    probe_args.mifa_cache_reliability_probe = 1
    plain = MIFA(global_model, torch.device("cpu"), plain_args, params={"mifa_weight_decay": 0.0})
    probe = MIFA(global_model, torch.device("cpu"), probe_args, params={"mifa_weight_decay": 0.0})
    first = SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0]))
    refreshed = SimpleNamespace(cid=0, model=TinyVectorNet([0.0, 0.5]))
    for aggregator in (plain, probe):
        aggregator.update_mifa(first, global_model, rounds=1)
        aggregator.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])
        aggregator.update_mifa(refreshed, global_model, rounds=4)
    plain_result = plain.aggregation_mifa(
        global_model, rounds=4, client_weights=[0.5, 0.5]
    )
    probe_result = probe.aggregation_mifa(
        global_model, rounds=4, client_weights=[0.5, 0.5]
    )
    assert all(torch.equal(left, right) for left, right in zip(plain_result, probe_result))
    diag = probe.last_diagnostics
    assert diag["cacheprobe_enabled"] == 1
    assert diag["cacheprobe_eligible_count"] == 1
    assert diag["cacheprobe_finite_count"] == 1
    assert json.loads(diag["cacheprobe_cids_json"]) == [0]
    assert json.loads(diag["cacheprobe_ages_json"]) == [3]
    assert np.isclose(
        json.loads(diag["cacheprobe_bounded_errors_json"])[0],
        1.0 / np.sqrt(2.0),
    )
    assert np.isclose(json.loads(diag["cacheprobe_cosines_json"])[0], 0.0)


def test_conflict_correction_leaves_aligned_cache_unchanged():
    global_model = TinyVectorNet([0.0, 0.0])
    plain_args = args(num_clients=2, lr=0.5)
    cca_args = args(num_clients=2, lr=0.5)
    cca_args.mifa_conflict_correction = 1
    plain = MIFA(global_model, torch.device("cpu"), plain_args, params={"mifa_weight_decay": 0.0})
    cca = MIFA(global_model, torch.device("cpu"), cca_args, params={"mifa_weight_decay": 0.0})
    clients = [
        SimpleNamespace(cid=0, model=TinyVectorNet([0.5, 0.0])),
        SimpleNamespace(cid=1, model=TinyVectorNet([0.5, 0.5])),
    ]
    for aggregator in (plain, cca):
        for client in clients:
            aggregator.update_mifa(client, global_model, rounds=1)
        aggregator.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])
        aggregator.update_mifa(clients[0], global_model, rounds=2)
    plain_result = plain.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])
    cca_result = cca.aggregation_mifa(global_model, rounds=2, client_weights=[0.5, 0.5])
    assert all(torch.equal(left, right) for left, right in zip(plain_result, cca_result))
    assert cca.last_diagnostics["cca_applied"] == 0
    assert np.isclose(cca.last_diagnostics["cca_correction_scale"], 0.0)


def test_layerwise_conflict_probe_is_read_only_and_localizes_head_conflict():
    global_model = TinyGroupedNet()
    plain_args = args(num_clients=2, lr=0.5)
    probe_args = args(num_clients=2, lr=0.5)
    probe_args.mifa_layerwise_conflict_probe = 1
    plain = MIFA(global_model, torch.device("cpu"), plain_args, params={"mifa_weight_decay": 0.0})
    probe = MIFA(global_model, torch.device("cpu"), probe_args, params={"mifa_weight_decay": 0.0})

    # Pseudo-updates are fresh [representation=1, head=1] and stale
    # [representation=1, head=-3].  Conflict is therefore isolated in the
    # final linear head, while the earlier linear representation is aligned.
    first_round = [
        SimpleNamespace(cid=0, model=TinyGroupedNet(0.5, 0.5)),
        SimpleNamespace(cid=1, model=TinyGroupedNet(0.5, -1.5)),
    ]
    for aggregator in (plain, probe):
        for client in first_round:
            aggregator.update_mifa(client, global_model, rounds=1)
        aggregator.aggregation_mifa(
            global_model, rounds=1, client_weights=[0.5, 0.5]
        )
        aggregator.update_mifa(first_round[0], global_model, rounds=2)

    plain_result = plain.aggregation_mifa(
        global_model, rounds=2, client_weights=[0.5, 0.5]
    )
    probe_result = probe.aggregation_mifa(
        global_model, rounds=2, client_weights=[0.5, 0.5]
    )
    assert all(torch.equal(left, right) for left, right in zip(plain_result, probe_result))
    diag = probe.last_diagnostics
    assert diag["layerprobe_enabled"] == 1
    assert diag["layerprobe_head_module"] == "head"
    assert np.isclose(diag["layerprobe_head_conflict_weight_fraction"], 1.0)
    assert np.isclose(diag["layerprobe_representation_conflict_weight_fraction"], 0.0)
    assert np.isclose(diag["layerprobe_head_local_raw_correction_ratio"], 1.5)
    assert np.isclose(diag["layerprobe_representation_local_raw_correction_ratio"], 0.0)
    assert np.isclose(diag["layerprobe_head_global_correction_energy_fraction"], 0.5)
    assert np.isclose(diag["layerprobe_representation_global_correction_energy_fraction"], 0.5)


def test_temporal_reference_probe_recovers_known_rank_and_span():
    probe_args = args(num_clients=2, lr=0.5)
    probe_args.mifa_temporal_reference_probe = 1
    probe = MIFA(
        TinyVectorNet([0.0, 0.0]),
        torch.device("cpu"),
        probe_args,
        params={"mifa_weight_decay": 0.0},
    )
    identity_rank, identity_top1 = probe._gram_effective_rank(np.eye(3))
    one_rank, one_top1 = probe._gram_effective_rank(np.ones((3, 3)))
    assert np.isclose(identity_rank, 3.0)
    assert np.isclose(identity_top1, 1.0 / 3.0)
    assert np.isclose(one_rank, 1.0)
    assert np.isclose(one_top1, 1.0)

    fresh_pair = np.eye(2)
    first = probe._temporal_reference_diagnostics(
        torch.tensor([1.0, 0.0]), fresh_pair
    )
    second = probe._temporal_reference_diagnostics(
        torch.tensor([0.0, 1.0]), fresh_pair
    )
    third = probe._temporal_reference_diagnostics(
        torch.tensor([1.0, 1.0]), fresh_pair
    )
    assert np.isclose(first["refprobe_fresh_effective_rank"], 2.0)
    assert np.isclose(second["refprobe_previous_cosine"], 0.0)
    assert np.isclose(second["refprobe_history_span_residual"], 1.0)
    assert np.isclose(third["refprobe_history_effective_rank"], 2.0)
    assert np.isclose(third["refprobe_history_span_residual"], 0.0, atol=1e-7)
    assert len(probe.reference_history) == 3


def test_geometry_probe_is_read_only_and_finds_redundant_subset():
    global_model = TinyVectorNet([0.0, 0.0])
    plain_args = args(num_clients=4, lr=0.5)
    probe_args = args(num_clients=4, lr=0.5)
    probe_args.mifa_geometry_probe = 1
    plain = MIFA(global_model, torch.device("cpu"), plain_args, params={"mifa_weight_decay": 0.0})
    probe = MIFA(global_model, torch.device("cpu"), probe_args, params={"mifa_weight_decay": 0.0})
    clients = [
        SimpleNamespace(cid=0, model=TinyVectorNet([0.50, 0.00])),
        SimpleNamespace(cid=1, model=TinyVectorNet([0.45, 0.05])),
        SimpleNamespace(cid=2, model=TinyVectorNet([0.00, 0.50])),
        SimpleNamespace(cid=3, model=TinyVectorNet([0.05, 0.45])),
    ]
    for aggregator in (plain, probe):
        for client in clients:
            aggregator.update_mifa(client, global_model, rounds=1)

    diag = probe.selection_geometry_diagnostics(
        active_ids=[0, 1, 2, 3],
        selected_ids=[0, 1],
        candidate_ids=[0, 1, 2, 3],
        client_weights=[0.25, 0.25, 0.25, 0.25],
        rounds=1,
    )
    assert diag["geom_active_cache_fraction"] == 1.0
    assert diag["geom_selected_cache_fraction"] == 1.0
    assert diag["geom_actual_coverage_error"] > diag["geom_oracle_coverage_error"]
    assert diag["geom_reducible_fraction"] > 0.80
    assert diag["geom_oracle_center_count"] == 2

    plain_result = plain.aggregation_mifa(
        global_model, rounds=1, client_weights=[0.25, 0.25, 0.25, 0.25]
    )
    probe_result = probe.aggregation_mifa(
        global_model, rounds=1, client_weights=[0.25, 0.25, 0.25, 0.25]
    )
    assert all(torch.equal(left, right) for left, right in zip(plain_result, probe_result))
    assert np.isclose(probe.last_diagnostics["geom_reducible_fraction"], diag["geom_reducible_fraction"])


def test_ht_innovation_matches_known_horvitz_thompson_formula():
    global_model = TinyNet(0.0)
    ht_args = args(num_clients=2, lr=0.5)
    ht_args.mifa_ht_innovation = 1
    mifa = MIFA(global_model, torch.device("cpu"), ht_args, params={"mifa_weight_decay": 0.0})
    mifa.set_sampling_inclusion_probabilities({0: 0.5}, rounds=1)
    mifa.update_mifa(DummyClient(0, 0.5), global_model, rounds=1)

    # The fresh pseudo-update is 1.  Current-cache MIFA contributes 0.5;
    # HT innovation adds 0.5*(1/0.5-1)=0.5, so the server delta is
    # lr*(0.5+0.5)=0.5.
    assert np.isclose(mifa.sampling_feedback([0])[0], 1.0)
    result = mifa.aggregation_mifa(
        global_model, rounds=1, client_weights=[0.5, 0.5]
    )
    assert np.isclose(scalar(result), 0.5)
    assert mifa.last_diagnostics["ht_innovation_applied"] == 1
    assert np.isclose(mifa.last_diagnostics["ht_importance_factor_max"], 2.0)


def test_ht_probability_one_preserves_weighted_mifa_update():
    global_model = TinyNet(0.0)
    plain = MIFA(global_model, torch.device("cpu"), args(), params={"mifa_weight_decay": 0.0})
    ht_args = args()
    ht_args.mifa_ht_innovation = 1
    ht = MIFA(global_model, torch.device("cpu"), ht_args, params={"mifa_weight_decay": 0.0})
    client = DummyClient(0, 0.5)
    plain.update_mifa(client, global_model, rounds=1)
    ht.set_sampling_inclusion_probabilities({0: 1.0}, rounds=1)
    ht.update_mifa(client, global_model, rounds=1)
    plain_result = plain.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])
    ht_result = ht.aggregation_mifa(global_model, rounds=1, client_weights=[0.5, 0.5])
    assert all(torch.equal(left, right) for left, right in zip(plain_result, ht_result))
    assert np.isclose(ht.last_diagnostics["ht_innovation_correction_norm"], 0.0)


def main():
    tests = [
        test_weighted_full_participation_matches_weighted_fedavg,
        test_cold_cache_mass_is_not_renormalized,
        test_legacy_uniform_behavior_is_preserved,
        test_strategy_derives_fixed_data_fractions,
        test_invalid_weights_fail_loudly,
        test_batchnorm_buffers_use_fresh_absolute_average,
        test_conflict_probe_is_read_only_and_measures_known_geometry,
        test_conflict_probe_reports_zero_for_aligned_stale_cache,
        test_conflict_correction_matches_parameter_free_projection_formula,
        test_scale_normalized_cca_halves_a_unit_ratio_correction,
        test_scale_normalized_cca_multiplier_limits_every_finite_ratio,
        test_scale_normalized_cca_preserves_fresh_batchnorm_buffers,
        test_subspace_normalized_cca_uses_previous_span_and_sn_cap,
        test_subspace_normalized_cca_is_exactly_off_before_window_is_full,
        test_cache_reliability_probe_matches_closed_form_and_is_read_only,
        test_conflict_correction_leaves_aligned_cache_unchanged,
        test_layerwise_conflict_probe_is_read_only_and_localizes_head_conflict,
        test_temporal_reference_probe_recovers_known_rank_and_span,
        test_geometry_probe_is_read_only_and_finds_redundant_subset,
        test_ht_innovation_matches_known_horvitz_thompson_formula,
        test_ht_probability_one_preserves_weighted_mifa_update,
    ]
    for test in tests:
        test()
        print("[ok]", test.__name__)
    print("All weighted-MIFA tests passed.")


if __name__ == "__main__":
    main()
