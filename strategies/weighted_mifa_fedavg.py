"""Objective-consistent memory aggregation for protocol-v2 experiments.

The legacy MIFA path averages one cached pseudo-gradient per client with
weight 1/N.  FedAPQ's manuscript objective is data weighted, so this strategy
uses fixed client data fractions instead.  Unseen clients keep a zero cache;
their weights are deliberately not redistributed during cold start.
"""

from __future__ import annotations

import numpy as np

from .fedavg import FedAvg
from .mifa import MIFA


class WeightedMIFAFedAvg(FedAvg):
    def __init__(self, device, args, params):
        super().__init__(device=device, args=args, params=params)
        self.params = params
        self.mifa = None
        self.client_weights = None

    def _initialization(self, **kwargs) -> None:
        global_model = kwargs["global_model"]
        client_list = kwargs["client_list"]
        sizes = np.asarray([len(client.trainLoader.dataset) for client in client_list], dtype=float)
        if sizes.shape != (self.args.num_clients,) or not np.all(np.isfinite(sizes)):
            raise ValueError("Unable to derive one finite training-set size per client.")
        if np.any(sizes < 0) or float(sizes.sum()) <= 0:
            raise ValueError("Client training-set sizes must be non-negative with positive total mass.")
        self.client_weights = sizes / sizes.sum()
        self.mifa = MIFA(global_model, self.device, self.args, self.params)

    def _server_train_func(self, cid, rounds, client_list, **kwargs) -> None:
        result = client_list[cid].train()
        train_loss, train_acc = result["train_loss"], result["train_acc"]
        print("[Client {}] loss: {:.4f}, acc: {:.4f}".format(cid, train_loss, train_acc))

        global_model = kwargs["global_model"]
        self.mifa.update_mifa(
            client=client_list[cid],
            global_model=global_model,
            rounds=rounds,
        )

    def _server_agg_func(self, rounds, client_list, active_clients, global_model):
        if self.mifa is None or self.client_weights is None:
            raise RuntimeError("WeightedMIFAFedAvg must be initialized before aggregation.")
        return self.mifa.aggregation_mifa(
            global_model=global_model,
            rounds=rounds,
            client_weights=self.client_weights,
        )

    def record_selection_geometry(
            self, active_ids, selected_ids, candidate_ids, rounds=None):
        if self.mifa is None or self.client_weights is None:
            raise RuntimeError("WeightedMIFAFedAvg must be initialized before geometry probing.")
        return self.mifa.selection_geometry_diagnostics(
            active_ids=active_ids,
            selected_ids=selected_ids,
            candidate_ids=candidate_ids,
            client_weights=self.client_weights,
            rounds=rounds,
        )

    def set_sampling_inclusion_probabilities(self, probabilities, rounds=None):
        if self.mifa is None:
            raise RuntimeError("WeightedMIFAFedAvg must be initialized before sampling.")
        self.mifa.set_sampling_inclusion_probabilities(probabilities, rounds=rounds)

    def sampling_feedback(self, selected_ids):
        if self.mifa is None:
            raise RuntimeError("WeightedMIFAFedAvg must be initialized before sampling feedback.")
        return self.mifa.sampling_feedback(selected_ids)

    def round_diagnostics(self):
        return dict(self.mifa.last_diagnostics) if self.mifa is not None else {}
