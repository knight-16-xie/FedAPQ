from typing import List, Tuple
from .fedavg import FedAvg
import numpy as np
import copy
import torch
from functools import reduce
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.optimizer import required
from collections import OrderedDict
import json



class MIFA():
    """Memory of latest client *parameter* updates (Gu et al., NeurIPS 2021).

    MIFA is defined for the optimization vector.  PyTorch ``state_dict`` also
    contains non-parameter buffers such as BatchNorm running means/variances.
    Replaying differences of those buffers as stale pseudo-gradients can make a
    running variance negative and produce NaN evaluation losses.  Trainable
    parameters therefore use MIFA memory, while floating-point buffers use a
    fresh-client weighted average and integer buffers pass through unchanged.

    Protocol-v2 fixes:

    - device-safe: client models live on CPU after training (client.py moves
      them back), so cached updates are kept on the GLOBAL model's device and
      client tensors are moved explicitly (G0.6 audit fix);
    - float-only: pseudo-gradients are computed only for floating-point state
      entries; integer buffers (e.g. BN num_batches_tracked) pass through from
      the global model;
    - lr alignment: the pseudo-gradient scale defaults to the CLIENT lr
      (args.lr) so G_i = (local - global)/lr matches the lr that produced the
      update; the legacy inverse-decay reconstruction lr is opt-in via
      params['mifa_lr_decay'] (off = stale updates replayed unscaled, as in
      the original MIFA).
    """

    def __init__(self, model, device, args, params=None):
        self.args = args
        self.device = device
        params = params or {}
        lr = float(params.get("mifa_lr", getattr(args, "lr", 0.08)))
        weight_decay = params.get("mifa_weight_decay", 0.001)
        self.lr_decay = bool(params.get("mifa_lr_decay", False))

        self.optimizer = GD(model.parameters(), lr=lr, weight_decay=weight_decay)
        self._state_names = [name for name, _ in model.state_dict().items()]
        parameter_names = set(dict(model.named_parameters()))
        self._parameter_mask = [name in parameter_names for name in self._state_names]
        linear_modules = [
            name for name, module in model.named_modules()
            if name and isinstance(module, torch.nn.Linear)
        ]
        self._layer_probe_head_module = linear_modules[-1] if linear_modules else ""
        self._layer_probe_groups = []
        for name, is_parameter in zip(self._state_names, self._parameter_mask):
            if not is_parameter:
                self._layer_probe_groups.append(None)
            elif self._layer_probe_head_module and (
                name == self._layer_probe_head_module
                or name.startswith(self._layer_probe_head_module + ".")
            ):
                self._layer_probe_groups.append("head")
            elif any(name == module or name.startswith(module + ".") for module in linear_modules):
                self._layer_probe_groups.append("representation")
            else:
                self._layer_probe_groups.append("backbone")
        self._float_mask = [torch.is_floating_point(v) for _, v in model.state_dict().items()]
        self.update_table = self.initialize_mifa(model)  # store previous updates
        self.buffer_table = self.initialize_buffers(model)
        self.seen = np.zeros(self.args.num_clients, dtype=bool)
        self.last_update_round = np.full(self.args.num_clients, -1, dtype=int)
        self.update_norm = np.zeros(self.args.num_clients, dtype=float)
        self.updated_this_round = set()
        self.conflict_probe = bool(int(getattr(args, "mifa_conflict_probe", 0)))
        self.layerwise_conflict_probe = bool(
            int(getattr(args, "mifa_layerwise_conflict_probe", 0))
        )
        self.conflict_correction = bool(int(getattr(args, "mifa_conflict_correction", 0)))
        self.cca_mode = str(getattr(args, "cca_mode", "hard"))
        if self.cca_mode not in {"hard", "scale-normalized", "subspace-normalized"}:
            raise ValueError(
                "cca_mode must be 'hard', 'scale-normalized', or "
                "'subspace-normalized', got {!r}.".format(self.cca_mode)
            )
        self.temporal_reference_probe = bool(
            int(getattr(args, "mifa_temporal_reference_probe", 0))
        ) or self.cca_mode == "subspace-normalized"
        self.cache_reliability_probe = bool(
            int(getattr(args, "mifa_cache_reliability_probe", 0))
        )
        self.cache_reliability_events_this_round = []
        self.reference_probe_window = 10
        self.reference_probe_ema_alpha = 0.2
        self.reference_history = []
        self.reference_history_gram = np.empty((0, 0), dtype=np.float64)
        self.reference_ema = None
        self.cca_reference_this_round = None
        self.geometry_probe = bool(int(getattr(args, "mifa_geometry_probe", 0)))
        self.ht_innovation = bool(int(getattr(args, "mifa_ht_innovation", 0)))
        self.innovation_this_round = {}
        self.sampling_inclusion_probabilities = {}
        self.sampling_probability_round = None
        self.last_diagnostics = {}
        self.last_selection_diagnostics = {}


    def initialize_mifa(self, global_model):
        model_param = self.get_parameters(global_model)
        update_table = [
            [torch.zeros_like(p, device=self.device) if is_param else None
             for p, is_param in zip(model_param, self._parameter_mask)]
            for _ in range(self.args.num_clients)
        ]
        return update_table


    def initialize_buffers(self, global_model):
        model_state = self.get_parameters(global_model)
        return [
            [None for _ in model_state]
            for _ in range(self.args.num_clients)
        ]


    def update_mifa(self, client, global_model, rounds=None):
        model_param = self.get_parameters(client.model)
        global_param = self.get_parameters(global_model)
        inv_lr = 1.0 / self.optimizer.get_current_lr()

        update = []
        buffers = []
        for local, global_p, is_param, is_float in zip(
                model_param, global_param, self._parameter_mask, self._float_mask):
            if is_param:
                update.append(inv_lr * (local.to(self.device) - global_p.to(self.device)))
                buffers.append(None)
            else:
                update.append(None)
                buffers.append(local.detach().to(self.device).clone() if is_float else None)
        cid = int(client.cid)
        if (
            self.cache_reliability_probe
            and self.seen[cid]
            and rounds is not None
            and self.last_update_round[cid] >= 0
        ):
            self.cache_reliability_events_this_round.append(
                self._cache_reliability_event(
                    cid=cid,
                    age=int(rounds) - int(self.last_update_round[cid]),
                    old_update=self.update_table[cid],
                    new_update=update,
                )
            )
        if self.ht_innovation or (
            (
                self.conflict_probe
                or self.layerwise_conflict_probe
                or self.temporal_reference_probe
                or self.conflict_correction
            )
            and self.seen[cid]
        ):
            self.innovation_this_round[cid] = [
                (new.detach() - old.detach()).clone()
                if new is not None and old is not None else None
                for new, old in zip(update, self.update_table[cid])
            ]
        self.update_table[cid] = update
        self.buffer_table[client.cid] = buffers
        self.seen[client.cid] = True
        if rounds is not None:
            self.last_update_round[client.cid] = int(rounds)
        self.update_norm[client.cid] = float(sum(
            torch.sum(delta.detach().float() ** 2).item()
            for delta in update if delta is not None
        ) ** 0.5)
        self.updated_this_round.add(int(client.cid))


    @staticmethod
    def _cache_reliability_event(cid, age, old_update, new_update):
        """Compare an old cache entry with its fresh replacement.

        The bounded semantic error is in [0, 1] by the triangle inequality.
        All operations are detached read-only reductions and consume no RNG.
        """
        old_norm_sq = 0.0
        new_norm_sq = 0.0
        difference_norm_sq = 0.0
        dot = 0.0
        for old, new in zip(old_update, new_update):
            if old is None or new is None:
                continue
            old_float = old.detach().float()
            new_float = new.detach().float()
            old_norm_sq += torch.sum(old_float ** 2).item()
            new_norm_sq += torch.sum(new_float ** 2).item()
            difference_norm_sq += torch.sum((new_float - old_float) ** 2).item()
            dot += torch.sum(old_float * new_float).item()
        old_norm = float(max(old_norm_sq, 0.0) ** 0.5)
        new_norm = float(max(new_norm_sq, 0.0) ** 0.5)
        difference_norm = float(max(difference_norm_sq, 0.0) ** 0.5)
        denominator = old_norm + new_norm
        bounded_error = (
            float(difference_norm / (denominator + 1e-12))
            if denominator > 1e-12 else float("nan")
        )
        cosine = (
            float(dot / (old_norm * new_norm))
            if old_norm > 1e-12 and new_norm > 1e-12 else float("nan")
        )
        norm_drift = (
            float(abs(new_norm - old_norm) / (denominator + 1e-12))
            if denominator > 1e-12 else float("nan")
        )
        return {
            "cid": int(cid),
            "age": int(age),
            "bounded_error": bounded_error,
            "cosine": float(np.clip(cosine, -1.0, 1.0)) if np.isfinite(cosine) else cosine,
            "norm_drift": norm_drift,
            "old_norm": old_norm,
            "new_norm": new_norm,
            "difference_norm": difference_norm,
        }


    def _cache_reliability_diagnostics(self):
        events = list(self.cache_reliability_events_this_round)
        fields = (
            "cid", "age", "bounded_error", "cosine", "norm_drift",
            "old_norm", "new_norm", "difference_norm",
        )
        diagnostics = {
            "cacheprobe_enabled": 1,
            "cacheprobe_formula": "bounded_l2_sum_norm",
            "cacheprobe_eligible_count": int(len(events)),
        }
        for field in fields:
            values = [event[field] for event in events]
            diagnostics["cacheprobe_" + field + "s_json"] = json.dumps(
                values, separators=(",", ":"), allow_nan=True
            )
        finite = [
            event for event in events
            if (
                np.isfinite(event["age"])
                and np.isfinite(event["bounded_error"])
                and np.isfinite(event["cosine"])
                and np.isfinite(event["norm_drift"])
            )
        ]
        diagnostics["cacheprobe_finite_count"] = int(len(finite))
        diagnostics["cacheprobe_bounded_error_mean"] = (
            float(np.mean([event["bounded_error"] for event in finite]))
            if finite else float("nan")
        )
        diagnostics["cacheprobe_cosine_mean"] = (
            float(np.mean([event["cosine"] for event in finite]))
            if finite else float("nan")
        )
        return diagnostics


    def set_sampling_inclusion_probabilities(self, probabilities, rounds=None):
        """Register positive marginal probabilities for the current fresh set."""
        if not self.ht_innovation:
            raise ValueError(
                "Sampling probabilities were supplied but mifa_ht_innovation is disabled."
            )
        clean = {}
        for cid, probability in dict(probabilities).items():
            cid = int(cid)
            probability = float(probability)
            if cid < 0 or cid >= self.args.num_clients:
                raise ValueError(f"Invalid client id in sampling probabilities: {cid}.")
            if not np.isfinite(probability) or not 0.0 < probability <= 1.0:
                raise ValueError(
                    f"Sampling probability for client {cid} must be in (0,1], got {probability}."
                )
            clean[cid] = probability
        self.sampling_inclusion_probabilities = clean
        self.sampling_probability_round = None if rounds is None else int(rounds)


    def sampling_feedback(self, selected_ids):
        """Return exact fresh-minus-cache norms already available at the server."""
        output = {}
        for cid in map(int, selected_ids):
            innovation = self.innovation_this_round.get(cid)
            if innovation is None:
                raise RuntimeError(f"Missing MIFA innovation feedback for selected client {cid}.")
            norm_sq = sum(
                torch.sum(delta.detach().float() ** 2).item()
                for delta in innovation if delta is not None
            )
            output[cid] = float(max(norm_sq, 0.0) ** 0.5)
        return output


    @staticmethod
    def _safe_weighted_mean(values, value_weights):
        values = np.asarray(values, dtype=float)
        value_weights = np.asarray(value_weights, dtype=float)
        valid = np.isfinite(values) & np.isfinite(value_weights) & (value_weights >= 0.0)
        if not np.any(valid) or float(value_weights[valid].sum()) <= 0.0:
            return float("nan")
        return float(np.average(values[valid], weights=value_weights[valid]))


    @staticmethod
    def _cca_multiplier(mode, raw_correction_ratio):
        """Return the pre-registered CCA interpolation multiplier.

        ``hard`` preserves the legacy correction exactly.  The parameter-free
        ``scale-normalized`` mode uses 1 / (1 + r), where r is the raw
        correction-to-original-aggregate norm ratio.  Consequently its
        effective correction ratio is r / (1 + r), which is always below one
        for every finite non-negative r.
        """
        mode = str(mode)
        ratio = float(raw_correction_ratio)
        if mode == "hard":
            return 1.0
        if mode not in {"scale-normalized", "subspace-normalized"}:
            raise ValueError("Unknown CCA mode: {!r}.".format(mode))
        if not np.isfinite(ratio) or ratio < 0.0:
            raise FloatingPointError(
                "SN-CCA requires a finite non-negative raw correction ratio, got {}.".format(
                    ratio
                )
            )
        return float(1.0 / (1.0 + ratio))


    def _project_reference_onto_history(self, current_reference):
        """Project a raw current reference onto the previous locked window.

        History contains unit-norm references and its Gram matrix is maintained
        by ``_temporal_reference_diagnostics``.  This method is deliberately
        called before the current reference is appended, preventing look-ahead
        leakage.  The Moore--Penrose projection introduces no tuned parameter;
        ``rcond=1e-8`` is a fixed numerical rank tolerance.
        """
        current = current_reference.detach().float().reshape(-1)
        current_norm = float(torch.linalg.vector_norm(current).item())
        output = {
            "subspace_cca_enabled": 1,
            "subspace_cca_window": self.reference_probe_window,
            "subspace_cca_pinv_rcond": 1e-8,
            "subspace_cca_history_count": int(len(self.reference_history)),
            "subspace_cca_ready": 0,
            "subspace_cca_reference_norm": float("nan"),
            "subspace_cca_reference_norm_ratio": float("nan"),
            "subspace_cca_reference_cosine": float("nan"),
            "subspace_cca_projection_residual": float("nan"),
        }
        if (
            len(self.reference_history) < self.reference_probe_window
            or not np.isfinite(current_norm)
            or current_norm <= 1e-12
        ):
            return None, output

        similarities = np.asarray([
            float(torch.dot(reference, current).item())
            for reference in self.reference_history
        ], dtype=np.float64)
        coefficients = np.linalg.pinv(
            self.reference_history_gram, rcond=1e-8
        ) @ similarities
        projected = torch.zeros_like(current)
        for coefficient, reference in zip(coefficients, self.reference_history):
            projected.add_(reference, alpha=float(coefficient))
        projected_norm = float(torch.linalg.vector_norm(projected).item())
        if not np.isfinite(projected_norm):
            raise FloatingPointError("Subspace CCA projection produced a non-finite norm.")
        ratio = float(projected_norm / current_norm)
        cosine = (
            float(torch.dot(current, projected).item() / (current_norm * projected_norm))
            if projected_norm > 1e-12 else float("nan")
        )
        output.update({
            "subspace_cca_ready": 1,
            "subspace_cca_reference_norm": projected_norm,
            "subspace_cca_reference_norm_ratio": ratio,
            "subspace_cca_reference_cosine": cosine,
            "subspace_cca_projection_residual": float(
                torch.linalg.vector_norm(current - projected).item() / current_norm
            ),
        })
        return projected, output


    @staticmethod
    def _gram_effective_rank(gram):
        """Participation-ratio effective rank of a finite PSD Gram matrix."""
        gram = np.asarray(gram, dtype=np.float64)
        if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.size == 0:
            return float("nan"), float("nan")
        eigenvalues = np.linalg.eigvalsh(0.5 * (gram + gram.T))
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        total = float(eigenvalues.sum())
        square_sum = float(np.square(eigenvalues).sum())
        if total <= 1e-12 or square_sum <= 1e-24:
            return float("nan"), float("nan")
        effective_rank = float(total * total / square_sum)
        top1_fraction = float(eigenvalues[-1] / total)
        return effective_rank, top1_fraction


    def _temporal_reference_diagnostics(self, current_reference, fresh_pair_dot):
        """Measure fresh-reference geometry and update read-only history state."""
        diagnostics = {
            "refprobe_enabled": 1,
            "refprobe_window": self.reference_probe_window,
            "refprobe_ema_alpha": self.reference_probe_ema_alpha,
            "refprobe_fresh_client_count": int(fresh_pair_dot.shape[0]),
            "refprobe_fresh_pair_cosine_mean": float("nan"),
            "refprobe_fresh_pair_cosine_p10": float("nan"),
            "refprobe_fresh_pair_positive_fraction": float("nan"),
            "refprobe_fresh_effective_rank": float("nan"),
            "refprobe_fresh_top1_energy_fraction": float("nan"),
            "refprobe_previous_cosine": float("nan"),
            "refprobe_ema_cosine": float("nan"),
            "refprobe_history_count": int(len(self.reference_history)),
            "refprobe_history_effective_rank": float("nan"),
            "refprobe_history_top1_energy_fraction": float("nan"),
            "refprobe_history_span_residual": float("nan"),
        }

        pair_dot = np.asarray(fresh_pair_dot, dtype=np.float64)
        pair_norm = np.sqrt(np.clip(np.diag(pair_dot), 0.0, None))
        denom = pair_norm[:, None] * pair_norm[None, :]
        pair_cosine = np.zeros_like(pair_dot)
        valid = denom > 1e-24
        pair_cosine[valid] = pair_dot[valid] / denom[valid]
        pair_cosine = np.clip(pair_cosine, -1.0, 1.0)
        if pair_cosine.shape[0] >= 2:
            off_diagonal = pair_cosine[np.triu_indices(pair_cosine.shape[0], 1)]
            diagnostics["refprobe_fresh_pair_cosine_mean"] = float(np.mean(off_diagonal))
            diagnostics["refprobe_fresh_pair_cosine_p10"] = float(
                np.percentile(off_diagonal, 10)
            )
            diagnostics["refprobe_fresh_pair_positive_fraction"] = float(
                np.mean(off_diagonal > 0.0)
            )
        fresh_rank, fresh_top1 = self._gram_effective_rank(pair_cosine)
        diagnostics["refprobe_fresh_effective_rank"] = fresh_rank
        diagnostics["refprobe_fresh_top1_energy_fraction"] = fresh_top1

        current = current_reference.detach().float().reshape(-1)
        current_norm = float(torch.linalg.vector_norm(current).item())
        if not np.isfinite(current_norm) or current_norm <= 1e-12:
            return diagnostics
        current = (current / current_norm).detach().clone()

        history_count = len(self.reference_history)
        diagnostics["refprobe_history_count"] = int(history_count)
        if history_count:
            similarities = np.asarray([
                float(torch.dot(reference, current).item())
                for reference in self.reference_history
            ], dtype=np.float64)
            diagnostics["refprobe_previous_cosine"] = float(similarities[-1])
            history_rank, history_top1 = self._gram_effective_rank(
                self.reference_history_gram
            )
            diagnostics["refprobe_history_effective_rank"] = history_rank
            diagnostics["refprobe_history_top1_energy_fraction"] = history_top1
            projection_sq = float(
                similarities
                @ np.linalg.pinv(self.reference_history_gram, rcond=1e-8)
                @ similarities
            )
            projection_sq = float(np.clip(projection_sq, 0.0, 1.0))
            if projection_sq > 1.0 - 1e-7:
                projection_sq = 1.0
            diagnostics["refprobe_history_span_residual"] = float(
                np.sqrt(max(0.0, 1.0 - projection_sq))
            )
        else:
            similarities = np.empty(0, dtype=np.float64)

        if self.reference_ema is not None:
            ema_norm = float(torch.linalg.vector_norm(self.reference_ema).item())
            if ema_norm > 1e-12:
                diagnostics["refprobe_ema_cosine"] = float(
                    torch.dot(self.reference_ema / ema_norm, current).item()
                )

        if history_count:
            expanded = np.empty((history_count + 1, history_count + 1), dtype=np.float64)
            expanded[:-1, :-1] = self.reference_history_gram
            expanded[-1, :-1] = similarities
            expanded[:-1, -1] = similarities
            expanded[-1, -1] = 1.0
        else:
            expanded = np.ones((1, 1), dtype=np.float64)
        expanded_history = [*self.reference_history, current]
        if len(expanded_history) > self.reference_probe_window:
            expanded_history = expanded_history[-self.reference_probe_window:]
            expanded = expanded[-self.reference_probe_window:, -self.reference_probe_window:]
        self.reference_history = expanded_history
        self.reference_history_gram = expanded
        if self.reference_ema is None:
            self.reference_ema = current.clone()
        else:
            self.reference_ema = (
                (1.0 - self.reference_probe_ema_alpha) * self.reference_ema
                + self.reference_probe_ema_alpha * current
            ).detach()
        return diagnostics


    def selection_geometry_diagnostics(
            self, active_ids, selected_ids, candidate_ids, client_weights, rounds=None):
        """Measure selected-subset representativeness without changing state.

        The full trainable-parameter MIFA cache is treated as an update vector.
        The actual selected set is compared with a deterministic greedy
        facility-location oracle constrained to the selector's original top-2K
        candidates.  Only already-seen, finite, non-zero cache entries can be
        represented geometrically; explicit coverage fields make cold-start
        omissions visible to the analyzer.
        """
        if not self.geometry_probe:
            raise RuntimeError("selection geometry diagnostics requested while probe is disabled")

        weights = np.asarray(client_weights, dtype=float)
        n = len(self.update_table)
        if weights.shape != (n,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("geometry probe requires one finite non-negative weight per client")

        def unique_valid(ids):
            result = []
            used = set()
            for value in ids:
                cid = int(value)
                if cid in used or cid < 0 or cid >= n:
                    continue
                used.add(cid)
                if (
                    self.seen[cid]
                    and np.isfinite(self.update_norm[cid])
                    and float(self.update_norm[cid]) > 1e-12
                ):
                    result.append(cid)
            return result

        active_raw = list(dict.fromkeys(int(i) for i in active_ids))
        selected_raw = list(dict.fromkeys(int(i) for i in selected_ids))
        candidate_raw = list(dict.fromkeys(int(i) for i in candidate_ids))
        active_set = set(active_raw)
        if not set(selected_raw).issubset(active_set) or not set(candidate_raw).issubset(active_set):
            raise ValueError("geometry probe sets must be subsets of the active clients")

        active = unique_valid(active_raw)
        selected = unique_valid(selected_raw)
        candidates = unique_valid(candidate_raw)
        diagnostics = {
            "geom_probe_enabled": 1,
            "geom_round": int(rounds) if rounds is not None else -1,
            "geom_active_count": int(len(active_raw)),
            "geom_active_cached_count": int(len(active)),
            "geom_active_cache_fraction": (
                float(len(active) / len(active_raw)) if active_raw else 1.0
            ),
            "geom_selected_count": int(len(selected_raw)),
            "geom_selected_cached_count": int(len(selected)),
            "geom_selected_cache_fraction": (
                float(len(selected) / len(selected_raw)) if selected_raw else 1.0
            ),
            "geom_candidate_count": int(len(candidate_raw)),
            "geom_candidate_cached_count": int(len(candidates)),
            "geom_candidate_cache_fraction": (
                float(len(candidates) / len(candidate_raw)) if candidate_raw else 1.0
            ),
            "geom_actual_center_count": int(len(selected)),
            "geom_oracle_center_count": 0,
            "geom_actual_coverage_error": float("nan"),
            "geom_oracle_coverage_error": float("nan"),
            "geom_reducible_fraction": float("nan"),
        }
        if not active or not selected or not candidates:
            self.last_selection_diagnostics = diagnostics
            return dict(diagnostics)

        active_mass = float(weights[active].sum())
        if active_mass <= 0.0:
            self.last_selection_diagnostics = diagnostics
            return dict(diagnostics)
        active_weights = weights[active] / active_mass

        # Actual centers should be contained in the original top-2K pool, but
        # include them explicitly to keep the diagnostic well-defined while
        # the coverage gate reports any cold-start mismatch.
        center_ids = list(candidates)
        for cid in selected:
            if cid not in center_ids:
                center_ids.append(cid)
        active_pos = {cid: pos for pos, cid in enumerate(active)}
        center_pos = {cid: pos for pos, cid in enumerate(center_ids)}

        dot = np.zeros((len(active), len(center_ids)), dtype=np.float64)
        active_norm_sq = np.zeros(len(active), dtype=np.float64)
        center_norm_sq = np.zeros(len(center_ids), dtype=np.float64)
        for layer_idx, is_param in enumerate(self._parameter_mask):
            if not is_param:
                continue
            active_layer = torch.stack([
                self.update_table[cid][layer_idx].detach().float().reshape(-1)
                for cid in active
            ])
            center_layer = torch.stack([
                self.update_table[cid][layer_idx].detach().float().reshape(-1)
                for cid in center_ids
            ])
            dot += (active_layer @ center_layer.T).detach().cpu().numpy()
            active_norm_sq += torch.sum(active_layer ** 2, dim=1).detach().cpu().numpy()
            center_norm_sq += torch.sum(center_layer ** 2, dim=1).detach().cpu().numpy()

        denom = np.sqrt(active_norm_sq[:, None] * center_norm_sq[None, :])
        valid = denom > 1e-24
        cosine = np.zeros_like(dot)
        cosine[valid] = dot[valid] / denom[valid]
        cosine = np.clip(cosine, -1.0, 1.0)
        distance = 1.0 - cosine

        selected_columns = [center_pos[cid] for cid in selected]
        actual_min_distance = np.min(distance[:, selected_columns], axis=1)
        actual_error = float(np.dot(active_weights, actual_min_distance))

        candidate_columns = [center_pos[cid] for cid in candidates]
        oracle_k = min(len(selected_raw), len(candidate_columns))
        current = np.full(len(active), np.inf, dtype=np.float64)
        remaining = list(range(len(candidate_columns)))
        chosen = []
        for _ in range(oracle_k):
            best_remaining_pos = None
            best_cost = float("inf")
            for remaining_pos, candidate_index in enumerate(remaining):
                column = candidate_columns[candidate_index]
                trial = np.minimum(current, distance[:, column])
                cost = float(np.dot(active_weights, trial))
                # Strict comparison preserves original candidate ranking for
                # exact ties and requires no random tie-break.
                if cost < best_cost - 1e-15:
                    best_cost = cost
                    best_remaining_pos = remaining_pos
            if best_remaining_pos is None:
                break
            candidate_index = remaining.pop(best_remaining_pos)
            chosen.append(candidate_index)
            current = np.minimum(current, distance[:, candidate_columns[candidate_index]])

        if chosen:
            oracle_error = float(np.dot(active_weights, current))
            reducible = float(
                (actual_error - oracle_error) / max(actual_error, 1e-12)
            )
            if abs(reducible) < 1e-12:
                reducible = 0.0
            diagnostics["geom_oracle_center_count"] = int(len(chosen))
            diagnostics["geom_actual_coverage_error"] = actual_error
            diagnostics["geom_oracle_coverage_error"] = oracle_error
            diagnostics["geom_reducible_fraction"] = reducible

        # Keep these local variables referenced so static checks catch an
        # accidental mismatch between ids and matrix rows during future edits.
        if len(active_pos) != len(active):
            raise AssertionError("duplicate active cache ids in geometry probe")
        self.last_selection_diagnostics = diagnostics
        return dict(diagnostics)


    def _conflict_probe_diagnostics(self, weights, fresh_ids):
        """Read-only geometry diagnostics for stale MIFA cache entries.

        The counterfactual removes only each stale cache vector's component
        opposing the data-weighted fresh direction.  It is never returned to
        the optimizer: this method only measures how large that hypothetical
        change would be.  Pseudo-gradient scale is used throughout, so the
        correction ratio is independent of the server learning rate.
        """

        self.cca_reference_this_round = None
        diagnostics = {
            "probe_enabled": 1,
            "cca_enabled": int(self.conflict_correction),
            "cca_mode": self.cca_mode,
            "cca_correction_scale": 0.0,
            "cca_raw_correction_ratio": float("nan"),
            "cca_soft_lambda": 0.0,
            "cca_effective_correction_scale": 0.0,
            "cca_effective_correction_ratio": float("nan"),
            "cca_applied": 0,
            "probe_fresh_ref_norm": float("nan"),
            "probe_stale_seen_count": 0,
            "probe_stale_weight_mass": 0.0,
            "probe_stale_valid_cosine_count": 0,
            "probe_stale_conflict_count": 0,
            "probe_stale_conflict_weight_fraction": float("nan"),
            "probe_stale_cosine_weighted_mean": float("nan"),
            "probe_stale_cosine_p10": float("nan"),
            "probe_counterfactual_correction_norm": float("nan"),
            "probe_counterfactual_correction_ratio": float("nan"),
            "probe_innovation_count": 0,
            "probe_innovation_norm_mean": float("nan"),
            "probe_innovation_loo_alignment_mean": float("nan"),
            "probe_innovation_loo_alignment_p10": float("nan"),
            "probe_innovation_loo_positive_fraction": float("nan"),
        }
        if self.cca_mode == "subspace-normalized":
            diagnostics.update({
                "subspace_cca_enabled": 1,
                "subspace_cca_window": self.reference_probe_window,
                "subspace_cca_pinv_rcond": 1e-8,
                "subspace_cca_history_count": int(len(self.reference_history)),
                "subspace_cca_ready": 0,
                "subspace_cca_reference_norm": float("nan"),
                "subspace_cca_reference_norm_ratio": float("nan"),
                "subspace_cca_reference_cosine": float("nan"),
                "subspace_cca_projection_residual": float("nan"),
            })
        layer_groups = ("backbone", "representation", "head", "nonhead")
        if self.layerwise_conflict_probe:
            diagnostics["layerprobe_enabled"] = 1
            diagnostics["layerprobe_head_module"] = self._layer_probe_head_module
            for group in layer_groups:
                prefix = "layerprobe_{}_".format(group)
                diagnostics[prefix + "fresh_ref_norm"] = float("nan")
                diagnostics[prefix + "aggregate_norm"] = float("nan")
                diagnostics[prefix + "conflict_weight_fraction"] = float("nan")
                diagnostics[prefix + "local_correction_norm"] = float("nan")
                diagnostics[prefix + "local_raw_correction_ratio"] = float("nan")
                diagnostics[prefix + "global_correction_energy_fraction"] = float("nan")
                diagnostics[prefix + "aggregate_energy_fraction"] = float("nan")
                diagnostics[prefix + "correction_energy_excess"] = float("nan")
        if self.temporal_reference_probe:
            diagnostics.update({
                "refprobe_enabled": 1,
                "refprobe_window": self.reference_probe_window,
                "refprobe_ema_alpha": self.reference_probe_ema_alpha,
                "refprobe_fresh_client_count": int(fresh_ids.size),
                "refprobe_fresh_pair_cosine_mean": float("nan"),
                "refprobe_fresh_pair_cosine_p10": float("nan"),
                "refprobe_fresh_pair_positive_fraction": float("nan"),
                "refprobe_fresh_effective_rank": float("nan"),
                "refprobe_fresh_top1_energy_fraction": float("nan"),
                "refprobe_previous_cosine": float("nan"),
                "refprobe_ema_cosine": float("nan"),
                "refprobe_history_count": int(len(self.reference_history)),
                "refprobe_history_effective_rank": float("nan"),
                "refprobe_history_top1_energy_fraction": float("nan"),
                "refprobe_history_span_residual": float("nan"),
            })
        if fresh_ids.size == 0:
            return diagnostics, 0.0

        seen_ids = np.flatnonzero(self.seen)
        stale_ids = np.asarray(sorted(set(seen_ids.tolist()) - set(fresh_ids.tolist())), dtype=int)
        diagnostics["probe_stale_seen_count"] = int(stale_ids.size)
        diagnostics["probe_stale_weight_mass"] = (
            float(weights[stale_ids].sum()) if stale_ids.size else 0.0
        )
        fresh_mass = float(weights[fresh_ids].sum())
        if fresh_mass <= 0.0:
            return diagnostics, 0.0

        stale_dot = np.zeros(stale_ids.size, dtype=float)
        stale_norm_sq = np.zeros(stale_ids.size, dtype=float)
        fresh_norm_sq = 0.0
        aggregate_norm_sq = 0.0
        innovation_ids = np.asarray(
            [cid for cid in fresh_ids if int(cid) in self.innovation_this_round], dtype=int
        )
        innovation_norm_sq = np.zeros(innovation_ids.size, dtype=float)
        innovation_loo_dot = np.zeros(innovation_ids.size, dtype=float)
        innovation_loo_norm_sq = np.zeros(innovation_ids.size, dtype=float)
        group_fresh_norm_sq = {group: 0.0 for group in layer_groups}
        group_aggregate_norm_sq = {group: 0.0 for group in layer_groups}
        group_stale_dot = {
            group: np.zeros(stale_ids.size, dtype=float) for group in layer_groups
        }
        group_stale_norm_sq = {
            group: np.zeros(stale_ids.size, dtype=float) for group in layer_groups
        }
        fresh_pair_dot = np.zeros((fresh_ids.size, fresh_ids.size), dtype=np.float64)
        current_reference_parts = []

        for layer_idx, is_param in enumerate(self._parameter_mask):
            if not is_param:
                continue
            template = self.update_table[int(fresh_ids[0])][layer_idx]
            fresh_sum = torch.zeros_like(template, device=self.device)
            aggregate_sum = torch.zeros_like(template, device=self.device)
            for cid in seen_ids:
                update = self.update_table[int(cid)][layer_idx]
                aggregate_sum.add_(update, alpha=float(weights[int(cid)]))
            for cid in fresh_ids:
                update = self.update_table[int(cid)][layer_idx]
                fresh_sum.add_(update, alpha=float(weights[int(cid)] / fresh_mass))

            fresh_float = fresh_sum.detach().float()
            fresh_norm_sq += torch.sum(fresh_float ** 2).item()
            aggregate_norm_sq += torch.sum(aggregate_sum.detach().float() ** 2).item()
            primary_group = self._layer_probe_groups[layer_idx]
            active_groups = (
                (primary_group, "nonhead") if primary_group != "head"
                else (primary_group,)
            )
            if self.layerwise_conflict_probe:
                fresh_layer_sq = torch.sum(fresh_float ** 2).item()
                aggregate_layer_sq = torch.sum(
                    aggregate_sum.detach().float() ** 2
                ).item()
                for group in active_groups:
                    group_fresh_norm_sq[group] += fresh_layer_sq
                    group_aggregate_norm_sq[group] += aggregate_layer_sq
            if self.temporal_reference_probe:
                fresh_layer = torch.stack([
                    self.update_table[int(cid)][layer_idx].detach().float().reshape(-1)
                    for cid in fresh_ids
                ])
                fresh_pair_dot += (fresh_layer @ fresh_layer.T).detach().cpu().numpy()
                current_reference_parts.append(fresh_float.reshape(-1).clone())
            for pos, cid in enumerate(stale_ids):
                stale = self.update_table[int(cid)][layer_idx].detach().float()
                layer_dot = torch.sum(stale * fresh_float).item()
                layer_norm_sq = torch.sum(stale ** 2).item()
                stale_dot[pos] += layer_dot
                stale_norm_sq[pos] += layer_norm_sq
                if self.layerwise_conflict_probe:
                    for group in active_groups:
                        group_stale_dot[group][pos] += layer_dot
                        group_stale_norm_sq[group][pos] += layer_norm_sq

            for pos, cid in enumerate(innovation_ids):
                innovation = self.innovation_this_round[int(cid)][layer_idx].detach().float()
                own_weight = float(weights[int(cid)] / fresh_mass)
                loo_mass = 1.0 - own_weight
                if loo_mass <= 1e-15:
                    continue
                own_update = self.update_table[int(cid)][layer_idx].detach().float()
                loo_ref = (fresh_float - own_weight * own_update) / loo_mass
                innovation_norm_sq[pos] += torch.sum(innovation ** 2).item()
                innovation_loo_dot[pos] += torch.sum(innovation * loo_ref).item()
                innovation_loo_norm_sq[pos] += torch.sum(loo_ref ** 2).item()

        correction_stale_dot = stale_dot
        correction_reference_norm_sq = fresh_norm_sq
        if self.temporal_reference_probe and current_reference_parts:
            current_reference = torch.cat(current_reference_parts)
            if self.cca_mode == "subspace-normalized":
                projected, subspace_diagnostics = self._project_reference_onto_history(
                    current_reference
                )
                diagnostics.update(subspace_diagnostics)
                if projected is not None:
                    projected_parts = {}
                    projected_stale_dot = np.zeros(stale_ids.size, dtype=float)
                    offset = 0
                    for layer_idx, is_param in enumerate(self._parameter_mask):
                        if not is_param:
                            continue
                        template = self.update_table[int(fresh_ids[0])][layer_idx]
                        count = template.numel()
                        part = projected[offset:offset + count].reshape_as(template).to(
                            device=self.device, dtype=template.dtype
                        )
                        projected_parts[layer_idx] = part
                        for pos, cid in enumerate(stale_ids):
                            stale = self.update_table[int(cid)][layer_idx].detach().float()
                            projected_stale_dot[pos] += torch.sum(
                                stale * part.detach().float()
                            ).item()
                        offset += count
                    if offset != projected.numel():
                        raise AssertionError("Subspace CCA reference split is inconsistent.")
                    self.cca_reference_this_round = projected_parts
                    correction_stale_dot = projected_stale_dot
                    correction_reference_norm_sq = float(
                        torch.sum(projected.detach().float() ** 2).item()
                    )
                else:
                    # The locked warm-up rule: no correction until ten prior
                    # references are available.  weighted-MIFA is exact.
                    correction_stale_dot = np.zeros_like(stale_dot)
                    correction_reference_norm_sq = 0.0
            diagnostics.update(self._temporal_reference_diagnostics(
                current_reference, fresh_pair_dot
            ))

        eps = 1e-24
        fresh_norm = float(fresh_norm_sq ** 0.5)
        diagnostics["probe_fresh_ref_norm"] = fresh_norm
        valid_cos = (stale_norm_sq > eps) & (fresh_norm_sq > eps)
        stale_cos = np.full(stale_ids.size, np.nan, dtype=float)
        stale_cos[valid_cos] = stale_dot[valid_cos] / np.sqrt(
            stale_norm_sq[valid_cos] * fresh_norm_sq
        )
        conflict = valid_cos & (stale_dot < 0.0)
        stale_mass = float(weights[stale_ids].sum()) if stale_ids.size else 0.0
        diagnostics["probe_stale_valid_cosine_count"] = int(valid_cos.sum())
        diagnostics["probe_stale_conflict_count"] = int(conflict.sum())
        diagnostics["probe_stale_conflict_weight_fraction"] = (
            float(weights[stale_ids[conflict]].sum() / stale_mass)
            if stale_mass > 0.0 else float("nan")
        )
        diagnostics["probe_stale_cosine_weighted_mean"] = self._safe_weighted_mean(
            stale_cos, weights[stale_ids] if stale_ids.size else np.asarray([])
        )
        diagnostics["probe_stale_cosine_p10"] = (
            float(np.percentile(stale_cos[valid_cos], 10)) if np.any(valid_cos) else float("nan")
        )

        correction_scale = 0.0
        raw_correction_ratio = 0.0
        aggregate_norm = float(aggregate_norm_sq ** 0.5)
        if fresh_norm_sq > eps:
            probe_opposing_dot = float(np.minimum(stale_dot, 0.0).dot(weights[stale_ids]))
            probe_scale = -probe_opposing_dot / fresh_norm_sq
            probe_correction_norm = probe_scale * fresh_norm
            diagnostics["probe_counterfactual_correction_norm"] = probe_correction_norm
            diagnostics["probe_counterfactual_correction_ratio"] = (
                probe_correction_norm / aggregate_norm
                if aggregate_norm > eps else float("nan")
            )
        if correction_reference_norm_sq > eps:
            opposing_dot = float(
                np.minimum(correction_stale_dot, 0.0).dot(weights[stale_ids])
            )
            correction_scale = -opposing_dot / correction_reference_norm_sq
            correction_norm = correction_scale * correction_reference_norm_sq ** 0.5
            # This is the exact SN-CCA denominator from the repair lock.  The
            # larger epsilon is deliberately negligible at observed scales but
            # keeps the multiplier defined when the original aggregate is zero.
            raw_correction_ratio = float(correction_norm / (aggregate_norm + 1e-12))
        multiplier = self._cca_multiplier(self.cca_mode, raw_correction_ratio)
        effective_scale = float(multiplier * correction_scale)
        diagnostics["cca_correction_scale"] = float(correction_scale)
        diagnostics["cca_raw_correction_ratio"] = raw_correction_ratio
        diagnostics["cca_soft_lambda"] = multiplier
        diagnostics["cca_effective_correction_scale"] = effective_scale
        diagnostics["cca_effective_correction_ratio"] = float(
            multiplier * raw_correction_ratio
        )
        diagnostics["cca_applied"] = int(
            self.conflict_correction and effective_scale > 0.0
        )

        if self.layerwise_conflict_probe:
            for group in layer_groups:
                prefix = "layerprobe_{}_".format(group)
                group_fresh_sq = group_fresh_norm_sq[group]
                group_aggregate_sq = group_aggregate_norm_sq[group]
                group_fresh_norm = float(group_fresh_sq ** 0.5)
                group_aggregate_norm = float(group_aggregate_sq ** 0.5)
                group_valid = (
                    (group_stale_norm_sq[group] > eps) & (group_fresh_sq > eps)
                )
                group_conflict = group_valid & (group_stale_dot[group] < 0.0)
                local_scale = 0.0
                if group_fresh_sq > eps:
                    local_opposing = float(
                        np.minimum(group_stale_dot[group], 0.0).dot(weights[stale_ids])
                    )
                    local_scale = -local_opposing / group_fresh_sq
                local_correction_norm = float(local_scale * group_fresh_norm)
                diagnostics[prefix + "fresh_ref_norm"] = group_fresh_norm
                diagnostics[prefix + "aggregate_norm"] = group_aggregate_norm
                diagnostics[prefix + "conflict_weight_fraction"] = (
                    float(weights[stale_ids[group_conflict]].sum() / stale_mass)
                    if stale_mass > 0.0 else float("nan")
                )
                diagnostics[prefix + "local_correction_norm"] = local_correction_norm
                diagnostics[prefix + "local_raw_correction_ratio"] = float(
                    local_correction_norm / (group_aggregate_norm + 1e-12)
                )
                diagnostics[prefix + "global_correction_energy_fraction"] = (
                    float(group_fresh_sq / fresh_norm_sq)
                    if correction_scale > 0.0 and fresh_norm_sq > eps
                    else 0.0
                )
                diagnostics[prefix + "aggregate_energy_fraction"] = (
                    float(group_aggregate_sq / aggregate_norm_sq)
                    if aggregate_norm_sq > eps else 0.0
                )
                diagnostics[prefix + "correction_energy_excess"] = float(
                    diagnostics[prefix + "global_correction_energy_fraction"]
                    - diagnostics[prefix + "aggregate_energy_fraction"]
                )

        valid_innovation = (
            (innovation_norm_sq > eps) & (innovation_loo_norm_sq > eps)
        )
        innovation_alignment = np.full(innovation_ids.size, np.nan, dtype=float)
        innovation_alignment[valid_innovation] = innovation_loo_dot[valid_innovation] / np.sqrt(
            innovation_norm_sq[valid_innovation] * innovation_loo_norm_sq[valid_innovation]
        )
        diagnostics["probe_innovation_count"] = int(valid_innovation.sum())
        if np.any(valid_innovation):
            diagnostics["probe_innovation_norm_mean"] = float(
                np.mean(np.sqrt(innovation_norm_sq[valid_innovation]))
            )
            diagnostics["probe_innovation_loo_alignment_mean"] = float(
                np.mean(innovation_alignment[valid_innovation])
            )
            diagnostics["probe_innovation_loo_alignment_p10"] = float(
                np.percentile(innovation_alignment[valid_innovation], 10)
            )
            diagnostics["probe_innovation_loo_positive_fraction"] = float(
                np.mean(innovation_alignment[valid_innovation] > 0.0)
            )
        return diagnostics, effective_scale


    def aggregation_mifa(self, global_model, rounds, client_weights=None):
        global_param = self.get_parameters(global_model)
        lr = self.optimizer.get_current_lr()
        n = len(self.update_table)
        if client_weights is None:
            weights = np.full(n, 1.0 / n, dtype=float)
        else:
            weights = np.asarray(client_weights, dtype=float)
            if weights.shape != (n,):
                raise ValueError(
                    "MIFA client_weights must have shape ({},), got {}.".format(n, weights.shape)
                )
            if not np.all(np.isfinite(weights)) or np.any(weights < 0):
                raise ValueError("MIFA client_weights must be finite and non-negative.")
            if not np.isclose(float(weights.sum()), 1.0, rtol=1e-7, atol=1e-9):
                raise ValueError(
                    "MIFA client_weights must sum to 1, got {:.12g}.".format(float(weights.sum()))
                )

        fresh_ids = np.asarray(sorted(self.updated_this_round), dtype=int)
        if self.ht_innovation:
            if self.sampling_probability_round is not None and int(rounds) != self.sampling_probability_round:
                raise RuntimeError(
                    "MIFA sampling probabilities belong to round {}, aggregation requested for round {}.".format(
                        self.sampling_probability_round, rounds
                    )
                )
            probability_ids = set(self.sampling_inclusion_probabilities)
            fresh_id_set = set(map(int, fresh_ids))
            if probability_ids != fresh_id_set:
                raise RuntimeError(
                    "MIFA HT probabilities and fresh clients differ: probabilities={}, fresh={}.".format(
                        sorted(probability_ids), sorted(fresh_id_set)
                    )
                )
            if any(int(cid) not in self.innovation_this_round for cid in fresh_ids):
                raise RuntimeError("MIFA HT innovation is missing for a fresh client.")
        if (
            self.conflict_probe
            or self.layerwise_conflict_probe
            or self.temporal_reference_probe
            or self.conflict_correction
        ):
            probe_diagnostics, correction_scale = self._conflict_probe_diagnostics(
                weights, fresh_ids
            )
        else:
            probe_diagnostics, correction_scale = {}, 0.0
        if self.cache_reliability_probe:
            probe_diagnostics.update(self._cache_reliability_diagnostics())
        fresh_mass = float(weights[fresh_ids].sum()) if fresh_ids.size else 0.0
        weights_prime = []
        aggregate_delta_sq = 0.0
        ht_correction_norm_sq = 0.0
        for layer_idx, (name, global_p, is_param, is_float) in enumerate(zip(
                self._state_names, global_param, self._parameter_mask, self._float_mask)):
            if is_param:
                layer_updates = [self.update_table[c][layer_idx] for c in range(n)]
                avg_pseudograd = torch.zeros_like(layer_updates[0], device=self.device)
                for client_weight, layer_update in zip(weights, layer_updates):
                    if client_weight != 0.0:
                        avg_pseudograd.add_(layer_update, alpha=float(client_weight))
                if self.ht_innovation and fresh_ids.size:
                    ht_correction = torch.zeros_like(layer_updates[0], device=self.device)
                    for cid in fresh_ids:
                        probability = self.sampling_inclusion_probabilities[int(cid)]
                        coefficient = float(weights[int(cid)] * (1.0 / probability - 1.0))
                        innovation = self.innovation_this_round[int(cid)][layer_idx]
                        if innovation is None:
                            raise RuntimeError(
                                "Missing trainable MIFA innovation for client {} layer {}.".format(
                                    int(cid), name
                                )
                            )
                        if coefficient != 0.0:
                            ht_correction.add_(innovation, alpha=coefficient)
                    avg_pseudograd.add_(ht_correction)
                    ht_correction_norm_sq += torch.sum(
                        ht_correction.detach().float() ** 2
                    ).item()
                if self.conflict_correction and correction_scale > 0.0 and fresh_mass > 0.0:
                    if self.cca_reference_this_round is not None:
                        fresh_reference = self.cca_reference_this_round[layer_idx]
                    else:
                        fresh_reference = torch.zeros_like(layer_updates[0], device=self.device)
                        for cid in fresh_ids:
                            fresh_reference.add_(
                                layer_updates[int(cid)],
                                alpha=float(weights[int(cid)] / fresh_mass),
                            )
                    avg_pseudograd.add_(fresh_reference, alpha=float(correction_scale))
                aggregate_delta = avg_pseudograd * lr
                aggregate_delta_sq += torch.sum(aggregate_delta.detach().float() ** 2).item()
                weights_prime.append(global_p.to(self.device) + aggregate_delta)
                continue

            if is_float and fresh_ids.size:
                fresh_mass = float(weights[fresh_ids].sum())
                if fresh_mass > 0.0:
                    averaged_buffer = torch.zeros_like(global_p, device=self.device)
                    for cid in fresh_ids:
                        value = self.buffer_table[int(cid)][layer_idx]
                        if value is None:
                            raise RuntimeError("Missing fresh buffer {} for client {}.".format(name, cid))
                        averaged_buffer.add_(value, alpha=float(weights[int(cid)] / fresh_mass))
                    weights_prime.append(averaged_buffer)
                    continue

            # Integer bookkeeping buffers, or a round with no fresh client,
            # pass through from the current global model.
            weights_prime.append(global_p.to(self.device))

        nonfinite_tensors = sum(
            int(torch.is_floating_point(value) and not torch.isfinite(value).all())
            for value in weights_prime
        )
        running_vars = [
            value.detach().float().reshape(-1)
            for name, value in zip(self._state_names, weights_prime)
            if name.endswith("running_var")
        ]
        min_running_var = float(torch.cat(running_vars).min().item()) if running_vars else float("nan")
        if nonfinite_tensors:
            raise FloatingPointError("MIFA aggregation produced non-finite model state.")
        if running_vars and min_running_var < 0.0:
            raise FloatingPointError(
                "Fresh BatchNorm aggregation produced negative running variance: {}.".format(
                    min_running_var
                )
            )

        seen_ids = np.flatnonzero(self.seen)
        valid_age_ids = seen_ids[self.last_update_round[seen_ids] >= 0]
        ages = int(rounds) - self.last_update_round[valid_age_ids] if valid_age_ids.size else np.asarray([])
        self.last_diagnostics = {
            "cache_client_coverage": int(seen_ids.size),
            "cache_client_fraction": float(seen_ids.size / n),
            "cache_weight_mass": float(weights[seen_ids].sum()) if seen_ids.size else 0.0,
            "cache_mean_age": float(np.mean(ages)) if ages.size else float("nan"),
            "cache_p95_age": float(np.percentile(ages, 95)) if ages.size else float("nan"),
            "cache_max_age": float(np.max(ages)) if ages.size else float("nan"),
            "fresh_update_norm_mean": float(np.mean(self.update_norm[fresh_ids])) if fresh_ids.size else 0.0,
            "cached_update_norm_mean": float(np.mean(self.update_norm[seen_ids])) if seen_ids.size else 0.0,
            "aggregate_update_norm": float(aggregate_delta_sq ** 0.5),
            "mifa_buffer_mode": "fresh_weighted",
            "min_running_var": min_running_var,
            "nonfinite_aggregate_tensors": nonfinite_tensors,
            "ht_innovation_enabled": int(self.ht_innovation),
            "ht_innovation_applied": int(self.ht_innovation and fresh_ids.size > 0),
            "ht_innovation_correction_norm": float(ht_correction_norm_sq ** 0.5),
            "ht_inclusion_probability_min": (
                float(min(self.sampling_inclusion_probabilities.values()))
                if self.sampling_inclusion_probabilities else float("nan")
            ),
            "ht_inclusion_probability_max": (
                float(max(self.sampling_inclusion_probabilities.values()))
                if self.sampling_inclusion_probabilities else float("nan")
            ),
            "ht_importance_factor_max": (
                float(max(1.0 / p for p in self.sampling_inclusion_probabilities.values()))
                if self.sampling_inclusion_probabilities else float("nan")
            ),
        }
        self.last_diagnostics.update(probe_diagnostics)
        self.last_diagnostics.update(self.last_selection_diagnostics)
        self.last_selection_diagnostics = {}
        self.updated_this_round.clear()
        self.innovation_this_round.clear()
        self.sampling_inclusion_probabilities = {}
        self.sampling_probability_round = None
        self.cca_reference_this_round = None
        self.cache_reliability_events_this_round.clear()

        if self.lr_decay:
            self.optimizer.inverse_prop_decay_learning_rate(rounds + 1)
        return weights_prime


    def get_parameters(self, model):
        ''' Get the parameters of the model '''
        return [val for _, val in model.state_dict().items()]


    # def get_flat_params(self, model):
    #     params = []
    #     for param in model.parameters():
    #         params.append(param.data.view(-1))

    #     flat_params = torch.cat(params)
    #     return flat_params.detach()


    # def set_flat_params(self, model, flat_params):
    #     prev_ind = 0
    #     for param in model.parameters():
    #         flat_size = int(np.prod(list(param.size())))
    #         param.data.copy_(
    #             flat_params[prev_ind:prev_ind + flat_size].view(param.size()))
    #         prev_ind += flat_size







class GD(Optimizer):
    def __init__(self, params, lr=required, weight_decay=0):
        self.lr = lr
        if lr is not required and lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))

        defaults = dict(lr=lr, weight_decay=weight_decay)
        super(GD, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(GD, self).__setstate__(state)

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if weight_decay != 0:
                    d_p.add_(p.data, alpha = weight_decay)
                p.data.add_(d_p , alpha = -group['lr'])
        return loss

    def adjust_learning_rate(self, round_i):
        raise BaseException("Deleted.")

        lr = self.lr * (0.5 ** (round_i // 30))
        for param_group in self.param_groups:
            param_group['lr'] = lr

    def soft_decay_learning_rate(self):
        raise BaseException("Deleted.")
        self.lr *= 0.99
        for param_group in self.param_groups:
            param_group['lr'] = self.lr

    def inverse_prop_decay_learning_rate(self, round_i):
        for param_group in self.param_groups:
            param_group['lr'] = self.lr/(round_i+1)

    def set_lr(self, lr):
        raise BaseException("Deleted.")
        for param_group in self.param_groups:
            param_group['lr'] = lr

    def get_current_lr(self):
        return self.param_groups[0]['lr']
