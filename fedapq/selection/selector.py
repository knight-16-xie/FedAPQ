from abc import ABC, abstractmethod
from typing import Dict, Iterable

import numpy as np
from scipy.stats import rankdata

from .availability_estimator import build_projection_estimator
from .markov_estimator import MarkovAvailabilityEstimator


def kvib_ftrl_probabilities(cumulative_feedback, budget):
    """Solve ``min sum_i a_i / p_i`` with ``sum p_i = K`` and ``0 < p_i <= 1``.

    K-Vib's FTRL solution is proportional to ``sqrt(a_i)`` until an entry
    saturates at one.  This helper implements the capped closed-form solution
    without numerical root finding.  It is intentionally independent of the
    client-availability and FedAPQ mixing logic so the formula can be tested in
    isolation.
    """
    feedback = np.asarray(cumulative_feedback, dtype=float).reshape(-1)
    n = feedback.size
    k = int(budget)
    if n == 0:
        return np.asarray([], dtype=float)
    if k <= 0 or k > n:
        raise ValueError(f"K-Vib budget must be in [1, {n}], got {k}.")
    if not np.all(np.isfinite(feedback)) or np.any(feedback <= 0.0):
        raise ValueError("K-Vib cumulative feedback must be finite and strictly positive.")
    if k == n:
        return np.ones(n, dtype=float)

    roots = np.sqrt(feedback)
    probabilities = np.zeros(n, dtype=float)
    free = np.arange(n, dtype=int)
    remaining = float(k)
    while free.size:
        scale = remaining / float(roots[free].sum())
        saturated = free[scale * roots[free] >= 1.0 - 1e-14]
        if saturated.size == 0:
            probabilities[free] = scale * roots[free]
            break
        probabilities[saturated] = 1.0
        remaining -= float(saturated.size)
        free = np.setdiff1d(free, saturated, assume_unique=True)
        if remaining <= 1e-14:
            break

    # Remove only floating-point residue; this does not change the analytical
    # solution at experiment precision.
    residue = float(k) - float(probabilities.sum())
    if abs(residue) > 1e-12:
        candidates = np.flatnonzero(
            probabilities < 1.0 - 1e-12 if residue > 0.0
            else probabilities > 1e-12
        )
        for idx in candidates:
            room = (1.0 - probabilities[idx]) if residue > 0.0 else probabilities[idx]
            change = np.sign(residue) * min(abs(residue), room)
            probabilities[idx] += change
            residue -= change
            if abs(residue) <= 1e-12:
                break
    if not np.isclose(probabilities.sum(), k, atol=1e-9, rtol=0.0):
        raise FloatingPointError("K-Vib probability solver failed to preserve the budget.")
    if np.any(probabilities <= 0.0) or np.any(probabilities > 1.0 + 1e-12):
        raise FloatingPointError("K-Vib probability solver produced invalid probabilities.")
    return np.clip(probabilities, 0.0, 1.0)


def dependent_round(probabilities, rng):
    """Fixed-size randomized rounding that preserves every input marginal.

    Pairwise dependent rounding returns exactly ``sum(probabilities)`` clients
    when that sum is integral.  Unlike K-Vib's independent Bernoulli draw, it
    enforces this project's hard per-round K budget.  The marginal inclusion
    probabilities remain unchanged, so Horvitz--Thompson correction is still
    unbiased for the explicitly defined active-refresh estimand; K-Vib's ISP
    variance/regret theorem is not claimed for this adaptation.
    """
    p = np.asarray(probabilities, dtype=float).reshape(-1).copy()
    if not np.all(np.isfinite(p)) or np.any(p < -1e-12) or np.any(p > 1.0 + 1e-12):
        raise ValueError("Dependent rounding requires finite probabilities in [0,1].")
    p = np.clip(p, 0.0, 1.0)
    target = int(round(float(p.sum())))
    if not np.isclose(p.sum(), target, atol=1e-9, rtol=0.0):
        raise ValueError("Dependent rounding requires an integral probability sum.")

    tol = 1e-12
    while True:
        fractional = np.flatnonzero((p > tol) & (p < 1.0 - tol))
        if fractional.size == 0:
            break
        if fractional.size == 1:
            # Only floating-point residue can leave one fractional coordinate
            # when the total is integral.
            i = int(fractional[0])
            p[i] = float(target - np.rint(p).sum() + np.rint(p[i]))
            p[i] = 1.0 if p[i] >= 0.5 else 0.0
            break
        i, j = map(int, fractional[:2])
        alpha = min(1.0 - p[i], p[j])
        beta = min(p[i], 1.0 - p[j])
        denom = alpha + beta
        if denom <= tol:
            p[i] = float(np.rint(p[i]))
            p[j] = float(np.rint(p[j]))
            continue
        if float(rng.random()) < beta / denom:
            p[i] += alpha
            p[j] -= alpha
        else:
            p[i] -= beta
            p[j] += beta
        p[np.abs(p) < tol] = 0.0
        p[np.abs(p - 1.0) < tol] = 1.0

    selected = np.flatnonzero(p > 0.5).astype(int)
    if selected.size != target:
        raise FloatingPointError(
            f"Dependent rounding selected {selected.size} clients, expected {target}."
        )
    return selected


def project_rho(rho_target, cap, total, redistribute=True, max_iters=None):
    """Project target selection rates onto the feasible region.

    Feasible region: { rho : 0 <= rho_i <= cap_i,  sum(rho) <= total }.

    - If the capped targets exceed the budget `total`, scale down
      proportionally (scaling preserves the caps).
    - Otherwise, optionally water-fill the leftover budget to clients with
      headroom (cap_i - rho_i > 0), proportional to their original targets,
      so the queue system stays as loaded as the caps allow.

    Args:
        rho_target: per-client target rates (e.g. min(1, K*pi_data)).
        cap: per-client availability caps (e.g. beta * pi_hat).
        total: total rate budget, typically K * (1 - slack).
        redistribute: water-fill leftover budget when capped targets < total.
    Returns:
        Feasible rho with 0 <= rho <= cap and sum(rho) <= total (+1e-9).
    """
    rho_target = np.clip(np.asarray(rho_target, dtype=float).reshape(-1), 0.0, 1.0)
    cap = np.clip(np.asarray(cap, dtype=float).reshape(-1), 0.0, 1.0)
    if rho_target.shape != cap.shape:
        raise ValueError(
            f"project_rho: shape mismatch rho_target{rho_target.shape} vs cap{cap.shape}."
        )
    total = float(total)
    if total < 0.0:
        raise ValueError(f"project_rho: total budget must be >= 0, got {total}.")

    rho = np.minimum(rho_target, cap)
    s = rho.sum()
    if s > total:
        return rho * (total / s) if s > 0 else rho
    if not redistribute:
        return rho

    budget = min(total, cap.sum())
    iters = max_iters if max_iters is not None else len(rho)
    for _ in range(iters):
        surplus = budget - rho.sum()
        if surplus <= 1e-12:
            break
        headroom = cap - rho
        free = headroom > 1e-12
        if not free.any():
            break
        w = rho_target[free]
        if w.sum() <= 0:
            w = np.ones(int(free.sum()))
        add = surplus * w / w.sum()
        rho[free] = np.minimum(cap[free], rho[free] + add)
    return rho


def _prefix_supplies(pis, budget):
    """E[min(K, X_m)] for every prefix m under independent Bernoulli(pi)
    availability (incremental Poisson-binomial DP, O(N^2) total)."""
    pis = np.asarray(pis, dtype=float)
    pmf = np.zeros(len(pis) + 1)
    pmf[0] = 1.0
    ks = np.minimum(np.arange(len(pis) + 1), budget)
    out = np.empty(len(pis))
    for m, p in enumerate(pis, start=1):
        pmf[1:m + 1] = pmf[1:m + 1] * (1 - p) + pmf[:m] * p
        pmf[0] *= (1 - p)
        out[m - 1] = float(np.dot(pmf[:m + 1], ks[:m + 1]))
    return out


def apply_prefix_cert_caps(rho, pi_hat, budget, beta, passes=3):
    """Certificate-guided subset caps (revision Algorithm-2 candidate).

    Enforces the prefix-family subset constraints
        sum_{i in prefix} rho_i <= beta * E[min(K, |A ∩ prefix|)]
    for the two practically binding orderings (pi ascending, rho/pi
    descending), with the supply computed by the same Poisson-binomial DP as
    the Sec.5 feasibility certificate. Violated prefixes are scaled down
    proportionally; a few passes reconcile the two families. Never increases
    any target, so availability caps and the aggregate budget are preserved.
    """
    rho = np.asarray(rho, dtype=float).copy()
    pi = np.asarray(pi_hat, dtype=float)
    for _ in range(max(1, int(passes))):
        changed = False
        for family in ("pi-asc", "ratio-desc"):
            # sweep the family to a fixed point: each fix pins one prefix to
            # its supply, so at most N inner iterations are needed
            for _inner in range(len(rho)):
                if family == "pi-asc":
                    order = np.argsort(pi, kind="stable")
                else:
                    order = np.argsort(-(rho / (pi + 1e-9)), kind="stable")
                supply = beta * _prefix_supplies(pi[order], budget)
                demand = np.cumsum(rho[order])
                viol = np.nonzero(demand > supply + 1e-12)[0]
                if not viol.size:
                    break
                m = int(viol[0]) + 1
                idx = order[:m]
                rho[idx] *= supply[m - 1] / max(demand[m - 1], 1e-12)
                changed = True
        if not changed:
            break
    return rho


class BaseSelector(ABC):
    """Base class for budget-constrained client selection.

    Lifecycle per round (driven by main.py):
        observe(active_ids, inactive_ids, round)   # full participation state
        select(active_ids, round) -> S_t           # the actual selection
        update(selected_ids, losses, round)        # post-training feedback

    ``observe`` and ``update`` default to no-ops so stateless selectors
    (Full, Random-K) need not implement them.
    """

    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed + 17)
        # main.py uses this declaration to route the correct post-training
        # scalar without changing the selector lifecycle.
        self.feedback_kind = "loss"

    @staticmethod
    def _as_sorted_array(client_ids: Iterable[int]) -> np.ndarray:
        return np.sort(np.asarray(list(client_ids), dtype=int))

    def set_client_data_sizes(self, sizes) -> None:
        """Optional: provide per-client local sample counts for the deficit term."""
        return None

    def observe(self, active_ids: Iterable[int], inactive_ids: Iterable[int], round: int) -> None:
        """Observe the full participation state before selection (optional)."""
        return None

    @abstractmethod
    def select(self, active_ids: Iterable[int], round: int) -> np.ndarray:
        """Return the subset of active clients scheduled for training."""
        raise NotImplementedError

    def update(self, selected_ids: Iterable[int], losses: Dict[int, float], round: int) -> None:
        """Receive post-training feedback (selected clients + their losses)."""
        return None


class FullParticipationSelector(BaseSelector):
    """Keep the original DPFL behavior: train every active client."""

    def select(self, active_ids: Iterable[int], round: int) -> np.ndarray:
        return self._as_sorted_array(active_ids)


class RandomKSelector(BaseSelector):
    """Uniformly sample at most K active clients for a round."""

    def select(self, active_ids: Iterable[int], round: int) -> np.ndarray:
        active_ids = self._as_sorted_array(active_ids)
        budget = int(getattr(self.args, "selection_budget", 0))

        if budget <= 0 or len(active_ids) <= budget:
            return active_ids
        selected = self.rng.choice(active_ids, size=budget, replace=False)
        return np.sort(selected.astype(int))


class _StatefulSelector(BaseSelector):
    """Shared per-client state for the MPAS-RW selection score.

    Maintains:
      - Markov availability estimator (p01 return / p10 drop probabilities);
      - information age a_i (rounds since last *selected*);
      - utility u_i (local loss when last selected; median-imputed until then);
      - EMA historical selection rate r_hat_i (for the participation deficit).

    Subclasses define ``_score`` over the active set. All per-term helpers
    return values normalized/compressed into a comparable scale.
    """

    def __init__(self, args):
        super().__init__(args)
        self.num_clients = int(args.num_clients)
        self.budget = int(getattr(args, "selection_budget", 0))
        self.eps = float(getattr(args, "score_eps", 1e-3))
        self.beta = float(getattr(args, "beta_smooth", 1.0))
        self.a_max = float(getattr(args, "a_max", 10.0))
        self.d_max = float(getattr(args, "d_max", 10.0))
        self.gamma = float(getattr(args, "gamma", 0.1))
        self.deficit_norm = str(getattr(args, "deficit_norm", "trunc")).lower()
        if self.deficit_norm not in {"trunc", "rank"}:
            raise ValueError(
                f"deficit_norm must be 'trunc' or 'rank', got '{self.deficit_norm}'."
            )
        self.markov_risk_mode = str(getattr(args, "markov_risk_mode", "inverse")).lower()
        if self.markov_risk_mode not in {"inverse", "ratio", "rh"}:
            raise ValueError(
                "markov_risk_mode must be 'inverse', 'ratio' or 'rh', got "
                f"'{self.markov_risk_mode}'."
            )
        # Oracle (true) Markov params vs online estimation.
        self.markov_oracle = bool(getattr(args, "markov_oracle", False))
        self.true_p01 = None
        self.true_p10 = None
        # Horizon H for the R_i(H) feature; 0 -> use num_rounds.
        mh = int(getattr(args, "markov_horizon", 0))
        self.markov_horizon = mh if mh > 0 else int(getattr(args, "num_rounds", 100))

        self.estimator = MarkovAvailabilityEstimator(self.num_clients, beta=self.beta)
        self.age = np.zeros(self.num_clients, dtype=np.int64)
        self.last_loss = np.full(self.num_clients, np.nan, dtype=float)
        self.selected_before = np.zeros(self.num_clients, dtype=bool)

        # Target-rate projection (FedAPQ constraint layer).
        #   none   - data-proportional targets used as-is;
        #   budget - only the sum constraint sum(rho) <= K(1-delta) (slack ablation);
        #   avail  - availability caps beta*pi_hat + sum constraint (full projection).
        self.rho_projection = str(getattr(args, "rho_projection", "none")).lower()
        if self.rho_projection not in {"none", "budget", "avail"}:
            raise ValueError(
                f"rho_projection must be 'none', 'budget' or 'avail', got '{self.rho_projection}'."
            )
        self.rho_beta = float(getattr(args, "rho_beta", 0.9))
        if self.rho_beta <= 0.0:
            raise ValueError(f"rho_beta must be > 0, got {self.rho_beta}.")
        self.rho_slack = float(getattr(args, "rho_slack", 0.05))
        if not 0.0 <= self.rho_slack < 1.0:
            raise ValueError(f"rho_slack must be in [0, 1), got {self.rho_slack}.")
        self.rho_warmup = int(getattr(args, "rho_warmup", 40))
        if self.rho_warmup < 0:
            raise ValueError(f"rho_warmup must be >= 0, got {self.rho_warmup}.")
        self.rho_refresh = max(1, int(getattr(args, "rho_refresh", 1)))
        # freeze (default): project once at round W and hold, matching the fixed-target
        # premise of Theorems 1-2; online refresh is kept as an extension experiment.
        self.rho_refresh_mode = str(getattr(args, "rho_refresh_mode", "freeze")).lower()
        if self.rho_refresh_mode not in {"freeze", "online"}:
            raise ValueError(
                f"rho_refresh_mode must be 'freeze' or 'online', got '{self.rho_refresh_mode}'."
            )
        self.rho_frozen = False
        self.rho_lcb_z = float(getattr(args, "rho_lcb_z", 0.0))
        # P1 finding: water-filling freed mass from capped (low-availability)
        # clients onto Stable clients and hurt tail accuracy; default is now
        # cap-without-redistribution so feasible targets stay data-proportional.
        self.rho_redistribute = bool(int(getattr(args, "rho_redistribute", 0)))
        # Revision Tier-C flags:
        #   rho_subset_cert  - certificate-guided prefix-family subset caps on
        #                      top of the marginal caps (Level-III mitigation);
        #   rho_freeze_queue - what happens to the deficit/virtual queues when
        #                      the target is projected and frozen at W:
        #                      keep (default) / reset (zero) / recompute
        #                      (replay warm-up selections against the new rho*).
        self.rho_subset_cert = bool(int(getattr(args, "rho_subset_cert", 0)))
        self.rho_freeze_queue = str(getattr(args, "rho_freeze_queue", "keep")).lower()
        if self.rho_freeze_queue not in {"keep", "reset", "recompute"}:
            raise ValueError(
                f"rho_freeze_queue must be 'keep', 'reset' or 'recompute', "
                f"got '{self.rho_freeze_queue}'."
            )
        # Phase-A (FedAPQ-Track): online refresh must never rewrite historical
        # queue debt -- reset/recompute are freeze-time policies only.
        if self.rho_refresh_mode == "online" and self.rho_freeze_queue != "keep":
            raise ValueError(
                "rho_refresh_mode='online' requires rho_freeze_queue='keep'; "
                "reset/recompute would erase committed queue debt at every refresh."
            )
        # Availability source for the projection caps (Phase-A):
        #   markov-expanding (default) - existing expanding-window Markov
        #       estimator (LCB), bit-for-bit identical to the formal frozen runs;
        #   ewma-occupancy  - forgetting-aware tracker (FedAPQ-Track candidate);
        #   window-occupancy - fixed-window occupancy mean (diagnostic only).
        self.rho_estimator = str(
            getattr(args, "rho_estimator", "markov-expanding")
        ).lower()
        self.proj_estimator = build_projection_estimator(
            self.rho_estimator, self.num_clients, args
        )
        self._x_hist: list = []

        # Nominal target / historical selection rate for the deficit term.
        budget_frac = (self.budget / self.num_clients) if self.budget > 0 else 1.0
        self.rho_data = np.full(self.num_clients, min(1.0, budget_frac), dtype=float)
        self.rho_star = self.rho_data.copy()
        self.data_fraction = np.full(self.num_clients, 1.0 / self.num_clients, dtype=float)
        self.r_hat = np.full(self.num_clients, budget_frac, dtype=float)
        # Read-only inspection hook used by the S1 cache-geometry probe.  It
        # records the exact score/tie-break ordering already computed by the
        # selector; it never changes the selected set or consumes RNG state.
        self._last_ranked_active = np.asarray([], dtype=int)
        self._last_selection_round = -1

    def set_client_data_sizes(self, sizes) -> None:
        sizes = np.asarray(sizes, dtype=float).reshape(-1)
        if sizes.shape[0] != self.num_clients or sizes.sum() <= 0:
            return
        pi_star = sizes / sizes.sum()
        self.data_fraction = pi_star.copy()
        k = self.budget if self.budget > 0 else self.num_clients
        self.rho_data = np.minimum(1.0, k * pi_star)
        self.rho_star = self.rho_data.copy()

    def _pi_hat_for_projection(self) -> np.ndarray:
        """Marginal availability for the feasibility caps: oracle if injected,
        else the configured projection estimator (Phase-A), else a conservative
        lower confidence bound from the expanding Markov estimator."""
        if self.markov_oracle and self.true_p01 is not None and self.true_p10 is not None:
            denom = self.true_p01 + self.true_p10
            return np.where(denom > 1e-12, self.true_p01 / np.maximum(denom, 1e-12), 0.0)
        if self.proj_estimator is not None:
            return self.proj_estimator.pi_hat_all()
        return self.estimator.pi_hat_lcb_all(z=self.rho_lcb_z)

    def _refresh_rho_star(self, round: int) -> None:
        if self.rho_projection == "none" or self.budget <= 0:
            return
        if round < self.rho_warmup:
            return
        frozen_now = False
        if self.rho_refresh_mode == "freeze":
            if self.rho_frozen:
                return
            self.rho_frozen = True
            frozen_now = True
        elif (round - self.rho_warmup) % self.rho_refresh != 0:
            return
        if self.rho_projection == "budget":
            cap = np.ones(self.num_clients)
        else:  # avail
            cap = self.rho_beta * self._pi_hat_for_projection()
        total = self.budget * (1.0 - self.rho_slack)
        rho = project_rho(
            self.rho_data, cap, total, redistribute=self.rho_redistribute
        )
        if self.rho_subset_cert and self.rho_projection == "avail":
            # cert caps only reduce targets, so caps and budget stay satisfied
            rho = apply_prefix_cert_caps(
                rho, self._pi_hat_for_projection(), self.budget, self.rho_beta
            )
        self.rho_star = rho
        if frozen_now:
            self._on_freeze()

    def _on_freeze(self) -> None:
        """Hook invoked once when the projected target is frozen at W.
        Queue-bearing subclasses apply the rho_freeze_queue policy here."""
        return None

    def set_true_markov_params(self, p01, p10) -> None:
        """Inject ground-truth per-client transition probabilities (oracle)."""
        p01 = np.asarray(p01, dtype=float).reshape(-1)
        p10 = np.asarray(p10, dtype=float).reshape(-1)
        if p01.shape[0] != self.num_clients or p10.shape[0] != self.num_clients:
            return
        self.true_p01 = p01
        self.true_p10 = p10

    def _get_p01_p10(self, active: np.ndarray):
        """Return (p01, p10) over the active set: oracle if available, else estimated."""
        if self.markov_oracle and self.true_p01 is not None and self.true_p10 is not None:
            return self.true_p01[active], self.true_p10[active]
        p01 = self.estimator.p01_all()[active]
        p10 = np.array([self.estimator.p10(int(i)) for i in active], dtype=float)
        return p01, p10

    def observe(self, active_ids, inactive_ids, round: int) -> None:
        state = np.zeros(self.num_clients, dtype=int)
        state[self._as_sorted_array(active_ids)] = 1
        self.estimator.observe(state)
        if self.proj_estimator is not None:
            # Experiment-1 locked order: update the tracker with this round's
            # state BEFORE any refresh at the same round.
            self.proj_estimator.observe(state)
        self._refresh_rho_star(round)

    def select(self, active_ids: Iterable[int], round: int) -> np.ndarray:
        active = self._as_sorted_array(active_ids)
        if self.budget <= 0 or len(active) <= self.budget:
            self._last_ranked_active = active.copy()
            self._last_selection_round = int(round)
            return active

        scores = self._score(active)
        self._last_ranked_active = self._rank_active(active, scores, round)
        self._last_selection_round = int(round)
        selected = self._last_ranked_active[: self.budget]
        return np.sort(selected.astype(int))

    def _rank_active(self, active: np.ndarray, scores: np.ndarray, round: int) -> np.ndarray:
        """Apply the formal score ordering and deterministic unbiased tie-break."""
        active = np.asarray(active, dtype=int)
        scores = np.asarray(scores, dtype=float)
        if scores.shape != active.shape:
            raise ValueError("Selector scores must align one-to-one with active clients.")
        # Ties broken by an unbiased deterministic random priority derived from
        # (seed, round) - NOT by client id, which favored low-id clients at cold
        # start when many scores coincide (G0.2 audit fix).
        tie_rng = np.random.default_rng((int(self.args.seed) * 1_000_003 + int(round)) % (2 ** 63))
        tie_priority = tie_rng.permutation(len(active))
        order = np.lexsort((tie_priority, -scores))  # primary: score desc; ties: random
        return active[order].astype(int, copy=True)

    def ranked_candidate_pool(self, multiplier: int = 2) -> np.ndarray:
        """Return a read-only prefix of the most recent original ranking.

        The S1 probe uses ``2K`` to ask whether a representative subset exists
        inside the clients FedAPQ/CS already considered most competitive.  A
        copy is returned so instrumentation cannot mutate selector state.
        """
        multiplier = int(multiplier)
        if multiplier <= 0:
            raise ValueError("candidate-pool multiplier must be positive")
        if self._last_ranked_active.size == 0:
            return np.asarray([], dtype=int)
        if self.budget <= 0:
            limit = self._last_ranked_active.size
        else:
            limit = min(self._last_ranked_active.size, multiplier * self.budget)
        return self._last_ranked_active[:limit].copy()

    def update(self, selected_ids, losses: Dict[int, float], round: int) -> None:
        selected = self._as_sorted_array(selected_ids)
        selected_set = set(int(c) for c in selected)
        if (
            self.rho_refresh_mode == "freeze"
            and self.rho_freeze_queue == "recompute"
            and not self.rho_frozen
        ):
            x = np.zeros(self.num_clients, dtype=float)
            x[selected] = 1.0
            self._x_hist.append(x)
        for i in range(self.num_clients):
            chosen = i in selected_set
            if chosen:
                self.age[i] = 0
                if losses is not None and i in losses and np.isfinite(losses[i]):
                    self.last_loss[i] = float(losses[i])
                    self.selected_before[i] = True
            else:
                self.age[i] += 1
            # EMA historical selection rate
            self.r_hat[i] = (1.0 - self.gamma) * self.r_hat[i] + self.gamma * (1.0 if chosen else 0.0)

    # ---------------- per-term helpers (all over the active set) ----------------
    def _minmax(self, x: np.ndarray) -> np.ndarray:
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + self.eps)

    def _age_term(self, active: np.ndarray) -> np.ndarray:
        """Truncated log-normalized information age in [0, 1]."""
        a = np.minimum(self.age[active].astype(float), self.a_max)
        return np.log1p(a) / np.log1p(self.a_max)

    def _markov_term(self, active: np.ndarray) -> np.ndarray:
        """Opportunity-loss risk, min-max normalized within the active set.

        inverse (default, scheme B): m = log(1 + 1/(p01+eps))   -- long offline duration
        ratio   (ablation):          m = log(1 + p10/(p01+eps))  -- easy to leave & slow to return
        rh      (Markov-best):       m = R_i(H), expected #offline rounds over horizon H,
                                     surfaces the persistence dimension via lambda2^h.
        """
        p01, p10 = self._get_p01_p10(active)
        if self.markov_risk_mode == "ratio":
            m = np.log1p(p10 / (p01 + self.eps))
        elif self.markov_risk_mode == "rh":
            m = self._expected_offline_rounds(p01, p10, self.markov_horizon)
        else:  # inverse
            m = np.log1p(1.0 / (p01 + self.eps))
        return self._minmax(m)

    def _expected_offline_rounds(self, p01, p10, H):
        """R_i(H) = sum_{h=1..H} P(s_{t+h}=0 | s_t=1) = pi0 * [H - lambda2*(1-lambda2^H)/(1-lambda2)].

        pi0 = stationary offline prob = p10/(p01+p10); lambda2 = 1 - p01 - p10.
        Larger R -> longer expected offline over the horizon -> higher priority.
        """
        p01 = np.asarray(p01, dtype=float)
        p10 = np.asarray(p10, dtype=float)
        denom = p01 + p10
        safe_denom = denom > 1e-12
        pi0 = np.where(safe_denom, p10 / np.where(safe_denom, denom, 1.0), 0.0)
        lam = 1.0 - p01 - p10
        # geometric sum sum_{h=1..H} lam^h = lam*(1-lam^H)/(1-lam), guarding lam ~ 1
        near_one = np.abs(1.0 - lam) < 1e-9
        geom = np.where(near_one, float(H), lam * (1.0 - lam ** H) / np.where(near_one, 1.0, (1.0 - lam)))
        return pi0 * (H - geom)

    def _utility_term(self, active: np.ndarray) -> np.ndarray:
        """Rank-normalized utility in [0, 1]; higher loss -> higher utility.

        Never-selected clients are imputed with the median last-loss among
        already-selected active clients (0.5 if none selected yet).
        """
        seen = self.selected_before[active]
        seen_losses = self.last_loss[active][seen]
        median = float(np.median(seen_losses)) if seen_losses.size > 0 else 0.5
        u = np.where(seen, self.last_loss[active], median).astype(float)

        # average-rank so tied values (e.g. median-imputed cold-start clients)
        # share the same score instead of being ordered by client id (G0.2).
        ranks = rankdata(u, method="average") - 1.0
        return ranks / (u.shape[0] - 1 + self.eps)

    def _deficit_term(self, active: np.ndarray) -> np.ndarray:
        """Long-term participation deficit in [0, 1].

        trunc (default): min(d, d_max) / d_max  -- raw scale, structurally ~0.1.
        rank: rank-normalized within the active set so the deficit spans [0, 1]
              on the same scale as the utility term (larger deficit -> higher).
        """
        d = self.rho_star[active] / (self.r_hat[active] + self.eps)
        if self.deficit_norm == "rank":
            ranks = rankdata(d, method="average") - 1.0  # ties share rank (G0.2)
            return ranks / (d.shape[0] - 1 + self.eps)
        return np.minimum(d, self.d_max) / self.d_max

    @abstractmethod
    def _score(self, active: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MPASSelector(_StatefulSelector):
    """MPAS-RW selection score (multiplicative base-value x risk-enhancement):

        q_i = (lambda_u * u_bar + lambda_d * d_bar)
              * (1 + lambda_a * a_bar)
              * (1 + lambda_m * m_bar)
    """

    def __init__(self, args):
        super().__init__(args)
        self.lambda_u = float(getattr(args, "lambda_u", 1.0))
        self.lambda_d = float(getattr(args, "lambda_d", 0.5))
        self.lambda_a = float(getattr(args, "lambda_a", 0.5))
        self.lambda_m = float(getattr(args, "lambda_m", 1.0))

    def _score(self, active: np.ndarray) -> np.ndarray:
        u_bar = self._utility_term(active)
        d_bar = self._deficit_term(active)
        a_bar = self._age_term(active)
        m_bar = self._markov_term(active)
        base = self.lambda_u * u_bar + self.lambda_d * d_bar
        return base * (1.0 + self.lambda_a * a_bar) * (1.0 + self.lambda_m * m_bar)


class AoIKSelector(_StatefulSelector):
    """Age-only ablation: top-K by normalized information age."""

    def _score(self, active: np.ndarray) -> np.ndarray:
        return self._age_term(active)


class OortStyleKSelector(_StatefulSelector):
    """Utility-only ablation: top-K by rank-normalized data utility."""

    def _score(self, active: np.ndarray) -> np.ndarray:
        return self._utility_term(active)


class DeficitQueueSelector(_StatefulSelector):
    """MaxWeight / backpressure selection on the participation-deficit queue (§5.1).

        Q_i(t+1) = [ Q_i(t) + rho*_i - x_i(t) ]_+ ,   x_i(t) = 1{ i in S_t }
        S_t = top-K over available i of Q_i(t).

    This is the theoretical object behind deficit-aware selection: it drives the
    long-run selection rate to rho* using only realized availability + history,
    with no estimation of the availability dynamics. rho* comes from
    set_client_data_sizes (min(1, K*pi*)); uniform K/N otherwise.
    """

    def __init__(self, args):
        super().__init__(args)
        self.Q = np.zeros(self.num_clients, dtype=float)

    def _score(self, active: np.ndarray) -> np.ndarray:
        return self.Q[active]

    def update(self, selected_ids, losses, round: int) -> None:
        super().update(selected_ids, losses, round)
        x = np.zeros(self.num_clients, dtype=float)
        x[self._as_sorted_array(selected_ids)] = 1.0
        self.Q = np.maximum(0.0, self.Q + self.rho_star - x)

    def _on_freeze(self) -> None:
        if self.rho_freeze_queue == "reset":
            self.Q = np.zeros(self.num_clients, dtype=float)
        elif self.rho_freeze_queue == "recompute":
            Q = np.zeros(self.num_clients, dtype=float)
            for x in self._x_hist:
                Q = np.maximum(0.0, Q + self.rho_star - x)
            self.Q = Q


class DriftPlusPenaltySelector(DeficitQueueSelector):
    """FedAPQ selection layer: Lyapunov drift-plus-penalty over deficit queues.

        S_t = top-K over active i of  Q_i(t) + V * u_i(t)

    Q is the participation-deficit queue (fairness drift, inherited from
    DeficitQueueSelector) and u is the rank-normalized loss utility (penalty).
    V trades accuracy against long-term selection-rate fairness:
      V = 0   -> exactly DeficitQueueSelector (pure MaxWeight);
      V -> inf -> pure utility (loss-k).
    Combined with rho_projection=avail, the queue drifts toward
    availability-feasible, data-proportional target rates.
    """

    def __init__(self, args):
        super().__init__(args)
        self.V = float(getattr(args, "dpp_V", 1.0))
        if self.V < 0:
            raise ValueError(f"dpp_V must be >= 0, got {self.V}.")

    def _score(self, active: np.ndarray) -> np.ndarray:
        score = self.Q[active].astype(float)
        if self.V > 0:
            score = score + self.V * self._utility_term(active)
        return score


class UpdateNormDriftPlusPenaltySelector(DriftPlusPenaltySelector):
    """FedAPQ with a cached model-update-norm penalty (FedAPQ-UN).

    The queue, target projection, V, tie-breaking, and update recursion remain
    identical to FedAPQ.  Only the feedback scalar stored in ``last_loss`` by
    the shared state machine changes: main.py supplies the L2 norm of the
    already uploaded client model update instead of local training loss.

    This is a DELTA/FedPracIS-inspired utility proxy, not an implementation of
    DELTA sampling or importance correction.
    """

    def __init__(self, args):
        super().__init__(args)
        self.feedback_kind = "update_norm"
        # Read-only semantic alias used by diagnostics/tests.  The underlying
        # array is mutated in place by _StatefulSelector.update.
        self.last_update_norm = self.last_loss


class _KVibSamplingMixin:
    """K-Vib-inspired stochastic wrapper around an existing ranked selector.

    The base selector still supplies its formal ranking (FedAPQ or matched
    CS-UCB-Q).  Its top-K indicator is mixed with a K-Vib FTRL probability
    vector, after which fixed-size dependent rounding preserves the resulting
    marginals while enforcing exactly K selected clients.  This is an explicit
    empirical adaptation for time-varying active sets and a hard K budget; it
    does not inherit K-Vib's independent-sampling regret theorem.
    """

    def __init__(self, args):
        super().__init__(args)
        if self.budget <= 0:
            raise ValueError("K-Vib selector requires a positive selection budget.")
        horizon = int(getattr(args, "num_rounds", 0))
        if horizon <= 0:
            raise ValueError("K-Vib selector requires a positive num_rounds horizon.")
        self.kvib_theta = float(
            min(1.0, (self.num_clients / float(horizon * self.budget)) ** (1.0 / 3.0))
        )
        self.kvib_omega = np.zeros(self.num_clients, dtype=float)
        self.kvib_gamma = None
        self._kvib_last_probabilities = np.zeros(self.num_clients, dtype=float)
        self._kvib_last_base = np.asarray([], dtype=int)
        self._kvib_last_selected = np.asarray([], dtype=int)
        self._kvib_feedback_count = 0
        self._kvib_last_diag = {
            "kvib_enabled": 1,
            "kvib_theta": self.kvib_theta,
        }

    def select(self, active_ids: Iterable[int], round: int) -> np.ndarray:
        active = self._as_sorted_array(active_ids)
        self._kvib_last_probabilities.fill(0.0)
        if active.size == 0:
            self._last_ranked_active = active.copy()
            self._last_selection_round = int(round)
            self._kvib_last_base = active.copy()
            self._kvib_last_selected = active.copy()
            self._record_kvib_diagnostics(active, active, active)
            return active

        scores = self._score(active)
        ranked = self._rank_active(active, scores, round)
        self._last_ranked_active = ranked.copy()
        self._last_selection_round = int(round)
        k = min(self.budget, active.size)
        base_selected = ranked[:k].astype(int, copy=True)

        if active.size <= self.budget:
            probabilities = np.ones(active.size, dtype=float)
            selected = active.copy()
        else:
            if self.kvib_gamma is None:
                ftrl_input = np.ones(active.size, dtype=float)
            else:
                ftrl_input = self.kvib_omega[active] + float(self.kvib_gamma)
            ftrl = kvib_ftrl_probabilities(ftrl_input, k)
            uniform = np.full(active.size, k / float(active.size), dtype=float)
            kvib_probability = (
                (1.0 - self.kvib_theta) * ftrl + self.kvib_theta * uniform
            )
            base_indicator = np.isin(active, base_selected).astype(float)
            probabilities = (
                (1.0 - self.kvib_theta) * base_indicator
                + self.kvib_theta * kvib_probability
            )
            if not np.isclose(probabilities.sum(), k, atol=1e-9, rtol=0.0):
                raise FloatingPointError("FedAPQ-KVib marginals do not sum to K.")
            local_selected = dependent_round(probabilities, self.rng)
            selected = active[local_selected]

        self._kvib_last_probabilities[active] = probabilities
        self._kvib_last_base = np.sort(base_selected)
        self._kvib_last_selected = np.sort(selected.astype(int))
        self._record_kvib_diagnostics(active, base_selected, selected)
        return self._kvib_last_selected.copy()

    def _record_kvib_diagnostics(self, active, base_selected, selected) -> None:
        active = np.asarray(active, dtype=int)
        selected = np.asarray(selected, dtype=int)
        base_selected = np.asarray(base_selected, dtype=int)
        p = self._kvib_last_probabilities[active] if active.size else np.asarray([])
        selected_p = (
            self._kvib_last_probabilities[selected] if selected.size else np.asarray([])
        )
        overlap = (
            len(set(map(int, base_selected)) & set(map(int, selected)))
            / float(max(1, base_selected.size))
        )
        self._kvib_last_diag = {
            "kvib_enabled": 1,
            "kvib_theta": float(self.kvib_theta),
            "kvib_gamma": (
                float(self.kvib_gamma) if self.kvib_gamma is not None else float("nan")
            ),
            "kvib_active_count": int(active.size),
            "kvib_probability_sum": float(p.sum()) if p.size else 0.0,
            "kvib_probability_min": float(p.min()) if p.size else float("nan"),
            "kvib_probability_max": float(p.max()) if p.size else float("nan"),
            "kvib_selected_probability_min": (
                float(selected_p.min()) if selected_p.size else float("nan")
            ),
            "kvib_ht_factor_max": (
                float(np.max(1.0 / selected_p)) if selected_p.size else float("nan")
            ),
            "kvib_base_overlap": float(overlap),
            "kvib_omega_mean": float(np.mean(self.kvib_omega)),
            "kvib_omega_max": float(np.max(self.kvib_omega)),
            "kvib_feedback_count": int(self._kvib_feedback_count),
        }

    def inclusion_probabilities(self, selected_ids) -> dict:
        selected = self._as_sorted_array(selected_ids)
        if not np.array_equal(selected, self._kvib_last_selected):
            raise ValueError("Requested K-Vib probabilities do not match the latest selected set.")
        probabilities = self._kvib_last_probabilities[selected]
        if selected.size and (
            np.any(~np.isfinite(probabilities)) or np.any(probabilities <= 0.0)
        ):
            raise FloatingPointError("Selected K-Vib client has no positive inclusion probability.")
        return {int(cid): float(prob) for cid, prob in zip(selected, probabilities)}

    def update_sampling_feedback(self, selected_ids, innovation_norms, round: int) -> None:
        """Update K-Vib FTRL storage with HT-estimated innovation feedback."""
        selected = self._as_sorted_array(selected_ids)
        if innovation_norms is None:
            raise ValueError("K-Vib selector requires weighted-MIFA innovation feedback.")
        feedback = []
        for cid in selected:
            norm = float(innovation_norms.get(int(cid), float("nan")))
            probability = float(self._kvib_last_probabilities[int(cid)])
            if not np.isfinite(norm) or norm < 0.0:
                raise FloatingPointError(f"Invalid MIFA innovation norm for client {cid}: {norm}.")
            if not np.isfinite(probability) or probability <= 0.0:
                raise FloatingPointError(
                    f"Invalid K-Vib inclusion probability for client {cid}: {probability}."
                )
            pi_value = float(self.data_fraction[int(cid)] * norm)
            feedback.append(pi_value)

        if self.kvib_gamma is None and feedback:
            # The K-Vib paper recommends estimating G from the mean first-round
            # observed client feedback.  Freeze the resulting regularizer so
            # the canary has no post-hoc scale tuning.
            g_hat = max(float(np.mean(feedback)), 1e-12)
            self.kvib_gamma = max(
                g_hat ** 2 * self.num_clients / (self.kvib_theta * self.budget),
                1e-12,
            )

        for cid, pi_value in zip(selected, feedback):
            probability = float(self._kvib_last_probabilities[int(cid)])
            self.kvib_omega[int(cid)] += pi_value ** 2 / probability
        self._kvib_feedback_count += len(feedback)
        # Refresh stateful parts without altering the already-recorded
        # probability/selection diagnostics for this round.
        self._kvib_last_diag["kvib_gamma"] = float(self.kvib_gamma)
        self._kvib_last_diag["kvib_omega_mean"] = float(np.mean(self.kvib_omega))
        self._kvib_last_diag["kvib_omega_max"] = float(np.max(self.kvib_omega))
        self._kvib_last_diag["kvib_feedback_count"] = int(self._kvib_feedback_count)

    def round_diagnostics(self) -> dict:
        return dict(self._kvib_last_diag)


class MarkovRiskKSelector(_StatefulSelector):
    """Markov-risk-only ablation: top-K by opportunity-loss risk."""

    def _score(self, active: np.ndarray) -> np.ndarray:
        return self._markov_term(active)


class DeficitKSelector(_StatefulSelector):
    """Deficit-only ablation: top-K by long-term participation deficit."""

    def _score(self, active: np.ndarray) -> np.ndarray:
        return self._deficit_term(active)


class F3ASTSelector(_StatefulSelector):
    """F3AST (Ribero, Vikalo & de Veciana, IEEE JSTSP 2023), Algorithm 1.

    Server maintains an EMA participation rate r(t) = (1-beta)r + beta*1_S and
    greedily selects the K available clients with the largest entries of
    -grad H(r), where H(r) = sum_k p_k^2 / r_k (independent availability) or
    sum_k p_k / r_k (positively correlated; --f3ast_correlated). Aggregation
    uses the unbiased importance weights p_k / r_k(t), exposed through
    ``aggregation_weights`` and consumed by FedAvg as external weights
    (adapted to this platform's parameter-averaging server).
    """

    def __init__(self, args):
        super().__init__(args)
        self.f3ast_beta = float(getattr(args, "f3ast_beta", 0.05))
        if not 0.0 < self.f3ast_beta < 1.0:
            raise ValueError(f"f3ast_beta must be in (0,1), got {self.f3ast_beta}.")
        self.f3ast_correlated = bool(getattr(args, "f3ast_correlated", False))
        self.r_min = 1e-3
        budget_frac = (self.budget / self.num_clients) if self.budget > 0 else 1.0
        self.r_rate = np.full(self.num_clients, max(budget_frac, self.r_min), dtype=float)

    def _p(self) -> np.ndarray:
        s = self.rho_data.sum()
        return self.rho_data / s if s > 0 else np.full(self.num_clients, 1.0 / self.num_clients)

    def _score(self, active: np.ndarray) -> np.ndarray:
        p = self._p()[active]
        r = np.maximum(self.r_rate[active], self.r_min)
        return (p / r ** 2) if self.f3ast_correlated else (p ** 2 / r ** 2)

    def update(self, selected_ids, losses, round: int) -> None:
        super().update(selected_ids, losses, round)
        x = np.zeros(self.num_clients, dtype=float)
        x[self._as_sorted_array(selected_ids)] = 1.0
        self.r_rate = (1.0 - self.f3ast_beta) * self.r_rate + self.f3ast_beta * x

    def aggregation_weights(self, selected_ids) -> dict:
        p = self._p()
        r = np.maximum(self.r_rate, self.r_min)
        return {int(i): float(p[int(i)] / r[int(i)]) for i in selected_ids}


class CSUCBQSelector(_StatefulSelector):
    """CS-UCB-Q-style baseline (Xia et al., IEEE TWC 2020), adapted:

    UCB utility + virtual fairness queues under the SAME target rates rho* as
    the deficit methods (their uniform minimum-rate constraint generalized to
    data-proportional targets for comparability).

        D_i(t+1) = [D_i(t) + rho*_i - x_i(t)]_+
        score_i  = D_i(t) + eta * UCB_i(t),
        UCB_i    = ybar_i + sqrt(2 ln t / m_i),  never-selected -> forced explore.

    Reward y in [0,1] is the truncated normalized local loss min(loss, L)/L
    (statistical utility; L = --csucbq_loss_cap).
    """

    def __init__(self, args):
        super().__init__(args)
        self.eta = float(getattr(args, "csucbq_eta", 1.0))
        self.loss_cap = float(getattr(args, "csucbq_loss_cap", 3.0))
        self.D = np.zeros(self.num_clients, dtype=float)
        self.reward_sum = np.zeros(self.num_clients, dtype=float)
        self.m = np.zeros(self.num_clients, dtype=np.int64)
        self._t = 0

    def _score(self, active: np.ndarray) -> np.ndarray:
        t = max(self._t, 1)
        ucb = np.empty(len(active), dtype=float)
        for j, i in enumerate(active):
            if self.m[i] == 0:
                ucb[j] = np.inf                       # forced exploration
            else:
                mean = self.reward_sum[i] / self.m[i]
                ucb[j] = min(1.0, mean + np.sqrt(2.0 * np.log(t) / self.m[i]))
        score = self.D[active] + self.eta * ucb
        # inf stays inf regardless of D
        return score

    def update(self, selected_ids, losses, round: int) -> None:
        super().update(selected_ids, losses, round)
        self._t += 1
        x = np.zeros(self.num_clients, dtype=float)
        for i in self._as_sorted_array(selected_ids):
            x[i] = 1.0
            self.m[i] += 1
            if losses is not None and int(i) in losses and np.isfinite(losses[int(i)]):
                self.reward_sum[i] += min(float(losses[int(i)]), self.loss_cap) / self.loss_cap
        self.D = np.maximum(0.0, self.D + self.rho_star - x)

    def _on_freeze(self) -> None:
        # same policy for the CS-UCB-Q virtual queue when it is run behind
        # the projection layer (fair-battlefield arm)
        if self.rho_freeze_queue == "reset":
            self.D = np.zeros(self.num_clients, dtype=float)
        elif self.rho_freeze_queue == "recompute":
            D = np.zeros(self.num_clients, dtype=float)
            for x in self._x_hist:
                D = np.maximum(0.0, D + self.rho_star - x)
            self.D = D


class KVibDriftPlusPenaltySelector(_KVibSamplingMixin, DriftPlusPenaltySelector):
    """FedAPQ ranking with K-Vib-inspired positive marginals and fixed-K draw."""


class KVibCSUCBQSelector(_KVibSamplingMixin, CSUCBQSelector):
    """Matched CS-UCB-Q ranking with the identical K-Vib/HT module."""


def build_selector(args) -> BaseSelector:
    selector_name = getattr(args, "selection_strategy", "full").lower()
    selectors = {
        "full": FullParticipationSelector,
        "random-k": RandomKSelector,
        "random_k": RandomKSelector,
        "mpas": MPASSelector,
        "aoi-k": AoIKSelector,
        "aoi_k": AoIKSelector,
        # loss-k is the honest name (loss-only utility); oort-k kept as a legacy alias.
        "loss-k": OortStyleKSelector,
        "loss_k": OortStyleKSelector,
        "oort-k": OortStyleKSelector,
        "oort_k": OortStyleKSelector,
        "markov-k": MarkovRiskKSelector,
        "markov_k": MarkovRiskKSelector,
        "deficit-k": DeficitKSelector,
        "deficit_k": DeficitKSelector,
        "deficit-queue": DeficitQueueSelector,
        "deficit_queue": DeficitQueueSelector,
        "maxweight": DeficitQueueSelector,
        "dpp": DriftPlusPenaltySelector,
        "drift-plus-penalty": DriftPlusPenaltySelector,
        "fedapq": DriftPlusPenaltySelector,
        "fedapq-un": UpdateNormDriftPlusPenaltySelector,
        "fedapq_un": UpdateNormDriftPlusPenaltySelector,
        "dpp-update-norm": UpdateNormDriftPlusPenaltySelector,
        "dpp-kvib": KVibDriftPlusPenaltySelector,
        "dpp_kvib": KVibDriftPlusPenaltySelector,
        "fedapq-kvib": KVibDriftPlusPenaltySelector,
        "fedapq_kvib": KVibDriftPlusPenaltySelector,
        "f3ast": F3ASTSelector,
        "cs-ucb-q": CSUCBQSelector,
        "csucbq": CSUCBQSelector,
        "cs-ucb-q-kvib": KVibCSUCBQSelector,
        "csucbq-kvib": KVibCSUCBQSelector,
        "csucbq_kvib": KVibCSUCBQSelector,
    }

    try:
        return selectors[selector_name](args)
    except KeyError as exc:
        available = ", ".join(sorted(selectors))
        raise ValueError(f"Selector `{selector_name}` not found. Available selectors: {available}") from exc
