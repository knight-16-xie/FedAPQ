"""Marginal availability estimators for the FedAPQ projection layer (Phase A).

The projection cap only needs the marginal availability pi_i(t); it does not
need transition probabilities.  Two estimators are provided:

  EWMAOccupancyEstimator   -- forgetting-aware tracker (FedAPQ-Track candidate,
                              Experiment-1 locked semantics: init 0.5, update
                              every observed round, alpha = 2/(L+1));
  WindowOccupancyEstimator -- fixed-window occupancy mean, DIAGNOSTIC ONLY
                              (Experiment 1 showed it over-trims target mass;
                              it must not be promoted to a formal arm).

Both expose the same minimal interface consumed by the selector:
    observe(state_vector)  -- full 0/1 participation vector, every round;
    pi_hat_all()           -- current marginal availability estimate.

The expanding-window Markov estimator (fedapq/selection/markov_estimator.py) remains
the default projection source (`--rho_estimator markov-expanding`) so the
frozen formal configuration is bit-for-bit unchanged.
"""

import collections

import numpy as np


def _validate_state(state_vector, num_clients: int) -> np.ndarray:
    state = np.asarray(state_vector, dtype=float).reshape(-1)
    if state.shape[0] != num_clients:
        raise ValueError(
            f"state_vector length {state.shape[0]} != num_clients {num_clients}"
        )
    if not np.all((state == 0.0) | (state == 1.0)):
        raise ValueError("state_vector must contain only 0/1 entries.")
    return state


class EWMAOccupancyEstimator:
    """pi_hat(t) = (1 - alpha) * pi_hat(t-1) + alpha * s(t).

    Experiment-1 locked mapping: alpha = 2 / (effective_window + 1); the
    formal Track candidate is effective_window=40 (alpha = 2/41).  The 0.5
    initialisation is part of the locked Experiment-1 semantics; changing it
    requires re-running the Phase-B falsification with the production code.
    """

    def __init__(
        self,
        num_clients: int,
        effective_window: int = 40,
        alpha: float | None = None,
        init: float = 0.5,
    ):
        self.num_clients = int(num_clients)
        if self.num_clients <= 0:
            raise ValueError(f"num_clients must be positive, got {num_clients}.")
        if alpha is None:
            if effective_window <= 0:
                raise ValueError(
                    f"effective_window must be positive, got {effective_window}."
                )
            alpha = 2.0 / (float(effective_window) + 1.0)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
        if not 0.0 <= init <= 1.0:
            raise ValueError(f"init must be in [0, 1], got {init}.")
        self.alpha = float(alpha)
        self.effective_window = int(effective_window)
        self._pi = np.full(self.num_clients, float(init), dtype=float)
        self.n_obs = 0

    def observe(self, state_vector) -> None:
        state = _validate_state(state_vector, self.num_clients)
        self._pi = (1.0 - self.alpha) * self._pi + self.alpha * state
        self.n_obs += 1

    def pi_hat_all(self) -> np.ndarray:
        return self._pi.copy()


class WindowOccupancyEstimator:
    """Occupancy mean over the last `window` observed rounds (diagnostic)."""

    def __init__(self, num_clients: int, window: int = 40, init: float = 0.5):
        self.num_clients = int(num_clients)
        if self.num_clients <= 0:
            raise ValueError(f"num_clients must be positive, got {num_clients}.")
        if window <= 0:
            raise ValueError(f"window must be positive, got {window}.")
        if not 0.0 <= init <= 1.0:
            raise ValueError(f"init must be in [0, 1], got {init}.")
        self.window = int(window)
        self.init = float(init)
        self._buffer: collections.deque = collections.deque(maxlen=self.window)
        self.n_obs = 0

    def observe(self, state_vector) -> None:
        self._buffer.append(_validate_state(state_vector, self.num_clients))
        self.n_obs += 1

    def pi_hat_all(self) -> np.ndarray:
        if not self._buffer:
            return np.full(self.num_clients, self.init, dtype=float)
        return np.mean(np.stack(self._buffer, axis=0), axis=0)


def build_projection_estimator(kind: str, num_clients: int, args):
    """Factory used by the selector.  Returns None for `markov-expanding`
    (the selector then keeps its existing Markov-estimator projection path)."""
    kind = str(kind).lower()
    if kind == "markov-expanding":
        return None
    effective_window = int(getattr(args, "rho_effective_window", 40))
    alpha_override = float(getattr(args, "rho_ewma_alpha", 0.0) or 0.0)
    if kind == "ewma-occupancy":
        return EWMAOccupancyEstimator(
            num_clients,
            effective_window=effective_window,
            alpha=alpha_override if alpha_override > 0.0 else None,
        )
    if kind == "window-occupancy":
        return WindowOccupancyEstimator(num_clients, window=effective_window)
    raise ValueError(
        "rho_estimator must be 'markov-expanding', 'ewma-occupancy' or "
        f"'window-occupancy', got '{kind}'."
    )
