"""Online estimator of two-state Markov availability per client.
整体思路是把每个客户端的可用性看作一个两状态马尔可夫链：
状态 1 表示活跃，状态 0 表示不活跃
每一轮联邦训练观测到所有客户端的当前状态后，就更新"上一轮状态 → 这一轮状态"的转移计数，
并用这些计数估计两个核心概率：p01（不活跃→活跃，即"回归"概率）和 p10（活跃→不活跃，即"掉线"概率）
Maintains transition counts for every client and returns Beta-smoothed
estimates of the return probability p01 (inactive -> active) and the
drop probability p10 (active -> inactive).

Convention (locked across the whole project, see 01_problem_formulation):
    state 1 == active, state 0 == inactive.
    N[i, a, b] counts observed transitions from state a to state b for client i.

Method v0.7 (scheme B) only needs p01 for the scarcity term, but we keep all
four counts (still O(N) scalars) so scheme A/C ablations need no interface
change.
"""

import numpy as np


class MarkovAvailabilityEstimator:
    def __init__(self, num_clients: int, beta: float = 1.0):
        if beta <= 0:
            raise ValueError(f"`beta` must be positive, got {beta}.")
        self.num_clients = int(num_clients)
        self.beta = float(beta)
        # counts[i, from_state, to_state]
        # 维护一个形状为 (num_clients, 2, 2) 的计数张量 counts，counts[i, a, b] 记录客户端 i 从状态 a 转移到状态 b 的次数
        self.counts = np.zeros((self.num_clients, 2, 2), dtype=np.int64)
        # previous-round state vector; None until the first observation
        self._prev_state = None

    def observe(self, state_vector):
        """Update transition counts from the previous round to the current one.

        Args:
            state_vector: length-`num_clients` array of {0, 1}; 1 == active.
        """
        state = np.asarray(state_vector, dtype=int).reshape(-1)
        if state.shape[0] != self.num_clients:
            raise ValueError(
                "state_vector length {} != num_clients {}".format(
                    state.shape[0], self.num_clients
                )
            )
        if not np.all((state == 0) | (state == 1)):
            raise ValueError("state_vector must contain only 0/1 entries.")

        if self._prev_state is not None:
            for i in range(self.num_clients):
                self.counts[i, self._prev_state[i], state[i]] += 1
        self._prev_state = state

    def _smoothed(self, n_from0, n_to1):
        """Beta(beta, beta) posterior mean of P(next == 1 | from)."""
        # 平滑估计函数
        return (n_to1 + self.beta) / (n_from0 + 2.0 * self.beta)

    def p01(self, i: int) -> float:
        """Return probability: inactive (0) -> active (1)."""
        n00 = self.counts[i, 0, 0]
        n01 = self.counts[i, 0, 1]
        return self._smoothed(n00 + n01, n01)

    def p10(self, i: int) -> float:
        """Drop probability: active (1) -> inactive (0)."""
        n10 = self.counts[i, 1, 0]
        n11 = self.counts[i, 1, 1]
        return self._smoothed(n10 + n11, n10)

    def p01_all(self) -> np.ndarray:
        n00 = self.counts[:, 0, 0]
        n01 = self.counts[:, 0, 1]
        return (n01 + self.beta) / (n00 + n01 + 2.0 * self.beta)

    def p10_all(self) -> np.ndarray:
        n10 = self.counts[:, 1, 0]
        n11 = self.counts[:, 1, 1]
        return (n10 + self.beta) / (n10 + n11 + 2.0 * self.beta)

    def n_transitions(self) -> np.ndarray:
        """Total observed transitions per client (warm-up gating)."""
        return self.counts.sum(axis=(1, 2))

    def pi_hat_all(self) -> np.ndarray:
        """Stationary availability estimate pi_i = p01 / (p01 + p10)."""
        p01 = self.p01_all()
        p10 = self.p10_all()
        return p01 / (p01 + p10)

    def pi_hat_lcb_all(self, z: float = 1.0) -> np.ndarray:
        """Conservative lower confidence bound on stationary availability.

        Uses a normal approximation of the Beta posteriors: LCB on p01 and
        UCB on p10, then pi_lcb = p01_lcb / (p01_lcb + p10_ucb). With few
        observations the bound stays close to the prior (0.5 shrunk down),
        which makes the availability projection conservative early on.
        """
        n0 = self.counts[:, 0, 0] + self.counts[:, 0, 1]
        n1 = self.counts[:, 1, 0] + self.counts[:, 1, 1]
        p01 = self.p01_all()
        p10 = self.p10_all()
        se01 = np.sqrt(p01 * (1.0 - p01) / (n0 + 2.0 * self.beta + 1.0))
        se10 = np.sqrt(p10 * (1.0 - p10) / (n1 + 2.0 * self.beta + 1.0))
        p01_lcb = np.clip(p01 - z * se01, 1e-6, 1.0)
        p10_ucb = np.clip(p10 + z * se10, 1e-6, 1.0)
        return p01_lcb / (p01_lcb + p10_ucb)
