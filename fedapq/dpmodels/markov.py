import random
import numpy as np
from fedapq.dpmodels.dpmodel import BaseDPModel



class markov(BaseDPModel):
    def __init__(self, args):
        super().__init__(args)

        self.num_clients = args.num_clients
        self.num_rounds = args.num_rounds
        # self.round_start = args.round_start

        self.client_state = np.zeros((self.num_clients, self.num_rounds))
        self.client_state = self.set_pattern()

    
    ''' Schedule clients for each round '''
    def set_pattern(self,):
        random.seed(self.args.seed+2)
        np.random.seed(self.args.seed+2)


        ''' Clients participate based on a Markov chain.
            There are 2 states: active and inactive.
            - Active: `active_prob` probability to stay active in the next round, `1-active_prob` probability to become inactive.
            - Inactive: `inactive_prob` probability to stay inactive in the next round, `1-inactive_prob` probability to become active.

                (1 - active_prob)
                    --------
                    |      |
                    v      |  
            ------------  ==> active_prob ===>  ----------
            | inactive |                        | active |
            ------------  <== inactive_prob ==  ----------
                                                |      ^
                                                |      |
                                                --------
                                        (1 - inactive_prob)

        '''

        def build_transition_matrix(active_stay_prob, inactive_stay_prob):
            active_stay_prob = self._validate_probability(
                active_stay_prob,
                "markov_active_stay_prob",
            )
            inactive_stay_prob = self._validate_probability(
                inactive_stay_prob,
                "markov_inactive_stay_prob",
            )
            return np.array([
                [1 - inactive_stay_prob, inactive_stay_prob],   # inactive -> active, inactive -> inactive
                [active_stay_prob, 1 - active_stay_prob],       #   active -> active,   active -> inactive
            ])

        if getattr(self.args, "participation_hetero", False):
            # (active_stay, inactive_stay); aligned with 05_heterogeneous_participation_setup.md
            cluster_specs = [
                (0.9, 0.3),  # Stable      : p10=0.10, p01=0.70, pi=0.875, offline~1.4 rounds
                (0.9, 0.9),  # Intermittent: p10=0.10, p01=0.10, pi=0.500, offline~10 rounds
                (0.5, 0.5),  # Sporadic    : p10=0.50, p01=0.50, pi=0.500, offline~2 rounds
            ]
            self.cluster_specs = cluster_specs
            assignment = str(getattr(self.args, "cluster_assignment", "mod")).lower()
            if assignment == "size-adversarial":
                # Pre-registered stress scenario (R'2): data size negatively
                # correlated with availability - largest-data third goes to the
                # sticky Intermittent cluster, middle to Sporadic, smallest to
                # Stable. Requires main.py to attach raw client data sizes.
                sizes = getattr(self.args, "_client_raw_sizes", None)
                if sizes is None or len(sizes) != self.num_clients:
                    raise ValueError(
                        "cluster_assignment=size-adversarial requires client "
                        "data sizes (main.py attaches args._client_raw_sizes)."
                    )
                order = np.argsort(-np.asarray(sizes, dtype=float), kind="stable")
                self.cluster_of = np.empty(self.num_clients, dtype=int)
                third = self.num_clients // 3
                self.cluster_of[order[:third]] = 1                 # Intermittent
                self.cluster_of[order[third:2 * third]] = 2        # Sporadic
                self.cluster_of[order[2 * third:]] = 0             # Stable
            elif assignment == "mod":
                self.cluster_of = np.array(
                    [c % len(cluster_specs) for c in range(self.num_clients)],
                    dtype=int,
                )
            else:
                raise ValueError(
                    f"cluster_assignment must be 'mod' or 'size-adversarial', got '{assignment}'."
                )
            client_matrices = [
                build_transition_matrix(*cluster_specs[self.cluster_of[c]])
                for c in range(self.num_clients)
            ]
        else:
            transition_matrix = build_transition_matrix(
                self.args.markov_active_stay_prob,
                self.args.markov_inactive_stay_prob,
            )
            self.cluster_specs = None
            self.cluster_of = None
            client_matrices = [transition_matrix for _ in range(self.num_clients)]

        ''' Expose the TRUE per-client transition probabilities (oracle).
            For matrix row0=inactive [p01, 1-p01], row1=active [1-p10, p10]:
              p01 = P(inactive->active) = matrix[0, 0]
              p10 = P(active->inactive) = matrix[1, 1]
        '''
        self.true_p01 = np.array([client_matrices[c][0, 0] for c in range(self.num_clients)], dtype=float)
        self.true_p10 = np.array([client_matrices[c][1, 1] for c in range(self.num_clients)], dtype=float)

        ''' Randomly assign the initial state (round=0) for each client '''
        self.client_state[:, 0] = np.random.choice([0, 1], self.num_clients)

        ''' Update the state of clients based on the transition matrix '''
        for r in range(1, self.num_rounds):
            for c in range(self.num_clients):
                self.client_state[c, r] = np.random.choice(
                    [1, 0],
                    p=client_matrices[c][int(self.client_state[c, r-1])],
                )

        # Optional common-shock gating (revision Tier-C, Level-III scenario):
        # a shared sticky on/off gate multiplies the availability of a declared
        # group, so each member's MARGINAL availability still supports its cap
        # while the group's JOINT service supply collapses when the gate is
        # off. Members get high-availability individual chains (Stable spec),
        # then the gate is applied on top.
        self.shock_group = None
        if int(getattr(self.args, "markov_common_shock", 0) or 0):
            frac = float(getattr(self.args, "shock_group_frac", 0.2))
            g_n = max(1, int(round(frac * self.num_clients)))
            assign = str(getattr(self.args, "shock_group_assignment", "size-top")).lower()
            if assign == "size-top":
                sizes = getattr(self.args, "_client_raw_sizes", None)
                if sizes is None or len(sizes) != self.num_clients:
                    raise ValueError(
                        "shock_group_assignment=size-top requires client data "
                        "sizes (main.py attaches args._client_raw_sizes)."
                    )
                group = np.argsort(-np.asarray(sizes, dtype=float), kind="stable")[:g_n]
            elif assign == "mod":
                group = np.arange(g_n)
            else:
                raise ValueError(
                    f"shock_group_assignment must be 'size-top' or 'mod', got '{assign}'."
                )
            group = np.sort(np.asarray(group, dtype=int))
            z_matrix = build_transition_matrix(0.9, 0.3)  # Stable spec, pi=0.875
            for c in group:
                self.client_state[c, 0] = np.random.choice([0, 1])
                for r in range(1, self.num_rounds):
                    self.client_state[c, r] = np.random.choice(
                        [1, 0], p=z_matrix[int(self.client_state[c, r - 1])]
                    )
                # NOTE: the gated process is no longer a two-state chain per
                # client; these describe only the individual component (oracle
                # score arms are not used in the shock experiments).
                self.true_p01[c] = z_matrix[0, 0]
                self.true_p10[c] = z_matrix[1, 1]
            gate_matrix = build_transition_matrix(
                float(getattr(self.args, "shock_gate_active_stay", 0.9)),
                float(getattr(self.args, "shock_gate_inactive_stay", 0.9)),
            )
            gate = np.zeros(self.num_rounds, dtype=int)
            gate[0] = 1
            for r in range(1, self.num_rounds):
                gate[r] = np.random.choice([1, 0], p=gate_matrix[int(gate[r - 1])])
            self.client_state[group, :] = self.client_state[group, :] * gate[None, :]
            self.shock_group = group
            print(
                "[Markov DP] common shock: group={} clients ({}), gate on-rate={:.3f}".format(
                    g_n, assign, float(gate.mean())
                )
            )

        # Optionally force at least one active client per round. Default OFF for
        # protocol v2: the patch perturbs the chain law and biases the oracle
        # parameters (G0.2 audit fix). Trigger count is recorded either way.
        self.forced_active_rounds = int(
            np.sum(self.client_state.sum(axis=0) == 0)
        )
        if getattr(self.args, "markov_ensure_active", False):
            for r in range(self.num_rounds):
                if np.sum(self.client_state[:, r]) == 0:
                    c = np.random.randint(0, self.num_clients)
                    self.client_state[c, r] = 1
        if self.forced_active_rounds > 0:
            print(
                "[Markov DP] {} all-offline round(s); ensure_active={}".format(
                    self.forced_active_rounds,
                    bool(getattr(self.args, "markov_ensure_active", False)),
                )
            )

        return self.client_state

    @staticmethod
    def _validate_probability(value, name):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"`{name}` must be between 0 and 1, got {value}.")
        return value
