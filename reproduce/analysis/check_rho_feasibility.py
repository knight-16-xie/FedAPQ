"""Check whether the deficit-queue target rate rho* is feasible for every client.

The MaxWeight proposition (02_method §5.2) drives the realized selection rate to
rho* ONLY if rho* lies in the capacity region. A necessary per-client condition
is rho*_i <= pi_avail_i, the client's stationary availability: you cannot select
a client more often than it is online. If rho*_i > pi_avail_i, that client's
queue diverges and its realized rate saturates at ~pi_avail_i, NOT rho*_i --
which would make the "realized rate vs rho*" figure (Fig 4) look broken unless
framed as rate -> min(rho*, pi_avail).

This script reconstructs, for the given experiment config:
  - pi_avail_i : true stationary online prob from the Markov clusters,
  - rho*_i     : min(1, K * pi*_i) from actual per-client data sizes,
and reports any infeasible clients.

Run from the repo root, e.g.:
    python -m reproduce.analysis.check_rho_feasibility --num_clients 20 --selection_budget 5
    python -m reproduce.analysis.check_rho_feasibility --num_clients 100 --selection_budget 10
"""

import argparse
import types

import numpy as np

from fedapq.utils.data_model import DataModel
from fedapq.utils.util import seed_everything
from fedapq.dpmodels.markov import markov


def build_args():
    p = argparse.ArgumentParser("rho* feasibility check")
    p.add_argument("--dataset", default="Cifar10", type=str)
    p.add_argument("--num_clients", default=20, type=int)
    p.add_argument("--selection_budget", default=5, type=int)
    p.add_argument("--num_rounds", default=80, type=int)
    p.add_argument("--alpha", default=0.1, type=float)
    p.add_argument("--num_classes", default=10, type=int)
    p.add_argument("--num_domains", default=4, type=int)
    p.add_argument("--model", default="SimpleCNN", type=str)
    p.add_argument("--augmentation", default=0, type=int)
    p.add_argument("--load_data_to_memory", default=1, type=int)
    p.add_argument("--custom_data_path", default="./data/office_caltech_10/Amazon/", type=str)
    p.add_argument("--cuda", default="cpu", type=str)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--skew_type", default="label", type=str)
    p.add_argument("--participation_hetero", action="store_true", default=True)
    p.add_argument("--markov_active_stay_prob", default=0.8, type=float)
    p.add_argument("--markov_inactive_stay_prob", default=0.8, type=float)
    p.add_argument("--val_ratio", default=0.2, type=float)
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--incremental_type", default="client-incremental", type=str)
    return p.parse_args()


def client_data_sizes(args):
    """Per-client total training-sample counts under the actual partition."""
    seed_everything(args.seed)
    client_datasets, _ = DataModel().load_noniid_partition(dataset=args.dataset, args=args)
    sizes = []
    for i in range(args.num_clients):
        ds = client_datasets[i]
        # ds is a dict {domain_name: subset}; sum the lengths
        total = sum(len(v) for v in ds.values())
        sizes.append(total)
    return np.asarray(sizes, dtype=float)


def main():
    args = build_args()
    K, N = args.selection_budget, args.num_clients

    # 1) true stationary availability per client from the Markov clusters
    m = markov(args)
    p01, p10 = m.true_p01, m.true_p10
    pi_avail = p01 / (p01 + p10)        # stationary P(active)

    # 2) rho* from actual data sizes
    try:
        sizes = client_data_sizes(args)
        pi_star = sizes / sizes.sum()
        src = "actual data partition"
    except Exception as exc:               # noqa: BLE001
        print(f"[warn] could not load data ({exc}); assuming equal sizes.")
        pi_star = np.full(N, 1.0 / N)
        src = "equal-size assumption"
    rho_star = np.minimum(1.0, K * pi_star)

    infeasible = rho_star > pi_avail + 1e-9
    print(f"config: N={N}, K={K}, rho* source = {src}")
    print(f"rho* range: [{rho_star.min():.3f}, {rho_star.max():.3f}]  (K/N = {K/N:.3f})")
    print(f"pi_avail range: [{pi_avail.min():.3f}, {pi_avail.max():.3f}]")
    print(f"infeasible clients (rho* > availability): {int(infeasible.sum())} / {N}")
    if infeasible.any():
        print("  -> Fig 4 must be framed as realized rate -> min(rho*, pi_avail).")
        for i in np.where(infeasible)[0]:
            print(f"    client {i}: rho*={rho_star[i]:.3f} > avail={pi_avail[i]:.3f}")
    else:
        print("  -> all feasible: realized rate should converge to rho*. Fig 4 clean.")
    # also report by cluster if hetero
    if getattr(m, "cluster_of", None) is not None:
        print("per-cluster availability:",
              {int(c): round(float(pi_avail[m.cluster_of == c][0]), 3)
               for c in np.unique(m.cluster_of)})


if __name__ == "__main__":
    main()
