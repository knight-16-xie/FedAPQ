import argparse
import csv
import datetime
import time
import json
import os
import torch
import random
import numpy as np
from colorama import Fore, Style
from fedapq.server import FLserver
from fedapq.client import FLclient
from fedapq.selection import build_selector
from fedapq.selection.update_utility import model_update_l2_norm
from fedapq.utils.csv_naming import budget_csv_name
from fedapq.utils.util import *
from fedapq.utils.data_model import DataModel

try:
    import nni
except ModuleNotFoundError:
    nni = None

try:
    import wandb
except ModuleNotFoundError:
    class _NoOpWandb:
        @staticmethod
        def init(*args, **kwargs):
            print("[wandb] not installed; logging disabled.")
            return None

        @staticmethod
        def finish():
            pass

        @staticmethod
        def log(*args, **kwargs):
            pass

    wandb = _NoOpWandb()


parser = argparse.ArgumentParser(description="FedAPQ: federated learning with dynamic client availability")
parser.add_argument("--dataset", default="Office-Caltech", type=str, help="Mnist, Cifar10, Digits, Office-Caltech")
parser.add_argument("--custom_data_path", default="./data/office_caltech_10/Amazon/", type=str, help="custom data directory")
parser.add_argument("--batch_size", default=128, type=int)
parser.add_argument("--lr", default=0.01, type=float)
parser.add_argument("--weight_decay", default=1e-5, type=float)
parser.add_argument("--optimizer", default="sgd", type=str)
parser.add_argument("--val_ratio", default=0.2, type=float)
parser.add_argument("--model", default="ResNet10", type=str, help="SimpleCNN, MyCNN, ResNet10")
parser.add_argument("--num_clients", default=10, type=int, help="number of clients")
parser.add_argument("--num_classes", default=10, type=int, help="number of classes")
parser.add_argument("--num_domains", default=4, type=int, help="number of domains")
parser.add_argument("--mu", default=0.01, type=float)  # Fedprox补充参数
''' Non-IID setting  '''
parser.add_argument("--skew_type", default="label", type=str, help="label, feature, quantity")
parser.add_argument("--alpha", default=100.0, type=float, help="concentration level of Dirichlet distribution")
''' DCP setting '''
parser.add_argument("--algorithm", default="fedavg", type=str)
parser.add_argument("--num_rounds", default=100, type=int, help="number of rounds")
parser.add_argument("--num_epochs", default=5, type=int, help="number of local epochs")
parser.add_argument("--incremental_type", default="client-incremental", type=str, help="client-incremental or class-incremental")
''' Dynamic setting '''
parser.add_argument("--dynamic_type", default="static", type=str, help="static, incremental-arrival/departure, round-robin, random, markov, real-trace")
parser.add_argument("--round_start", default=50, type=int, help="round to start incremental arrival/departure")
parser.add_argument("--initial_clients", default=5, type=int, help="initial number of clients for incremental arrival")
parser.add_argument("--interval", default=10, type=int, help="interval for client dynamics")
parser.add_argument("--clients_per_interval", default=1, type=int, help="number of clients to add/remove per interval in incremental arrival/departure")
parser.add_argument("--overlap_clients", default=1, type=int, help="number of overlapping clients in each round for round-robin")
parser.add_argument("--deadline_percentile", default=0.8, type=float, help="percentile of client deadlines to set as aggregation deadline (e.g., 0.8 for 80%%)")
parser.add_argument("--k", default=1, type=float, help="number of standard deviations to use for setting the aggregation deadline")
parser.add_argument("--kpfl", action="store_true", help="Enable knowledge pool module for federated learning")
''' Client selection setting '''
parser.add_argument("--selection_strategy", default="full", type=str, help="full, random-k, mpas, aoi-k, loss-k (alias oort-k), markov-k, deficit-k, deficit-queue, dpp (FedAPQ), fedapq-un, dpp-kvib, cs-ucb-q-kvib")
parser.add_argument("--selection_budget", default=0, type=int, help="maximum selected active clients per round; <=0 keeps all active clients")
''' FedAPQ: drift-plus-penalty selection + availability-projected target rates '''
parser.add_argument("--dpp_V", default=1.0, type=float, help="drift-plus-penalty utility weight V; 0 = pure deficit-queue (MaxWeight)")
parser.add_argument("--rho_projection", default="none", type=str, help="target-rate feasibility projection: 'none' (data-proportional as-is) or 'avail' (project onto availability caps beta*pi_hat)")
parser.add_argument("--rho_beta", default=0.9, type=float, help="availability cap multiplier: rho_i <= rho_beta * pi_hat_i")
parser.add_argument("--rho_slack", default=0.05, type=float, help="budget slack delta: sum(rho) <= K*(1-delta); protocol-v2 formal value 0.05")
parser.add_argument("--rho_warmup", default=40, type=int, help="round W at which targets are projected (estimator warm-up); protocol-v2 formal value 40")
parser.add_argument("--rho_refresh", default=1, type=int, help="online mode only: refresh the projected rho* every T rounds")
parser.add_argument("--rho_refresh_mode", default="freeze", type=str, help="'freeze' (default): project targets once at round W and hold, matching the fixed-target theorems; 'online': periodic refresh (extension experiment)")
parser.add_argument("--rho_lcb_z", default=0.0, type=float, help="z-score for the availability lower confidence bound; 0 = posterior mean")
parser.add_argument("--rho_redistribute", default=0, type=int, help="water-fill capped-off target mass to other clients (1) or cap only (0, default; P1 showed redistribution shifts budget to stable clients and hurts tail accuracy)")
parser.add_argument("--rho_subset_cert", default=0, type=int, help="apply certificate-guided prefix-family subset caps on top of the marginal availability caps (revision Algorithm-2 candidate; Level-III mitigation)")
parser.add_argument("--rho_freeze_queue", default="keep", type=str, help="deficit/virtual-queue handling at the freeze round W: 'keep' (default), 'reset' (zero the queues), 'recompute' (replay warm-up selections against the frozen rho*); online refresh mode requires 'keep'")
parser.add_argument("--rho_estimator", default="markov-expanding", type=str, help="availability source for the projection caps: 'markov-expanding' (default; formal frozen path, bitwise unchanged), 'ewma-occupancy' (FedAPQ-Track forgetting-aware candidate), 'window-occupancy' (diagnostic only)")
parser.add_argument("--rho_effective_window", default=40, type=int, help="effective window L for ewma-occupancy (alpha=2/(L+1); Track locked candidate L=40) or the window for window-occupancy")
parser.add_argument("--rho_ewma_alpha", default=0.0, type=float, help="explicit EWMA alpha override; 0 (default) derives alpha from --rho_effective_window")
''' MPAS-RW selection-layer hyperparameters (used by mpas and the *-k ablations) '''
parser.add_argument("--lambda_u", default=1.0, type=float, help="MPAS-RW weight on data-utility term")
parser.add_argument("--lambda_d", default=0.5, type=float, help="MPAS-RW weight on long-term participation-deficit term")
parser.add_argument("--lambda_a", default=0.5, type=float, help="MPAS-RW weight on information-age enhancement")
parser.add_argument("--lambda_m", default=1.0, type=float, help="MPAS-RW weight on Markov opportunity-loss-risk enhancement")
parser.add_argument("--markov_risk_mode", default="inverse", type=str, help="markov risk term: 'inverse' = 1/p01 (scheme B, default), 'ratio' = p10/p01 (ablation), 'rh' = R_i(H) expected offline rounds (Markov-best)")
parser.add_argument("--markov_oracle", action="store_true", help="use ground-truth per-client transition probs instead of online estimation (oracle / Markov-best)")
parser.add_argument("--markov_horizon", default=0, type=int, help="horizon H for the R_i(H) feature; 0 = use num_rounds")
parser.add_argument("--beta_smooth", default=1.0, type=float, help="Beta/Laplace smoothing for Markov transition estimation")
parser.add_argument("--score_eps", default=1e-3, type=float, help="numerical epsilon for MPAS-RW scoring")
parser.add_argument("--a_max", default=10.0, type=float, help="information-age truncation cap")
parser.add_argument("--d_max", default=10.0, type=float, help="participation-deficit truncation cap (used when --deficit_norm trunc)")
parser.add_argument("--deficit_norm", default="trunc", type=str, help="deficit normalization: 'trunc' = min(d,d_max)/d_max (default), 'rank' = rank-normalized within active set (same scale as utility)")
parser.add_argument("--gamma", default=0.1, type=float, help="EMA smoothing for historical selection rate")
''' Markov dynamic participation setting '''
parser.add_argument("--markov_active_stay_prob", default=0.8, type=float, help="P(active -> active) for markov dynamic participation")
parser.add_argument("--markov_inactive_stay_prob", default=0.8, type=float, help="P(inactive -> inactive) for markov dynamic participation")
parser.add_argument("--markov_common_shock", default=0, type=int, help="Level-III scenario: gate a group of clients with a shared sticky on/off chain so marginal caps hold but the group's joint supply collapses")
parser.add_argument("--shock_group_frac", default=0.2, type=float, help="fraction of clients in the common-shock group")
parser.add_argument("--shock_group_assignment", default="size-top", type=str, help="'size-top' (largest-data clients form the shocked group; adversarial) or 'mod' (first shock_group_frac*N client ids)")
parser.add_argument("--shock_gate_active_stay", default=0.9, type=float, help="P(gate stays on); default 0.9 -> stationary 0.5, mean off-dwell 10 rounds")
parser.add_argument("--shock_gate_inactive_stay", default=0.9, type=float, help="P(gate stays off)")
parser.add_argument("--participation_hetero", action="store_true", help="use fixed heterogeneous Markov participation clusters")
parser.add_argument("--markov_ensure_active", action="store_true", help="legacy patch: force >=1 active client per round (perturbs the chain law; off in protocol v2)")
parser.add_argument("--cluster_assignment", default="mod", type=str, help="hetero Markov cluster assignment: 'mod' (client_id %% 3) or 'size-adversarial' (largest-data clients -> Intermittent; pre-registered stress scenario)")
''' Protocol-v2 training fairness '''
parser.add_argument("--aggregation_weighting", default="data", type=str, help="'data': n_i-weighted FedAvg (pairs with uniform sampling); 'uniform': equal weights over selected (pairs with data-proportional selection targets; protocol-v2 formal runs)")
parser.add_argument("--local_steps", default=0, type=int, help="if >0, each selected client trains exactly this many optimizer steps (cycling its loader) for equal per-client compute; 0 = num_epochs epochs (legacy)")
parser.add_argument("--mifa_conflict_probe", default=0, type=int, help="read-only weighted-MIFA stale/fresh direction diagnostics; 1 records counterfactual conflict metrics without changing aggregation")
parser.add_argument("--mifa_layerwise_conflict_probe", default=0, type=int, help="read-only D0 probe: decompose stale/fresh conflict and counterfactual correction across backbone, representation, and final linear head")
parser.add_argument("--mifa_temporal_reference_probe", default=0, type=int, help="read-only D1 probe: measure within-round fresh coherence and cross-round reference/subspace geometry")
parser.add_argument("--mifa_cache_reliability_probe", default=0, type=int, help="read-only M1 probe: compare each refreshed client's old cache with its newly uploaded pseudo-update as a function of pre-refresh cache age")
parser.add_argument("--mifa_conflict_correction", default=0, type=int, help="CCA: correct stale-cache components opposed to the current data-weighted fresh direction")
parser.add_argument("--cca_mode", default="hard", choices=("hard", "scale-normalized", "subspace-normalized"), help="CCA correction mode: legacy hard projection, parameter-free scale-normalized correction, or a ten-round history-subspace denoised scale-normalized correction")
parser.add_argument("--mifa_geometry_probe", default=0, type=int, help="read-only S1 probe: compare the selected K cached updates with a facility-location oracle inside the selector's original top-2K pool")
parser.add_argument("--mifa_ht_innovation", default=0, type=int, help="apply Horvitz-Thompson correction to fresh-minus-cache MIFA innovations using selector-provided positive inclusion probabilities")
''' External baselines (G0.6) '''
parser.add_argument("--f3ast_beta", default=0.05, type=float, help="F3AST participation-rate EMA step size beta")
parser.add_argument("--f3ast_correlated", action="store_true", help="F3AST: use the positively-correlated availability objective H(r)=sum p_k/r_k")
parser.add_argument("--csucbq_eta", default=1.0, type=float, help="CS-UCB-Q: weight of the UCB utility term against the virtual fairness queue")
parser.add_argument("--csucbq_loss_cap", default=3.0, type=float, help="CS-UCB-Q: loss truncation L so reward = min(loss, L)/L is in [0,1]")
''' Real trace dynamic participation setting '''
parser.add_argument("--real_trace_path", default="./FLASH-main/data/state_traces.json", type=str, help="path to FLASH state_traces.json")
parser.add_argument("--real_trace_fit_policy", default="sample-truncate", type=str, help="how to fit FLASH traces to num_clients and num_rounds")
parser.add_argument("--real_trace_round_seconds", default=3600.0, type=float, help="seconds of FLASH trace time represented by one FL round")
parser.add_argument("--real_trace_min_available_seconds", default=1.0, type=float, help="minimum ready seconds within a round window for a client to be active")
parser.add_argument("--real_trace_start_offset_seconds", default=0.0, type=float, help="skip this many seconds at the start of each device trace before mapping rounds (multi-window robustness runs)")
''' System setting '''
parser.add_argument("--figure_path", default="./figures/", type=str)
parser.add_argument("--log_dir", default="./log/runs/", type=str)
parser.add_argument("--augmentation", default=1, type=int, help="data augmentation or not")
parser.add_argument("--load_data_to_memory", default=1, type=int, help="load data to memory or not")
parser.add_argument("--cuda", default="cuda:0", type=str)
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--nni", action="store_true", help="use nni or not")
parser.add_argument("--sim", action="store_true", help="use simulation or not")
parser.add_argument("--run_tag", default="", type=str, help="optional tag appended to the per-round CSV filename to keep variants (e.g. lambda sweeps) from overwriting each other")
args = parser.parse_args()

os.makedirs(args.figure_path, exist_ok=True)


def _client_ids_to_list(client_ids):
    return [int(cid) for cid in np.asarray(client_ids, dtype=int).tolist()]


def main(args):
    start_time = time.time()
    seed_everything(seed=args.seed)
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    print(f"Using device: `{device}`, seed: `{args.seed}`")

    ''' Wandb for training logging '''
    group_id = "{ds}({algo}{lty}, {md}{kpfl})-{dynamic}, {skew}, nc={nc}-a={sa}".format(ds=args.dataset, algo=args.algorithm, lty=" (lty, {k})".format(k=args.k) if args.sim else "", md=args.model, kpfl=" (KPFL)" if args.kpfl else "", dynamic=args.dynamic_type, skew=args.skew_type, nc=args.num_clients, sa=args.alpha,)
    run = wandb.init(
        project="({ds}) FL ({skew}, a={al})".format(ds=args.dataset, skew=args.skew_type, al=args.alpha),
        name="{ds}({algo}{lty}, {md}{kpfl})-(DCP-{dynamic}, N.-{skew}) num_clients={nc}-alpha={sa}-seed={sd}, {time}"
            .format(ds=args.dataset, algo=args.algorithm, lty=" (lty, {k})".format(k=args.k) if args.sim else "", md=args.model, kpfl=" (KPFL)" if args.kpfl else "", dynamic=args.dynamic_type, skew=args.skew_type, nc=args.num_clients, sa=args.alpha, sd=args.seed, time=datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")),
        config=args,
        group=group_id,
        mode="disabled"
    )

    ''' Load data '''
    '''
    datasets = ["MNIST", "USPS", "SVHN", "SYN"]
        client_datasets = {
            0: {
                "MNIST": [...],
                "USPS": [...],
            },
            1: {
                "MNIST": [...],
                "USPS": [...],
            },
            ...
        }
        testsets = {
            "MNIST": [...],
            "USPS": [...],
        }
    '''
    client_datasets, testsets = DataModel().load_noniid_partition(dataset=args.dataset, args=args)

    ''' Hyperparameters & AutoML '''
    with open('./configs/hyper_config.json', 'r') as f:
        params_config = json.load(f)

    dataset_config_key = args.dataset.lower()
    try:
        params = params_config[dataset_config_key][args.algorithm]
    except KeyError:
        params = {}
        print(Fore.RED + "No hyperparameters for the algorithm `{}` of dataset `{}`".format(args.algorithm, args.dataset) + Style.RESET_ALL)

    if args.kpfl:
        try:
            params = params_config[dataset_config_key][f"{args.algorithm}+kpfl"][args.dynamic_type]
        except KeyError:
            ''' Use default params if no specific dpfl params found '''
            params = params | params_config["Default"]
    if "online_rate" in params and "offline_rate" in params:
        print("Online rate, Offline rate (e):", params["online_rate"], params["offline_rate"])

    if args.nni:
        if nni is None:
            raise ModuleNotFoundError("`nni` is required when `--nni` is enabled.")
        optimized_params = nni.get_next_parameter()
        if args.kpfl:
            params.update(optimized_params)
            print("Optimized parameters (age_decay):", params)
        else:
            params.update(optimized_params)
    print("Optimized parameters:", params, "\n")


    ''' Reset seed '''
    seed_everything(seed=args.seed)

    ''' Create FL Strategy instance '''
    strategy_class = load_strategy(strategy_name=args.algorithm, args=args)
    strategy = strategy_class(device=device, args=args, params=params)

    ''' Create ClientSelector instance '''
    selector = build_selector(args)

    ''' Create ClientScheduler instance '''
    # Attach raw client data sizes for size-adversarial cluster assignment (R'2 stress).
    try:
        args._client_raw_sizes = [
            sum(len(ds) for ds in client_datasets[c].values()) for c in range(args.num_clients)
        ]
    except (KeyError, AttributeError, TypeError):
        args._client_raw_sizes = None
    dp_class = load_dpmodel(dp_type=args.dynamic_type, args=args)
    dpModel = dp_class(args=args)
    # print(dynamic_scheduler.client_state)

    ''' Inject ground-truth Markov params into the selector (oracle / Markov-best) '''
    if getattr(args, "markov_oracle", False) and hasattr(dpModel, "true_p01") and hasattr(selector, "set_true_markov_params"):
        selector.set_true_markov_params(dpModel.true_p01, dpModel.true_p10)
        print("[Selector] injected oracle Markov params (true p01/p10).")

    ''' Simulus for virtual clock simulation '''
    if args.sim:
        import simulus
        sim = simulus.simulator()
    else:
        sim = None

    ''' Create FL Server instance '''
    server = FLserver(clients=[], testset=testsets, strategy=strategy, device=device, params=params, args=args, sim=sim)

    ''' Create FL Clients instance'''
    for i in range(args.num_clients):
        client = FLclient(
                    cid=i, 
                    dataset=client_datasets[i], 
                    strategy=strategy, 
                    device=device,
                    args=args,
                    sim=sim,
                )
        server.add_client(client)

    ''' Initialization of server and clients '''
    server.initialization()

    ''' Provide per-client local sample counts for the participation-deficit term '''
    try:
        client_sizes = [len(c.trainLoader.dataset) for c in server.client_list]
        if all(s is not None for s in client_sizes):
            selector.set_client_data_sizes(client_sizes)
    except (AttributeError, TypeError):
        pass

    budget_log = []
    sel_counts = np.zeros(args.num_clients, dtype=float)   # cumulative #times each client selected
    prev_rho_star = None   # previous round's target, for the target_delta_l1 log column
    # Heterogeneous-participation cluster labels (markov + --participation_hetero); None otherwise
    cluster_of = getattr(dpModel, "cluster_of", None)

    ''' Start training '''
    for i in (range(1, args.num_rounds+1)):
        print("\n----------- Round {}/{} -----------".format(i, args.num_rounds))
        round_t0 = time.time()

        # Updates the server's and client's data if is under class-incremental learning
        if args.incremental_type == "class-incremental" and (i-1) % 20 == 0 and i > 1:
            server.update_incremental_data(rounds=i)

        # ----- Update the clients for the current round based on dynamic type -----
        # 参与状态生成
        active_ids, inactive_ids = dpModel.update(round=i)
        active_ids = np.asarray(active_ids, dtype=int)
        inactive_ids = np.asarray(inactive_ids, dtype=int)
        # 选择层：先观测完整参与状态（更新马尔可夫转移计数），再做选择
        selector.observe(active_ids, inactive_ids, round=i)
        selected_ids = np.asarray(selector.select(active_ids, round=i), dtype=int)
        selected_set = set(_client_ids_to_list(selected_ids))
        active_set = set(_client_ids_to_list(active_ids))
        if not selected_set.issubset(active_set):
            raise ValueError("Selected clients must be a subset of true active clients.")

        selection_name = args.selection_strategy.lower()
        if selection_name in {"random-k", "random_k"} and args.selection_budget > 0:
            assert len(selected_ids) <= args.selection_budget, (
                "Budget violated: |S_t|={} > K={}".format(
                    len(selected_ids),
                    args.selection_budget,
                )
            )

        withheld_ids = np.setdiff1d(active_ids, selected_ids).astype(int)
        inactive_or_withheld_ids = np.concatenate((inactive_ids, withheld_ids)).astype(int)
        true_active_ids = _client_ids_to_list(active_ids)
        selected_id_list = _client_ids_to_list(selected_ids)
        withheld_active_ids = _client_ids_to_list(withheld_ids)
        true_inactive_ids = _client_ids_to_list(inactive_ids)

        print(
            "[Selection] strategy={}, available={}, selected={}, withheld={}, budget={}".format(
                args.selection_strategy,
                len(true_active_ids),
                len(selected_id_list),
                len(withheld_active_ids),
                args.selection_budget,
            )
        )
        # S1 instrumentation is evaluated before local training, using only
        # the selector ranking and MIFA caches that already exist at the
        # server.  It must not change the selected set, queues, aggregation or
        # RNG stream.  Fail loudly if enabled on an incompatible stack.
        if bool(int(getattr(args, "mifa_geometry_probe", 0))):
            pool_fn = getattr(selector, "ranked_candidate_pool", None)
            record_fn = getattr(server.strategy, "record_selection_geometry", None)
            if not callable(pool_fn) or not callable(record_fn):
                raise ValueError(
                    "mifa_geometry_probe requires a ranked stateful selector "
                    "and weighted-MIFA geometry instrumentation."
                )
            candidate_ids = _client_ids_to_list(pool_fn(multiplier=2))
            record_fn(
                active_ids=true_active_ids,
                selected_ids=selected_id_list,
                candidate_ids=candidate_ids,
                rounds=i,
            )
        # F3AST-style selectors supply unbiased aggregation weights (p_k / r_k)
        if hasattr(selector, "aggregation_weights"):
            strategy.external_agg_weights = selector.aggregation_weights(selected_id_list)
        # P1 K-Vib adaptation: record exact marginal inclusion probabilities
        # before local training.  weighted-MIFA consumes them only when the
        # explicit HT-innovation flag is enabled.
        inclusion_fn = getattr(selector, "inclusion_probabilities", None)
        if callable(inclusion_fn):
            set_probability_fn = getattr(
                server.strategy, "set_sampling_inclusion_probabilities", None
            )
            if not callable(set_probability_fn):
                raise ValueError(
                    "Probability-sampling selector requires a compatible "
                    "weighted-MIFA HT-innovation strategy."
                )
            set_probability_fn(inclusion_fn(selected_id_list), rounds=i)

        # 决定谁训练
        server.set_client_state(selected_id_list, _client_ids_to_list(inactive_or_withheld_ids))

        server.show_clients()
        # input("Next round (Press Enter to continue...)")
    
        server.train_clients(rounds=i)

        # Selection feedback.  Formal FedAPQ and CS-UCB-Q receive local loss.
        # The isolated FedAPQ-UN candidate receives the L2 norm of the already
        # uploaded client update; this is measured before aggregation and adds
        # no client computation or communication.
        losses = {
            int(c.cid): float(c.last_train_loss)
            for c in server.client_list
            if int(c.cid) in selected_set and c.last_train_loss is not None
        }
        update_norms = {}
        if getattr(selector, "feedback_kind", "loss") == "update_norm":
            update_norms = {
                int(c.cid): model_update_l2_norm(server.model, c.model)
                for c in server.client_list
                if int(c.cid) in selected_set
            }
            selector_feedback = update_norms
        else:
            selector_feedback = losses
        selector.update(selected_id_list, selector_feedback, round=i)

        # K-Vib's bandit feedback is the norm of the estimator summand.  For
        # the memory estimator used here that summand is the already-uploaded
        # fresh-minus-old-cache innovation.  No extra client computation or
        # communication is introduced.
        sampling_update_fn = getattr(selector, "update_sampling_feedback", None)
        if callable(sampling_update_fn):
            strategy_feedback_fn = getattr(server.strategy, "sampling_feedback", None)
            if not callable(strategy_feedback_fn):
                raise ValueError(
                    "K-Vib selector requires weighted-MIFA innovation feedback."
                )
            sampling_update_fn(
                selected_id_list,
                strategy_feedback_fn(selected_id_list),
                round=i,
            )

        server.aggregate_clients(rounds=i)

        ''' Evaluate '''
        server.evaluate(rounds=i, model=server.model)
        selector_age = getattr(selector, "age", None)
        mean_age = float(np.mean(selector_age)) if selector_age is not None else float("nan")
        max_age = float(np.max(selector_age)) if selector_age is not None else float("nan")
        class_acc = getattr(server, "last_class_acc", {})
        class_acc_values = [class_acc[c] for c in range(args.num_classes) if c in class_acc]
        worst_class_acc = float(min(class_acc_values)) if class_acc_values else float("nan")
        # §8.2 metrics: macro/balanced acc, bottom-3 class acc, class-acc std
        if class_acc_values:
            cav = np.asarray(class_acc_values, dtype=float)
            macro_acc = float(np.mean(cav))
            class_acc_std = float(np.std(cav))
            k3 = min(3, cav.size)
            bottom3_class_acc = float(np.mean(np.sort(cav)[:k3]))
        else:
            macro_acc = class_acc_std = bottom3_class_acc = float("nan")
        # §7 selection-rate fairness (Jain index / variance over cumulative selection rate)
        sel_counts[selected_id_list] += 1.0
        total_sel = float(sel_counts.sum())
        if total_sel > 0:
            sel_rate_jain = float((sel_counts.sum() ** 2) / (args.num_clients * np.sum(sel_counts ** 2)))
            sel_rate_var = float(np.var(sel_counts / i))
        else:
            sel_rate_jain = sel_rate_var = float("nan")
        log_row = {
            "round": i,
            "active_count": len(true_active_ids),
            "selected_count": len(selected_id_list),
            "withheld_active_count": len(withheld_active_ids),
            "inactive_count": len(true_inactive_ids),
            "budget_K": args.selection_budget,
            "mean_age": mean_age,
            "max_age": max_age,
            "true_active_ids": json.dumps(true_active_ids),
            "selected_ids": json.dumps(selected_id_list),
            "withheld_active_ids": json.dumps(withheld_active_ids),
            "true_inactive_ids": json.dumps(true_inactive_ids),
            "total_loss": getattr(server, "last_total_loss", float("nan")),
            "total_acc": getattr(server, "last_total_acc", float("nan")),
            "worst_class_acc": worst_class_acc,
            "macro_acc": macro_acc,
            "bottom3_class_acc": bottom3_class_acc,
            "class_acc_std": class_acc_std,
            "sel_rate_jain": sel_rate_jain,
            "sel_rate_var": sel_rate_var,
        }
        # Protocol v2 compute accounting: equal-compute claims need these columns.
        log_row["processed_examples"] = sum(
            int(getattr(c, "last_num_examples", 0) or 0)
            for c in server.client_list if int(c.cid) in selected_set
        )
        log_row["optimizer_steps"] = sum(
            int(getattr(c, "last_num_steps", 0) or 0)
            for c in server.client_list if int(c.cid) in selected_set
        )
        log_row["round_wall_seconds"] = round(time.time() - round_t0, 3)
        finite_update_norms = [
            value for value in update_norms.values() if np.isfinite(value)
        ]
        log_row["selector_feedback_kind"] = getattr(selector, "feedback_kind", "loss")
        log_row["update_norm_finite_count"] = len(finite_update_norms)
        log_row["update_norm_mean"] = (
            float(np.mean(finite_update_norms)) if finite_update_norms else float("nan")
        )
        log_row["update_norm_max"] = (
            float(np.max(finite_update_norms)) if finite_update_norms else float("nan")
        )
        # FedAPQ diagnostics: deficit-queue backlog + effective target rates + availability estimates
        selector_Q = getattr(selector, "Q", None)
        log_row["max_Q"] = float(np.max(selector_Q)) if selector_Q is not None else float("nan")
        log_row["mean_Q"] = float(np.mean(selector_Q)) if selector_Q is not None else float("nan")
        rho_star = getattr(selector, "rho_star", None)
        log_row["rho_star"] = json.dumps(np.round(rho_star, 4).tolist()) if rho_star is not None else ""
        estimator = getattr(selector, "estimator", None)
        log_row["pi_hat"] = (
            json.dumps(np.round(estimator.pi_hat_all(), 4).tolist()) if estimator is not None else ""
        )
        # Phase-A (FedAPQ-Track) reproducibility columns: the availability
        # estimate actually feeding the projection caps, plus per-round target
        # accounting (plan §8 logging requirements).
        log_row["rho_estimator"] = getattr(selector, "rho_estimator", "")
        pi_proj_fn = getattr(selector, "_pi_hat_for_projection", None)
        log_row["pi_proj"] = (
            json.dumps(np.round(pi_proj_fn(), 4).tolist()) if callable(pi_proj_fn) else ""
        )
        rho_data = getattr(selector, "rho_data", None)
        if rho_star is not None and rho_data is not None and float(np.sum(rho_data)) > 0:
            log_row["target_retention"] = float(np.sum(rho_star) / np.sum(rho_data))
        else:
            log_row["target_retention"] = float("nan")
        if rho_star is not None and prev_rho_star is not None:
            log_row["target_delta_l1"] = float(np.abs(np.asarray(rho_star) - prev_rho_star).sum())
        else:
            log_row["target_delta_l1"] = float("nan")
        prev_rho_star = None if rho_star is None else np.asarray(rho_star, dtype=float).copy()
        selector_diag_fn = getattr(selector, "round_diagnostics", None)
        if callable(selector_diag_fn):
            for key, value in selector_diag_fn().items():
                if key in log_row:
                    raise ValueError("Selector diagnostic collides with log column: {}".format(key))
                log_row[str(key)] = value
        # Optional strategy-specific diagnostics.  The weighted-MIFA accuracy
        # validation uses this hook for cache coverage, age and update norms;
        # strategies without the hook retain bitwise-identical training.
        strategy_diag_fn = getattr(server.strategy, "round_diagnostics", None)
        if callable(strategy_diag_fn):
            for key, value in strategy_diag_fn().items():
                if key in log_row:
                    raise ValueError("Strategy diagnostic collides with log column: {}".format(key))
                log_row[str(key)] = value
        # Per-cluster breakdown (Stable/Intermittent/Sporadic under --participation_hetero)
        if cluster_of is not None:
            active_mask = np.zeros(args.num_clients, dtype=bool)
            active_mask[true_active_ids] = True
            selected_mask = np.zeros(args.num_clients, dtype=bool)
            selected_mask[selected_id_list] = True
            for k in range(int(cluster_of.max()) + 1):
                members = np.flatnonzero(cluster_of == k)
                log_row["cluster{}_sel_rate".format(k)] = float(np.mean(sel_counts[members]) / i)
                log_row["cluster{}_active_count".format(k)] = int(active_mask[members].sum())
                log_row["cluster{}_selected_count".format(k)] = int(selected_mask[members].sum())
        for c in range(args.num_classes):
            log_row["class_{}_acc".format(c)] = class_acc.get(c, float("nan"))
        budget_log.append(log_row)

    if budget_log:
        csv_dir = os.path.join(".", "log", "csv")
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(
            csv_dir,
            budget_csv_name(
                args.algorithm,
                args.selection_strategy,
                args.run_tag,
                args.dataset,
                args.model,
                args.selection_budget,
                args.dynamic_type,
                args.seed,
            ),
        )
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(budget_log[0].keys()))
            writer.writeheader()
            writer.writerows(budget_log)
        print(f"[Budget log] saved to {csv_path}")
    else:
        print("[Budget log] empty, no csv written.")

    if args.sim:
        print("\nTotal virtual time: {:.4f}s".format(sim.now))

    wandb.finish()
    print("Total time: {:.4f}s".format(time.time()-start_time))
    print("\n----------- Training complete! 🎉 -----------")


if __name__ == "__main__":
    main(args)
