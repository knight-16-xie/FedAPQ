# Availability-Calibrated Participation Commitments in Federated Learning (FedAPQ)

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-31014/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Venue](https://img.shields.io/badge/Target-IEEE%20TMC-00629B.svg)

## Overview

Cross-device federated learning (FL) trains a shared global model on decentralized device data under strict per-round selection budgets. However, because mobile devices participate only intermittently and often exhibit correlated availability, externally specified participation commitments (e.g., data-proportional targets) frequently exceed sustainable service capacity, causing virtual deficit queues to diverge.

We propose **FedAPQ** (*federated learning with availability-calibrated participation queueing*), an online two-layer framework that decouples upstream commitment calibration from downstream queue-based client scheduling—without requiring prior knowledge of availability distributions or extra selection-specific client queries.

### FedAPQ Framework

<p align="center">
  <img src="assets/fig1_architecture_final_new.png" alt="FedAPQ Architecture" width="100%"/>
</p>
assets/fig1_architecture_final_new.png

Key components:

- **Online Availability Calibration ($t \le W$)**: Estimates per-client marginal availability $\hat\rho_i(W)$ from observed active sets with $\mathrm{Beta}(1,1)$ smoothing, truncates nominal targets at $\beta\hat\rho_i(W)$ **without redistribution**, and applies aggregate budget scaling $\sum_i \hat\pi_i \le K(1-\delta)$ before freezing commitments at round $W$.
- **Queue-Based Scheduling ($t \ge 1$)**: Tracks virtual participation-deficit queues $Q_i(t)$ coupled with a bounded median-imputed historical-loss rank proxy $\hat u_i(t) \in [0,1)$ using $O(N)$ server state.
- **Capacity & Stability Diagnostics**: Includes exact polymatroid capacity screening, closed-loop equal-commitment uniform-scaling controls, and $10^4$-round long-horizon overload simulations.

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/knight-16-xie/FedAPQ.git
   cd FedAPQ
   ```

2. Create a conda environment and install PyTorch:
   ```bash
   conda create -n fedapq python=3.10.14
   conda activate fedapq

   # Install PyTorch (adjust CUDA version if needed)
   conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=12.1 numpy==1.26.4 -c pytorch -c nvidia
   ```

3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Datasets & Availability Traces

- **CIFAR-10 / CIFAR-100**: Automatically downloaded to `./data/` on first run via `torchvision`.
- **FLASH Smartphone Traces**: Place the preprocessed FLASH trace file at `./FLASH-main/data/state_traces.json` (or specify `--real_trace_path <path>`).

---

## Quick Start

### 1. Train FedAPQ on CIFAR-10 (Heterogeneous Markov Availability, $N=100, K=10, T=200$)

```bash
python main.py \
  --dataset Cifar10 --model SimpleCNN --algorithm fedavg \
  --num_clients 100 --num_rounds 200 --local_steps 8 --batch_size 64 \
  --alpha 0.1 --aggregation_weighting uniform \
  --dynamic_type markov --participation_hetero \
  --selection_strategy dpp --selection_budget 10 --dpp_V 0.1 \
  --rho_projection avail --rho_beta 0.9 --rho_slack 0.05 --rho_warmup 40 \
  --seed 42
```

### 2. Train FedAPQ on FLASH Smartphone Traces ($N=100, K=6, T=200$)

```bash
python main.py \
  --dataset Cifar10 --model SimpleCNN --algorithm fedavg \
  --num_clients 100 --num_rounds 200 --local_steps 8 --batch_size 64 \
  --alpha 0.1 --aggregation_weighting uniform \
  --dynamic_type real-trace \
  --selection_strategy dpp --selection_budget 6 --dpp_V 0.1 \
  --rho_projection avail --rho_beta 0.9 --rho_slack 0.05 --rho_warmup 40 \
  --seed 42
```

### 3. Reproduce Simulations & Publication Figures

```bash
# Replay 10^4-round scheduling-only stability simulations
python reproduce/replay_queue_sim.py

# Regenerate all publication figures (PDF / SVG / 600-DPI PNG)
python reproduce/generate_stage2_figures.py
```

---

## Key Arguments

| Argument | Description | Default / Options |
| --- | --- | --- |
| `--dataset` | Training dataset | `Cifar10`, `Cifar100`, `MNIST`, `Office-Caltech` |
| `--model` | Backbone architecture | `SimpleCNN`, `ResNet10` |
| `--algorithm` | Server aggregation strategy | `fedavg`, `mifa`, `fedprox`, `scaffold`, etc. |
| `--dynamic_type` | Client availability model | `markov`, `real-trace`, `static`, `random`, `round-robin` |
| `--participation_hetero` | Enable 3-cluster heterogeneous Markov availability | flag (`Stable`, `Intermittent`, `Sporadic`) |
| `--selection_strategy` | Client selection policy | `dpp` (FedAPQ), `deficit-queue`, `cs-ucb-q-kvib`, `f3ast`, `loss-k`, `aoi-k`, `random-k` |
| `--selection_budget` | Per-round selection budget $K$ | `int` (e.g., `10` for CIFAR, `6` for FLASH) |
| `--dpp_V` | Drift-plus-penalty utility weight $V$ | `0.1` (`0` = pure `Deficit-Queue`) |
| `--rho_projection` | Target calibration mode | `none`, `avail` (FedAPQ marginal + budget calibration) |
| `--rho_beta` | Marginal availability cap factor $\beta$ | `0.9` |
| `--rho_slack` | Aggregate budget slack $\delta$ | `0.05` |
| `--rho_warmup` | Calibration & freeze round $W$ | `40` |
| `--rho_redistribute` | Water-fill pruned mass (`1`) or cap-only (`0`) | `0` (no redistribution) |

---

## Repository Structure

```text
FedAPQ/
├── main.py                              # Main FL training & client-selection entrypoint
├── server.py                            # Server orchestration and aggregation dispatch
├── client.py                            # Client local training loop
├── run_baseline_reproduce.py            # Configurable multi-seed experiment runner
├── run_batch1_rc1.py / run_batch1_rc5.py# Confirmatory & held-out batch runners
├── assets/                              # README architecture diagram
├── configs/                             # Hyperparameter & search space configs
├── dpmodels/                            # Dynamic availability models (Markov, FLASH real-trace, etc.)
├── models/                              # Model architectures (SimpleCNN, ResNet10, etc.)
├── selection/                           # FedAPQ calibration + queue selectors & unit tests
├── strategies/                          # Aggregation rules (FedAvg, MIFA, etc.) & unit tests
├── utils/                               # Dataset loaders, CSV naming, and helpers
├── scripts/                             # Standalone queue simulator & statistical analysis scripts
├── reproduce/                           # Paper figure & control-experiment reproduction
│   ├── generate_stage2_figures.py       # Generates publication figures from summary CSVs
│   ├── run_equal_commitment_control.py  # Closed-loop equal-commitment uniform-scaling control
│   ├── replay_queue_sim.py              # Replays 10^4-round queue stability simulations
│   └── data/                            # Audited summary CSVs & simulation archive
└── paper/                               # IEEE TMC LaTeX & TikZ vector figure sources
```

---

## Acknowledgment

The federated training scaffold (`main.py`, `dpmodels/`, `models/`, `strategies/`, `utils/`) is adapted from [NYCU-PAIR-Labs/DPFL](https://github.com/NYCU-PAIR-Labs/DPFL).
