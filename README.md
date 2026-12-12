# FedAPQ

**Availability-Calibrated Participation Commitments in Federated Learning**

[Paper](paper/manuscript.md) · [Client selection](fedapq/selection/selector.py) · [Reproduction guide](reproduce/README.md) · [Results](reproduce/results/) · [Tests](tests/)

FedAPQ calibrates long-term participation targets for intermittently available clients in cross-device federated learning. The server estimates each client's availability from routine check-ins, caps the requested rates, and scales their sum to the selection budget. After warm-up, a virtual queue prioritizes clients with outstanding participation deficits.

![FedAPQ estimates availability, calibrates commitments and schedules clients using deficit queues.](paper/figures/fig1_architecture.png)

The calibration step also works with other queue-based selectors. Correlated outages can still make a group of targets infeasible. The [capacity analysis](paper/manuscript.md#5-theoretical-analysis) and [simulation results](reproduce/results/stability_summary.csv) examine this limitation.

## Quick start

Use Python 3.10 or newer. Run all commands from the repository root.

```bash
git clone https://github.com/knight-16-xie/FedAPQ.git
cd FedAPQ
python -m pip install -r requirements.txt
python -m reproduce.generate_figures
```

The last command regenerates Figures 2, 3 and S6 from the included results. It runs on CPU without training a model or downloading a dataset. For a new 10,000-round scheduling simulation, run `python -m reproduce.run_stability`.

## Train on CIFAR-10

This example uses 100 clients, a selection budget of 10 and three Markov availability classes. Torchvision downloads CIFAR-10 on first use. The training code writes per-round metrics to `log/csv/`.

```bash
python main.py \
  --dataset Cifar10 --model SimpleCNN --algorithm fedavg \
  --num_clients 100 --num_rounds 200 --batch_size 64 --local_steps 8 \
  --alpha 0.1 --augmentation 0 --aggregation_weighting uniform \
  --dynamic_type markov --participation_hetero \
  --selection_strategy dpp --selection_budget 10 --dpp_V 0.1 \
  --rho_projection avail --rho_beta 0.9 --rho_slack 0.05 \
  --rho_warmup 40 --rho_refresh_mode freeze --rho_redistribute 0 \
  --run_tag rp_v01 --seed 42
```

For trace-driven experiments, see the [FLASH configuration](reproduce/README.md#flash-smartphone-traces). Use `python main.py --help` for the complete argument list.

| Parameter | Paper setting | Role |
| --- | --- | --- |
| `--selection_budget` | 10 for CIFAR, 6 for FLASH | Maximum clients per round |
| `--rho_warmup` | 40 | Round at which commitments are frozen |
| `--rho_beta` | 0.9 | Multiplier on estimated availability |
| `--rho_slack` | 0.05 | Fraction of the aggregate budget reserved |
| `--rho_redistribute` | 0 | Leave truncated mass unassigned |
| `--dpp_V` | 0.1 for training, 0 for queue replay | Weight on the historical-loss utility score |

## Repository guide

| Directory | Contents |
| --- | --- |
| [`fedapq/`](fedapq/) | Client and server logic, availability models, selectors, aggregation strategies and neural networks |
| [`configs/`](configs/) | Training hyperparameters and search spaces |
| [`reproduce/`](reproduce/) | Training protocols, simulations, statistical analyses and numerical results |
| [`paper/`](paper/) | [English manuscript](paper/manuscript.md), [LaTeX sources](paper/latex/) and [figures](paper/figures/) |
| [`tests/`](tests/) | Selection, calibration, aggregation and reproducibility tests |

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

## Acknowledgments

The training framework builds on [DPFL](https://github.com/NYCU-PAIR-Labs/DPFL). The trace-driven experiments use [FLASH](https://github.com/PKU-Chengxu/FLASH) smartphone availability traces.
