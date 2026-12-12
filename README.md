# FedAPQ — Availability-Calibrated Participation Commitments in Federated Learning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![CIFAR and FLASH data](https://img.shields.io/badge/Data-CIFAR%20%2B%20FLASH-087F72)](#datasets)

[**Paper**](paper/manuscript.md) · [Quick start](#quick-start) · [Datasets](#datasets) · [Training](#training) · [Results](reproduce/README.md#results-by-experiment) · [Repository guide](#repository-guide)

## Overview

In cross-device federated learning, a client may be scheduled to participate more often than it comes online. Its participation deficit then grows even if the server selects it at every opportunity.

**FedAPQ** estimates how often each client is available from routine check-ins. It caps each participation target at a fraction of that estimate, then scales the targets to fit the server's selection budget. A deficit queue tracks how far each client falls behind its target and helps the server prioritize available clients.

### How FedAPQ works

![FedAPQ estimates client availability during warm-up, freezes calibrated targets and schedules available clients using deficits and utility.](paper/figures/fig1_architecture.png)

*Figure 1. The server learns availability during warm-up and freezes commitments after 40 rounds in the main experiments.*

Several clients can still compete for the same limited set of rounds when their outages coincide. The [capacity analysis](paper/manuscript.md#5-theoretical-analysis) and [stability experiments](reproduce/results/stability_summary.csv) examine this limit.

## Quick start

Use Python 3.10 or newer. After cloning, run all commands from the repository root.

```bash
git clone https://github.com/knight-16-xie/FedAPQ.git
cd FedAPQ
python -m pip install -r requirements.txt
python -m reproduce.generate_figures
```

The last command rebuilds **Figures 2, 3 and S6** in [`paper/figures/`](paper/figures/) from the [included results](reproduce/results/). It runs on CPU and needs no external datasets or training logs.

| To reproduce | What you need |
| --- | --- |
| 10,000-round queue stability experiment | Run `python -m reproduce.run_stability` with the built-in availability simulator. |
| CIFAR training under Markov availability | Choose [CIFAR-10 or CIFAR-100](#cifar-images). Torchvision downloads the images on first use. |
| Training with real device availability | Use CIFAR-10 and download the [FLASH traces](#flash-smartphone-traces). |
| Per-seed comparisons and trace replays | Follow the [reproduction guide](reproduce/README.md#multi-seed-runs-and-log-analysis) for the required training logs. |

> **Using PowerShell?** Replace each trailing `\` in the Bash commands with a backtick and use `curl.exe` for the FLASH download.

## Datasets

CIFAR supplies the images and class labels. FLASH supplies a timeline of when each phone can participate. The [Markov model](fedapq/dpmodels/markov.py) generates synthetic availability without a trace file.

| Data | Official source | Download | Used in |
| --- | --- | --- | --- |
| CIFAR-10 | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) | [Python archive](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) | SimpleCNN with Markov or FLASH availability |
| CIFAR-100 | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) | [Python archive](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) | ResNet-10 with Markov availability |
| FLASH | [PKU-Chengxu/FLASH](https://github.com/PKU-Chengxu/FLASH) | [`state_traces.json`](https://raw.githubusercontent.com/PKU-Chengxu/FLASH/55cbede0131877b583ed55333e980985a1925afd/data/state_traces.json) | Device availability for CIFAR-10 training and scheduling replays |

The [results directory](reproduce/results/) includes per-seed measurements, summary tables and queue trajectories. Raw datasets and training logs stay local.

### CIFAR images

Each dataset contains 50,000 training images and 10,000 test images, all 32 × 32 RGB. The [data loader](fedapq/utils/data_model.py) uses Torchvision to download and extract the selected dataset under `data/`. For offline use, download the **Python archive** above on a connected machine and extract it into `data/`. Keep the original folder names.

### FLASH smartphone traces

Download only [the trace file](https://github.com/PKU-Chengxu/FLASH/blob/55cbede0131877b583ed55333e980985a1925afd/data/state_traces.json) from the FLASH repository. The command below pins the version used in the experiments.

```bash
curl -fL --create-dirs -o FLASH-main/data/state_traces.json \
  https://raw.githubusercontent.com/PKU-Chengxu/FLASH/55cbede0131877b583ed55333e980985a1925afd/data/state_traces.json
```

For training, `--real_trace_path /path/to/state_traces.json` overrides the default location. The [trace replay script](reproduce/run_trace_simulations.py) reads the default path shown below.

```text
FedAPQ/
├── data/
│   ├── cifar-10-batches-py/    # CIFAR-10
│   └── cifar-100-python/       # CIFAR-100
└── FLASH-main/
    └── data/
        └── state_traces.json   # FLASH
```

The [trace loader](fedapq/dpmodels/real-trace.py) counts time when a phone is locked, connected to Wi-Fi and charging. In the 200-round training setup, 613 of 1,000 devices qualify. Each seed samples 100 without replacement. A device is available if it accumulates at least 200 seconds of readiness within a 1,200-second round. The [round-start evaluation](paper/manuscript.md#65-causal-round-start-visibility-capacity-screening-long-horizon-replay-and-ablations) separately tests continuous readiness.

<details>
<summary><strong>Verify the downloaded files</strong></summary>

Compare the SHA-256 digest of each original download with the values below. Use `sha256sum FILE` on Linux, `shasum -a 256 FILE` on macOS or `Get-FileHash FILE -Algorithm SHA256` in PowerShell.

| File | SHA-256 |
| --- | --- |
| `cifar-10-python.tar.gz` | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |
| `cifar-100-python.tar.gz` | `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` |
| `state_traces.json` | `f8c20097f4a558b4d6e895f9afbebd65562a7120a965f5ec99df614b54533c1f` |

</details>

## Training

The following examples use **100 clients over 200 rounds** with a Dirichlet label split (`α = 0.1`). Each selected client takes eight local SGD steps with a batch size of 64. The server aggregates updates with uniform FedAvg weights and writes per-round metrics to `log/csv/`.

### CIFAR-10 with Markov availability

This run uses SimpleCNN and selects up to 10 clients per round across three availability classes.

```bash
python main.py \
  --dataset Cifar10 --model SimpleCNN --num_classes 10 \
  --dynamic_type markov --participation_hetero --selection_budget 10 \
  --num_clients 100 --num_rounds 200 --alpha 0.1 --augmentation 0 \
  --algorithm fedavg --aggregation_weighting uniform --batch_size 64 --local_steps 8 \
  --selection_strategy dpp --dpp_V 0.1 --rho_projection avail \
  --rho_beta 0.9 --rho_slack 0.05 --rho_warmup 40 \
  --rho_refresh_mode freeze --rho_redistribute 0 --run_tag rp_v01 --seed 42
```

<details>
<summary><strong>CIFAR-100 with Markov availability · ResNet-10 · up to 10 clients per round</strong></summary>

```bash
python main.py \
  --dataset Cifar100 --model ResNet10 --num_classes 100 \
  --dynamic_type markov --participation_hetero --selection_budget 10 \
  --num_clients 100 --num_rounds 200 --alpha 0.1 --augmentation 0 \
  --algorithm fedavg --aggregation_weighting uniform --batch_size 64 --local_steps 8 \
  --selection_strategy dpp --dpp_V 0.1 --rho_projection avail \
  --rho_beta 0.9 --rho_slack 0.05 --rho_warmup 40 \
  --rho_refresh_mode freeze --rho_redistribute 0 --run_tag rp_v01 --seed 42
```

</details>

<details>
<summary><strong>CIFAR-10 with FLASH traces · SimpleCNN · up to 6 clients per round</strong></summary>

```bash
python main.py \
  --dataset Cifar10 --model SimpleCNN --num_classes 10 \
  --dynamic_type real-trace --selection_budget 6 \
  --real_trace_round_seconds 1200 --real_trace_min_available_seconds 200 \
  --num_clients 100 --num_rounds 200 --alpha 0.1 --augmentation 0 \
  --algorithm fedavg --aggregation_weighting uniform --batch_size 64 --local_steps 8 \
  --selection_strategy dpp --dpp_V 0.1 --rho_projection avail \
  --rho_beta 0.9 --rho_slack 0.05 --rho_warmup 40 \
  --rho_refresh_mode freeze --rho_redistribute 0 --run_tag rp_v01 --seed 42
```

</details>

<details>
<summary><strong>FedAPQ parameters</strong></summary>

| Parameter | Paper setting | Role |
| --- | --- | --- |
| `--selection_budget` | 10 for Markov, 6 for FLASH | Limit on clients selected per round |
| `--rho_warmup` | 40 | Number of rounds before commitments freeze |
| `--rho_beta` | 0.9 | Multiplier on estimated availability |
| `--rho_slack` | 0.05 | Fraction of the aggregate budget reserved |
| `--rho_redistribute` | 0 | Leave truncated mass unassigned |
| `--dpp_V` | 0.1 for training, 0 for queue replay | Weight on the historical-loss utility score |

Run `python main.py --help` to see all options.

</details>

## Repository guide

| Directory | Contents |
| --- | --- |
| [`fedapq/`](fedapq/) | [Client selection](fedapq/selection/selector.py), [availability models](fedapq/dpmodels/), [aggregation strategies](fedapq/strategies/) and neural networks |
| [`configs/`](configs/) | Training hyperparameters and search spaces |
| [`reproduce/`](reproduce/) | [Training protocols](reproduce/training/), simulations, statistical analyses and [numerical results](reproduce/results/) |
| [`paper/`](paper/) | [English manuscript](paper/manuscript.md), [LaTeX sources](paper/latex/) and [figures](paper/figures/) |
| [`tests/`](tests/) | Selection, calibration, aggregation and reproducibility tests |

### Run the tests

```bash
python -m pip install pytest
python -m pytest -q
```

## Acknowledgments

FedAPQ builds on the [DPFL framework](https://github.com/NYCU-PAIR-Labs/DPFL). We thank Alex Krizhevsky, Vinod Nair and Geoffrey Hinton for the [CIFAR datasets](https://www.cs.toronto.edu/~kriz/cifar.html) and the [FLASH authors](https://github.com/PKU-Chengxu/FLASH) for sharing the smartphone traces.
