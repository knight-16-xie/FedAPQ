# Availability-Calibrated Participation Commitments in Federated Learning (FedAPQ)

Official code and reproducibility repository for **FedAPQ** (*federated learning with availability-calibrated participation queueing*), built on top of the [DPFL](https://github.com/NYCU-PAIR-Labs/DPFL) dynamic-participation federated learning framework.

## Repository Structure

```
.
├── main.py                              # Main FL training & client-selection entrypoint
├── server.py                            # Server orchestration and aggregation dispatch
├── client.py                            # Client local training loop
├── run_baseline_reproduce.py            # Configurable multi-seed experiment runner
├── run_batch1_rc1.py / run_batch1_rc5.py# Confirmatory & held-out batch runners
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

## Installation

```bash
conda create -n fedapq python=3.10.14
conda activate fedapq

# Install PyTorch (adjust CUDA version as needed)
conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=12.1 numpy==1.26.4 -c pytorch -c nvidia

pip install -r requirements.txt
```

### Datasets & Traces

* **CIFAR-10 / CIFAR-100**: Automatically downloaded to `./data/` on first run via `torchvision`.
* **FLASH Smartphone Traces**: Place the preprocessed FLASH trace file at `./FLASH-main/data/state_traces.json` (or specify `--real_trace_path <path>`).

## Quick Start

### 1. Run Unit Tests

```bash
pytest selection/ strategies/
```

### 2. Train with FedAPQ

**CIFAR-10 (Heterogeneous Markov availability, $N=100, K=10, T=200$):**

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

**FLASH Real Smartphone Traces ($N=100, K=6, T=200$):**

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

### 3. Reproduce Queue Simulations & Figures

```bash
# Replay 10^4-round scheduling-only stability simulations
python reproduce/replay_queue_sim.py

# Regenerate all publication figures (PDF/SVG/PNG) from reproduce/data/
python reproduce/generate_stage2_figures.py
```

### 4. Compile LaTeX Manuscript (Optional)

```powershell
powershell -ExecutionPolicy Bypass -File paper/build.ps1
```

## Acknowledgment

The federated training scaffold (`main.py`, `dpmodels/`, `models/`, `strategies/`, `utils/`) is adapted from [NYCU-PAIR-Labs/DPFL](https://github.com/NYCU-PAIR-Labs/DPFL).
