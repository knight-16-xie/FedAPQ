# Reproducing FedAPQ experiments

Run commands from the repository root after installing [the dependencies](../requirements.txt). The included results support figure generation and numerical checks without access to the training logs.

## Results by experiment

| Paper item | Inputs and results |
| --- | --- |
| Figure 2 and Table 6 · Round-start scheduling | [Paired differences](results/audits/W2_C_minus_U.csv), [summary](results/audits/W2_descriptive.csv), [replays](results/audits/sim.csv) |
| Figure 3 and Table S5(a) · Queue stability | [Trajectories](results/stability_trajectories.npz), [summary](results/stability_summary.csv) |
| Tables 3 and 4 · CIFAR and FLASH | [Per-seed training results](results/evidence/table3_4_per_seed.csv), [paired tests](results/audits/paired.csv) |
| Table 5 · Equal-commitment control | [Arm summaries](results/equal_commitment_flash_summary.csv), [cross-scoring](results/audits/control.csv) |
| Table 7 · Service capacity | [Maximum-flow checks](results/audits/capacity.csv), [stationary margins](results/audits/stationary.csv) |
| Table 8 · Drift and aggregation | [Target drift](results/evidence/table6_drift_training_metrics.csv), [selection and aggregation](results/evidence/table7_selection_aggregation.csv) |
| Figures S1–S5 | [Per-client, per-seed and trajectory data](results/evidence/) |
| Figure S6 and Tables S1–S4 | [Sensitivity](results/phase2_sensitivity.csv), [partial observation](results/phase2_partial_obs.csv), [elapsed hours](results/audits/clock.csv), [service gaps](results/audits/training.csv) |
| Table S5(b) · Selector runtime | [Timing measurements](results/audits/timing.csv) |

The source CSV filenames in `results/evidence/` retain the original experiment identifiers. Use the table above to match them to the paper.

## Scheduling without training

```bash
python -m reproduce.generate_figures
python -m reproduce.run_stability
```

The first command plots Figures 2, 3 and S6 from existing data. The second reruns the 10,000-round stability experiment for seeds 0–4, writes the trajectories and summary, and redraws Figure 3. Each command updates its corresponding files in [results](results/) and [paper/figures](../paper/figures/).

## FLASH smartphone traces

Download [state_traces.json](https://github.com/PKU-Chengxu/FLASH/blob/main/data/state_traces.json) from the FLASH project. Place it at `FLASH-main/data/state_traces.json` or pass a different location with `--real_trace_path` for training.

The whole-window training experiment uses 1,200-second rounds and requires 200 seconds of cumulative readiness. The round-start evaluation in Table 6 uses a separate continuous-readiness rule.

```bash
python main.py \
  --dataset Cifar10 --model SimpleCNN --algorithm fedavg \
  --num_clients 100 --num_rounds 200 --batch_size 64 --local_steps 8 \
  --alpha 0.1 --augmentation 0 --aggregation_weighting uniform \
  --dynamic_type real-trace --real_trace_round_seconds 1200 \
  --real_trace_min_available_seconds 200 --selection_budget 6 \
  --selection_strategy dpp --dpp_V 0.1 --rho_projection avail \
  --rho_beta 0.9 --rho_slack 0.05 --rho_warmup 40 \
  --rho_refresh_mode freeze --rho_redistribute 0 --run_tag rp_v01 --seed 42
```

## Multi-seed runs and log analysis

The [training runners](training/) launch one process per experiment and seed. Check `RUN_EXPERIMENTS` and `SEEDS` in each runner before starting a batch. The development seeds are 42 and 1–9. The held-out seeds are 10–19.

| Command | Configured experiments |
| --- | --- |
| `python -m reproduce.training.run_baseline_reproduce` | Frozen, expanding-window and adaptive targets |
| `python -m reproduce.training.run_batch1_rc1` | Calibrated CS-UCB-Q on CIFAR-10 and FLASH |
| `python -m reproduce.training.run_batch1_rc5` | Held-out FLASH comparisons |

The following commands require the corresponding per-round CSV logs in `log/csv/`. The [per-seed table](results/evidence/table3_4_per_seed.csv) lists the source filenames. The trace analysis also reads the FLASH JSON at the default path. Raw traces, downloaded datasets and training logs are excluded from the repository.

```bash
python -m reproduce.run_equal_commitment_control
python -m reproduce.run_trace_simulations
```

Additional [analysis modules](analysis/) cover queue replay, feasibility, drift and paired comparisons. Optional integrations use `wandb` for experiment tracking, `nni` for tuning, `simulus` for virtual time and `pynndescent` for the FPL baseline.
