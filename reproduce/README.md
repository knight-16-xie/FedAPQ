# Reproducing FedAPQ experiments

Run commands from the repository root after installing [the dependencies](../requirements.txt). The included results support figure generation and numerical checks without access to the training logs.

## Results by experiment

| Experiment | Included data |
| --- | --- |
| Figure 2 · Availability and FLASH backlog | [Client-level measurements](results/evidence/fig5_client_values.csv), [80 queue trajectories](results/r20_flash_queues.csv) |
| Figure 3 and Table S11 · Queue stability | [Trajectories](results/stability_trajectories.npz), [summary](results/stability_summary.csv) |
| Tables 3–4 and S3–S5 · FLASH and CIFAR | [Training records](results/r20_per_seed.csv), [31 arm summaries](results/r20_arm_summary.csv), [paired tests](results/r20_paired_tests.csv), [participation gaps](results/r20_starvation_audit.csv) |
| Tables 5–6, S6–S7 and Figure S3 · W0 and W2 | [Matched cohorts](results/equal_commitment_w0_w2_per_seed.csv), [summaries](results/equal_commitment_w0_w2_summary.csv), [paired tests](results/equal_commitment_w0_w2_paired.csv), [cross-scoring](results/equal_commitment_w0_w2_cross.csv), [duration sweep](results/audits/sim.csv) |
| Table 7 · Service capacity | [Maximum flow](results/audits/capacity.csv), [stationary margins](results/audits/stationary.csv) |
| Table 8 and Table S10 · Aggregation and drift | [FedAvg and Weighted-MIFA](results/r20_arm_summary.csv), [contrasts](results/r20_paired_tests.csv), [target drift](results/evidence/table6_drift_training_metrics.csv) |
| Figures S1 and S2 · CIFAR-10 | [Selection rates](results/evidence/fig2_seed_values.csv), [accuracy and fairness](results/evidence/fig3_seed_values.csv), [scoring variants](results/evidence/fig4_seed_values.csv) |
| Figure S4 and Tables S1, S8 and S9 · Robustness | [Trace parameters](results/phase2_flash_robustness.csv), [sensitivity](results/phase2_sensitivity.csv), [partial observation](results/phase2_partial_obs.csv), [elapsed hours](results/audits/clock.csv) |
| Table S12 · Selector runtime | [Timing measurements](results/audits/timing.csv) |

### Reading the results

The `r20_*` files combine the earlier runs with 70 additional training runs. Each configuration has ten seeds. Join records on `suite`, `arm_key` and `seed`. Columns ending in `_ci95` in the arm summaries give Student-t half-widths. Where a scheduler has no queue, `diag_maxQ_term` reports a replay against nominal targets. The [60 GPU runs](results/gpu_return_meta/runs_all60.csv), their [summary](results/gpu_return_meta/summary_all60.csv) and [environment](results/gpu_return_meta/environment.json) describe a subset of the 310 records.

The `equal_commitment_w0_w2_*` files compare five policies on 20 cohorts under whole-window eligibility (W0) and round-start invitations with continuous readiness (W2). N denotes nominal targets. U (uniform scaling), K (constant cap), P (permuted caps) and C (availability calibration) match total target mass within each cohort. Each cross-scoring row evaluates a fixed selection `path` against a specified `target`. The earlier three-policy results remain available as replay inputs.

## Scheduling without training

```bash
python -m reproduce.generate_figures
python -m reproduce.run_stability
```

The first command plots Figures 2, 3 and S1–S4 from existing data. The second reruns the 10,000-round stability experiment for seeds 0–4, writes the trajectories and summary, and redraws Figure 3. Plots go to `figures/`. Only the simulation command rewrites stability data in [results](results/).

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

Preview the eight matched training configurations with `python -m reproduce.training.run_r20_training --wave all --dry-run`. Remove `--dry-run` to run missing jobs. The runner uses CPU by default and accepts `--device cuda:0`. An empty log directory schedules 80 runs. Ten calibrated Weighted-MIFA runs were already available for the original batch.

To rebuild the training summaries, paired comparisons, participation gaps and queue paths, run `python -m reproduce.analysis.r20` with all 310 source logs named in the [training records](results/r20_per_seed.csv). To regenerate the five-policy W0/W2 results, run `python -m reproduce.run_equal_mass_controls_w0_w2` with the FLASH trace and the 20 baseline Deficit-Queue logs. Both commands write to `reproduce/results/`.

The following commands require the corresponding per-round CSV logs in `log/csv/`. The [per-seed table](results/evidence/table3_4_per_seed.csv) lists the source filenames. The trace analysis also reads the FLASH JSON at the default path. Raw traces, downloaded datasets and training logs are excluded from the repository.

```bash
python -m reproduce.run_equal_commitment_control
python -m reproduce.run_trace_simulations
```

Additional [analysis modules](analysis/) cover queue replay, feasibility, drift and paired comparisons. Optional integrations use `wandb` for experiment tracking, `nni` for tuning, `simulus` for virtual time and `pynndescent` for the FPL baseline.
