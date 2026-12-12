"""Checks for the public experiment entry points and reported results."""

import csv
from pathlib import Path

import numpy as np

from reproduce.run_stability import markov_plugin_from_history
from reproduce.run_trace_simulations import load_real_trace_cls


RESULTS = Path(__file__).resolve().parents[1] / "reproduce" / "results"


def read_rows(path):
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_smoothed_markov_estimate():
    history = [np.array([0, 1]), np.array([1, 0]), np.array([1, 0])]
    np.testing.assert_allclose(markov_plugin_from_history(history, 2), [2 / 3, 1 / 3])


def test_flash_loader_uses_bundled_model():
    assert load_real_trace_cls().__module__ == "fedapq.dpmodels.real-trace"


def test_stability_summary_matches_trajectories():
    rows = read_rows("stability_summary.csv")
    with np.load(RESULTS / "stability_trajectories.npz", allow_pickle=False) as curves:
        assert len(rows) == len(curves.files) == 20
        for row in rows:
            key = f"{row['scenario']}__{row['scheduler']}"
            values = curves[key]
            assert values.shape == (5, 10_000)
            np.testing.assert_allclose(values[:, -1].mean(), float(row["qmax_final"]))


def test_round_start_summary_matches_paired_results():
    pairs = read_rows("audits/W2_C_minus_U.csv")
    summary = read_rows("audits/W2_descriptive.csv")
    reported = next(row for row in summary if row["metric"] == "own_NUM")
    values = np.array([float(row["own_NUM"]) for row in pairs])
    assert len({row["seed"] for row in pairs}) == len(values) == int(reported["n"])
    np.testing.assert_allclose(values.mean(), float(reported["mean"]))
    assert (values < 0).sum() == int(reported["negative"])
    assert (values > 0).sum() == int(reported["positive"])
