"""Check the published aggregates against the included seed-level results."""

from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "reproduce" / "results"


def load(name):
    return pd.read_csv(RESULTS / name, keep_default_na=False, na_values=[""])


def test_matched_training_results():
    seeds = load("r20_per_seed.csv")
    keys = ["suite", "arm_key"]
    assert not seeds.duplicated(keys + ["seed"]).any()
    groups = seeds.groupby(keys)
    summary = load("r20_arm_summary.csv").set_index(keys).sort_index()
    assert len(summary) == 31
    pd.testing.assert_series_equal(groups.size(), summary.n_seeds, check_names=False)
    assert (summary.n_seeds == 10).all()
    for field in summary.filter(regex="_mean$"):
        metric = field.removesuffix("_mean")
        np.testing.assert_allclose(groups[metric].mean(), summary[field], atol=1e-12)
    gaps = load("r20_starvation_audit.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(summary.index, gaps.index)
    for field in gaps.columns.intersection(seeds.columns):
        np.testing.assert_allclose(groups[field].mean(), gaps[field], atol=1e-12)


def test_queue_paths_and_gpu_batch():
    paths = load("r20_flash_queues.csv")
    keys = ["suite", "arm_key", "seed"]
    curves = paths.pivot(index=keys, columns="round", values="max_Q")
    assert curves.shape == (80, 201)
    assert (curves[0] == 0).all() and (curves >= 0).all().all()
    seeds = load("r20_per_seed.csv")
    terminal = seeds.set_index(keys).loc[curves.index, "replay_maxQ_term"]
    np.testing.assert_allclose(curves[200], terminal, atol=1e-12)
    gpu = load("gpu_return_meta/runs_all60.csv")
    assert len(gpu) == 60 and (gpu.status == "ok").all()
    matched = seeds.set_index("source_file").loc[gpu.csv_name]
    np.testing.assert_allclose(matched.acc_last10, gpu.acc_last10, atol=1e-12)


def test_equal_mass_controls():
    rows = load("equal_commitment_w0_w2_per_seed.csv")
    keys = ["environment", "batch", "seed"]
    assert set(rows.environment) == {"W0", "W2"}
    wide = rows.pivot(index=keys, columns="arm", values="retention")
    assert wide.shape == (40, 5)
    assert set(wide.columns) == {"N", "C", "K", "P", "U"}
    assert not wide.isna().any().any()
    for arm in ("U", "K", "P"):
        np.testing.assert_allclose(wide[arm], wide.C, atol=1e-12, rtol=0)
    cross = load("equal_commitment_w0_w2_cross.csv")
    assert len(cross) == 1000
    assert not cross.duplicated(keys + ["path", "target"]).any()
    own = cross[cross.path == cross.target].rename(columns={"path": "arm"})
    index = keys + ["arm"]
    actual = own.set_index(index).sort_index()
    expected = rows.set_index(index).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual.NUM, expected.own_NUM, atol=1e-12)
