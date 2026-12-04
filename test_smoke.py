"""Smoke and specification tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import stride.simulator as sim
from stride.calibration import (
    calibration_summary,
    draw_pd,
    DEFAULT_FIRST,
    GRADE_MIX_FIRST,
    GRADE_MIX_REPEAT,
)


def test_config_files_present():
    assert (ROOT / "config" / "tuned.json").is_file()
    assert (ROOT / "config" / "seeds.json").is_file()
    assert (ROOT / "config" / "grids.json").is_file()
    tuned = json.loads((ROOT / "config" / "tuned.json").read_text())
    assert tuned["prosper"]["tau"] == 1.18
    assert tuned["prosper"]["w3"] == 0.20
    seeds = json.loads((ROOT / "config" / "seeds.json").read_text())
    assert seeds["calibration_tau"] == [900, 901, 902]
    assert seeds["main_evaluation"]["end"] == 30


def test_calibration_targets():
    s = calibration_summary()
    assert abs(s["share_first_time"] - 0.651) < 1e-6
    assert abs(s["default_first"] - 0.184) < 0.005
    assert abs(s["default_repeat"] - 0.137) < 0.005
    assert abs(s["ratio_first_repeat"] - 1.34) < 0.03
    assert s["lgd"] == 0.63
    assert s["n_first"] == 5645
    assert s["n_repeat"] == 3031


def test_empirical_cells_csv():
    path = ROOT / "data" / "derived" / "calibration_cells.csv"
    assert path.is_file()
    text = path.read_text()
    assert "first,AA" in text or "first,AA," in text
    summary = json.loads((ROOT / "data" / "derived" / "calibration_summary.json").read_text())
    assert summary.get("sha256_expected", "").startswith("71c1c193")
    assert summary.get("n_resolved_window") == 8676


def test_pd_dispersion_mean_preserving():
    rng = np.random.default_rng(0)
    samples = [draw_pd(rng, True, 3, sd=0.25) for _ in range(4000)]
    target = DEFAULT_FIRST[3]
    assert abs(np.mean(samples) - target) < 0.025


def test_published_constants():
    assert sim.N_INVESTORS == 1200
    assert sim.LISTINGS_PER_DAY == 42.0
    assert sim.HORIZON == 80
    assert sim.EVAL_END == 63
    assert sim.TAU_DEFAULT == 1.18
    assert sim.SVD_REFRESH == 3
    assert sim.K_LIST == 10


def test_scripts_exist():
    assert (ROOT / "scripts" / "run_demo.py").is_file()
    assert (ROOT / "scripts" / "run_all.py").is_file()
    assert (ROOT / "scripts" / "calibrate_prosper.py").is_file()


def test_single_replication_runs():
    sim.N_INVESTORS = 80
    sim.LISTINGS_PER_DAY = 6.0
    sim.HORIZON = 25
    sim.BURN_IN = 8
    sim.EVAL_START = 8
    sim.EVAL_END = 22
    r = sim.run_replication(seed=1, policy="hybrid", tau=1.18)
    assert "npsr" in r and r["n_eval"] > 0
    sim.N_INVESTORS = 1200
    sim.LISTINGS_PER_DAY = 42.0
    sim.HORIZON = 80
    sim.BURN_IN = 20
    sim.EVAL_START = 20
    sim.EVAL_END = 63


def test_all_policies_smoke():
    sim.N_INVESTORS = 60
    sim.LISTINGS_PER_DAY = 5.0
    sim.HORIZON = 22
    sim.BURN_IN = 6
    sim.EVAL_START = 6
    sim.EVAL_END = 18
    for pol, kw in [
        ("hybrid", {}),
        ("stride", {"w3": 0.20, "stranger_mode": "targeted"}),
        ("stride", {"w3": 0.20, "stranger_mode": "uniform"}),
        ("stride", {"w3": 0.20, "stranger_mode": "shuffled"}),
        ("poppenalty", {"lambda_pen": 0.1}),
        ("ucb", {"c_ucb": 0.1}),
        ("quota", {"q_quota": 0.6}),
        ("newquota", {"q_newquota": 0.8}),
        ("expcap", {"exp_cap_mult": 5.0}),
    ]:
        r = sim.run_replication(seed=2, policy=pol, tau=1.18, **kw)
        assert np.isfinite(r["npsr"])
    sim.N_INVESTORS = 1200
    sim.LISTINGS_PER_DAY = 42.0
    sim.HORIZON = 80
    sim.BURN_IN = 20
    sim.EVAL_START = 20
    sim.EVAL_END = 63


if __name__ == "__main__":
    for fn in [
        test_config_files_present,
        test_calibration_targets,
        test_empirical_cells_csv,
        test_pd_dispersion_mean_preserving,
        test_published_constants,
        test_scripts_exist,
        test_single_replication_runs,
        test_all_policies_smoke,
    ]:
        fn()
        print("OK", fn.__name__)
    print("all tests passed")
