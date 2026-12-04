"""Loan-side calibration from Prosper (Table 2 / Section 4.2).

Prefer empirical cells written by scripts/calibrate_prosper.py
(data/derived/calibration_cells.csv). Fall back to embedded Table-2 targets
if the CSV is absent.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

GRADE_LABELS = ["AA", "A", "B", "C", "D", "E", "HR"]

P_FIRST_TIME = 0.651
LGD = 0.63
LOG_SD_AMOUNT = 0.755
MEDIAN_AMOUNT = 15.0
PD_CREDITWORTHY = 0.15
PD_DISPERSION_SD = 0.25

N_FIRST = 5645
N_REPEAT = 3031

_ROOT = Path(__file__).resolve().parents[2]
_CELLS_PATH = _ROOT / "data" / "derived" / "calibration_cells.csv"


def _load_cells(path: Path = _CELLS_PATH):
    mix_f = np.zeros(7)
    mix_r = np.zeros(7)
    def_f = np.zeros(7)
    def_r = np.zeros(7)
    rate_f = np.zeros(7)
    rate_r = np.zeros(7)
    n_f = np.zeros(7, dtype=int)
    n_r = np.zeros(7, dtype=int)
    if not path.is_file():
        return None
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            g = GRADE_LABELS.index(row["grade"])
            n = int(row["n"])
            dr = float(row["default_rate"])
            mr = float(row.get("mean_borrower_rate") or row.get("mean_rate") or 0.0)
            if row["borrower_type"] == "first":
                n_f[g] = n
                def_f[g] = dr
                rate_f[g] = mr
                mix_f[g] = n
            else:
                n_r[g] = n
                def_r[g] = dr
                rate_r[g] = mr
                mix_r[g] = n
    if mix_f.sum() == 0 or mix_r.sum() == 0:
        return None
    mix_f = mix_f / mix_f.sum()
    mix_r = mix_r / mix_r.sum()
    rate = np.where(
        (n_f + n_r) > 0,
        (rate_f * n_f + rate_r * n_r) / np.maximum(n_f + n_r, 1),
        0.15,
    )
    return {
        "GRADE_MIX_FIRST": mix_f,
        "GRADE_MIX_REPEAT": mix_r,
        "DEFAULT_FIRST": def_f,
        "DEFAULT_REPEAT": def_r,
        "RATE_BY_GRADE": rate,
        "CELL_N_FIRST": n_f,
        "CELL_N_REPEAT": n_r,
        "source": str(path),
    }


_emp = _load_cells()

if _emp is not None:
    GRADE_MIX_FIRST = _emp["GRADE_MIX_FIRST"]
    GRADE_MIX_REPEAT = _emp["GRADE_MIX_REPEAT"]
    DEFAULT_FIRST = _emp["DEFAULT_FIRST"]
    DEFAULT_REPEAT = _emp["DEFAULT_REPEAT"]
    RATE_BY_GRADE = _emp["RATE_BY_GRADE"]
    CELL_N_FIRST = _emp["CELL_N_FIRST"]
    CELL_N_REPEAT = _emp["CELL_N_REPEAT"]
    _SOURCE = _emp["source"]
else:
    DEFAULT_BY_GRADE = np.array([0.04, 0.09, 0.12, 0.15, 0.22, 0.26, 0.25])
    GRADE_MIX_FIRST = np.array([0.04, 0.09, 0.16, 0.24, 0.22, 0.14, 0.11], dtype=float)
    GRADE_MIX_REPEAT = np.array([0.11, 0.17, 0.23, 0.23, 0.15, 0.07, 0.04], dtype=float)
    GRADE_MIX_FIRST /= GRADE_MIX_FIRST.sum()
    GRADE_MIX_REPEAT /= GRADE_MIX_REPEAT.sum()
    _raw_first = DEFAULT_BY_GRADE * 1.15
    _raw_repeat = DEFAULT_BY_GRADE * 0.90
    DEFAULT_FIRST = np.clip(
        _raw_first * (0.184 / float(np.dot(GRADE_MIX_FIRST, _raw_first))), 0.01, 0.50
    )
    DEFAULT_REPEAT = np.clip(
        _raw_repeat * (0.137 / float(np.dot(GRADE_MIX_REPEAT, _raw_repeat))), 0.01, 0.45
    )
    RATE_BY_GRADE = np.array([0.075, 0.105, 0.135, 0.175, 0.225, 0.275, 0.315])
    CELL_N_FIRST = np.maximum((GRADE_MIX_FIRST * N_FIRST).astype(int), 30)
    CELL_N_REPEAT = np.maximum((GRADE_MIX_REPEAT * N_REPEAT).astype(int), 20)
    _SOURCE = "embedded Table-2 targets (run scripts/calibrate_prosper.py for empirical cells)"


def draw_grade(rng: np.random.Generator, is_first: bool) -> int:
    mix = GRADE_MIX_FIRST if is_first else GRADE_MIX_REPEAT
    return int(rng.choice(len(GRADE_LABELS), p=mix))


def draw_pd(
    rng: np.random.Generator,
    is_first: bool,
    grade: int,
    sd: float = PD_DISPERSION_SD,
) -> float:
    d = DEFAULT_FIRST[grade] if is_first else DEFAULT_REPEAT[grade]
    z = rng.normal(0.0, 1.0)
    pd = d * np.exp(sd * z - 0.5 * sd * sd)
    return float(np.clip(pd, 0.005, 0.95))


def draw_rate(grade: int) -> float:
    return float(RATE_BY_GRADE[grade])


def draw_amount(
    rng: np.random.Generator,
    median: float = MEDIAN_AMOUNT,
    log_sd: float = LOG_SD_AMOUNT,
) -> float:
    z = rng.normal(0.0, 1.0)
    amount = median * np.exp(log_sd * z)
    return float(np.clip(amount, 3.0, 60.0))


def calibration_summary() -> dict:
    return {
        "share_first_time": P_FIRST_TIME,
        "default_first": float(np.dot(GRADE_MIX_FIRST, DEFAULT_FIRST)),
        "default_repeat": float(np.dot(GRADE_MIX_REPEAT, DEFAULT_REPEAT)),
        "ratio_first_repeat": float(
            np.dot(GRADE_MIX_FIRST, DEFAULT_FIRST)
            / np.dot(GRADE_MIX_REPEAT, DEFAULT_REPEAT)
        ),
        "lgd": LGD,
        "log_sd_amount": LOG_SD_AMOUNT,
        "n_first": int(CELL_N_FIRST.sum()),
        "n_repeat": int(CELL_N_REPEAT.sum()),
        "source": _SOURCE,
    }
