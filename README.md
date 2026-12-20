# Beyond the Herd: replication package (all versions: https://doi.org/10.5281/zenodo.25428989)

Paper: *Beyond the Herd: When Does Exposure Redistribution Reduce Credit Rationing of First-Time Borrowers? STRIDE and Simple Baselines in a Prosper-Calibrated Lending Marketplace Simulator* (revised version).
Everything reported in Tables 2-10 and Figs. 1-4 of the paper is regenerated from the files of this package. Tested with Python 3.12.3 (exact versions in `requirements.txt`).

## What is in this package

| File | Content |
|---|---|
| `calibrate_prosper.py` | Preprocessing and calibration of the loan side from `prosperLoanData.csv` (window, borrower type, cell counts and rates, Wilson intervals, loss given default, size dispersion, loan-level bootstrap of the first-time / repeat default ratio). Handles the public mirror in which each line is wrapped in quotation marks. |
| `calibration_cells.csv`, `calibration_cells_summary.json` | Output of the calibration: counts, realised default rates, mean borrower rates and 95% Wilson intervals for the 14 (type, grade) cells; summary moments (Table 2) and the checksum of the source file. |
| `simulator.py` | Marketplace simulator: world generation, daily event loop, investor choice, SVD collaborative filter, content score, STRIDE and its ablations (uniform, shuffled, oracle), baselines, alternative mechanisms (limited attention, aversion to novelty, capital lock-up), track-record effect. |
| `evaluation.py` | Metrics, paired comparisons with Holm correction, equal-volume bootstrap estimator with the audit of brackets, volume mismatch, crossings, discarded resamples and leave-one-out interpolation error. |
| `common.py` | Configuration registry (Prosper, benchmark, 27 scenarios, 24 global draws, mechanisms, calibration draws), seed sets, and the resumable run cache. |
| `run_all.py` | Master runner (modes: `calibrate_tau`, `tune`, `main`, `frontiers`, `mechanisms`, `scenarios`, `global`, `calibration_unc`, `validation`, `all`). |
| `make_tables.py`, `make_paper_assets.py` | Regenerate every table (CSV) and figure (PNG) of the paper from the cache. |
| `tuned.json` | Calibrated capital-scarcity parameters, exact tuning grids, selected configurations, volume floor and seed-to-stream mapping. |
| `results/cache.jsonl` | **Per-replication outcomes of all 3,002 simulation runs** (key = configuration | policy | parameter | seed) behind every table and figure. |
| `results/*.csv`, `results/paper_numbers.json` | Derived tables; see the correspondence table below. |
| `figures/` | Figures 1-4 of the paper. |
| `environment_freeze.txt` | Exact versions of the installed packages. |

The raw Prosper file is **not** redistributed. Download `prosperLoanData.csv` from the public Prosper data release; the copy used for the paper has SHA-256 `3bccc872f6eb986a8b2ef57c25f14518074279fb09098d8c53689fd5469e6f16` (each line wrapped in quotation marks; `calibrate_prosper.py` unwraps it). Because the derived cell file is included, all simulations run without the raw file.

## Correspondence between paper tables and result files

| Paper | File in `results/` |
|---|---|
| Table 2 (calibration) | `../calibration_cells.csv`, `../calibration_cells_summary.json`, `paper_numbers.json` (simulated moments) |
| Table 3 (main results), Table 4 (paired differences) | `table3_main.csv`, `table4_paired_vs_hybrid.csv`, `table4b_other_contrasts.csv`, `main_<policy>.csv` (per replication) |
| Tables 5, 6, 7 (equal-volume differences, verdicts, audit of brackets / mismatch / crossings / discarded resamples / interpolation error) | `table5_6_7_w3_grid.csv` (one row per comparison); `table7_audit_tuned_w015.csv` (tuned w3 = 0.15 against every comparator); `table_poppenalty_grid_sensitivity.csv`, `table_newquota_grid_sensitivity.csv` (coarse versus fine comparator grid); `table_benchmark_equal_volume.csv` (benchmark parameters) |
| Table 8 (scenarios) | `table8_scenarios.csv` |
| Table 9 (positive control and mechanisms) | `table9_mechanisms.csv` |
| Table 10 (calibration uncertainty) | `table10_calibration_uncertainty.csv` (one row per draw: fixed and resampled calibration; STRIDE minus Hybrid for NPSR, solvent funded share, volume, incumbents, net return, idle capital) |
| Global sensitivity (Section 6.7, Fig. 3) | `table_global_draws.csv` (realised draws and outcomes), `table_global_spearman.csv`, `table_global_regression.csv` |
| Section 5.1 (constraint margins, selection rule) | `table_constraint_margins.csv`, `table_fallback_rule.csv`, `tuning_grid_results.csv` |
| Section 5.2 (newness / first-time overlap, exposure) | `table_exposure_overlap.csv` |
| Table 11 (seeds) | `tuned.json` (`seed_mapping`) |

`figures/fig1_calibration.png` to `fig4_mechanisms.png` are Figs. 1-4 of the paper. `fig_frontier.png`, `fig_mechanisms.png` and `fig_scenarios.png` are auxiliary exploratory plots written by `make_tables.py` and are not used in the paper.

## Commands (tested)

```bash
pip install -r requirements.txt

# 1. Calibration (optional; writes calibration_cells.csv and calibration_cells_summary.json)
python calibrate_prosper.py --data prosperLoanData.csv --out calibration_cells.csv

# 2. Simulations (resumable; every run is appended to results/cache.jsonl and skipped if already present)
python run_all.py --mode all            # about 3 hours on one core from an empty cache; seconds with the shipped cache
STRIDE_BUDGET=285 python run_all.py --mode main     # stop cleanly after ~285 s; run again to resume

# 3. Tables and figures of the paper
python make_tables.py
python make_paper_assets.py
```

To rebuild from scratch, delete `results/cache.jsonl` (and reset the `tau` entries of `tuned.json` if you also want to repeat the calibration of the capital-scarcity parameter; the order of the modes in `run_all.py` is the order of the analysis). A single run from an empty cache reproduces the shipped record exactly (checked on the main comparison: identical to the last digit).

## Protocol summary

* Loan side calibrated on 8,676 resolved 36-month Prosper loans listed July 2009-February 2011 (5,645 first-time, 3,031 repeat borrowers). Defaults, rates and grade mix come from `calibration_cells.csv`; the investor side is assumed.
* Capital scarcity `tau` is found by bisection so that Hybrid funds about 55% of listed volume (seeds 900-902).
* Tuning: one rule for all families (maximise the funded share of creditworthy first-time demand subject to funded volume of at least 95% of Hybrid; four tuning seeds). The 95% floor replaces the 97% of the earlier manuscript (see the paper, Section 5.1).
* Main evaluation: 30 paired replications; frontiers: 16 replications (6 for the benchmark); scenarios: 5 per scenario; global draws: 3 per draw; mechanisms: 10; calibration uncertainty: 16; validation of the volume constraint: 10.
* Seed sets and random streams: `tuned.json` (`seed_mapping`) and Table 11 of the paper. The seed sets are disjoint except for the global-sensitivity set (seeds 400 + 10d + {0, 1, 2}, d = 0-23), which includes seeds 501, 502 and 510 (also mechanism seeds) and 601, 602, 610, 611 and 612 (also calibration-uncertainty seeds); see Section 5.1 of the paper.

## Notes for readers

* The simulator of this revision is a re-implementation: parameter values and numerical results differ from those of the previous version of the manuscript, whose tables are replaced by those regenerated here.
* `calibrate_prosper.py` reports a warning if the checksum of the data file differs from the one above; the counts of Table 2 are the check that the correct data were used.

## How to cite and licence

The code and derived files are released under the MIT licence (`LICENSE`). Citation metadata are in `CITATION.cff` and `.zenodo.json`. The raw Prosper loan file is not part of this package and remains under its own terms.

Archived on Zenodo. DOI of all versions (always resolves to the latest version): https://doi.org/10.5281/zenodo.25428989. The DOI of each specific version is given on its Zenodo record (Versions panel); the version used for the paper is the one cited in its Availability section.
`checksums.sha256` lists the SHA-256 of every file of the package except itself (`sha256sum -c checksums.sha256`).
