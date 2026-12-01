# Beyond the Herd — STRIDE and simple baselines in a Prosper-calibrated lending-marketplace simulator

Replication package of: N. Tchagafo, A. Ez-zahout and B. Ahiod, *Beyond the Herd: When Does Exposure
Redistribution Reduce Credit Rationing of First-Time Borrowers? STRIDE and Simple Baselines in a
Prosper-Calibrated Lending Marketplace Simulator* (IJIES submission 20267291).

Version: **v1.0.0** (tag the release and archive it, e.g. on Zenodo, before submission; insert the DOI in the manuscript).

## Scope and status

This package contains (i) the loan-side calibration on the public Prosper data, which reproduces the calibration targets of the paper
(8,676 loans; 5,645 first-time / 3,031 repeat; default 18.4% / 13.7%; ratio 1.34 [1.21, 1.50]; lgd 0.63; log-sd 0.755),
(ii) a seeded, tested implementation of the simulator specified in Table 9, and (iii) the full analysis pipeline.
All numbers, tables and figures of the paper are produced by `STRIDE_PROFILE=full ./run_all.sh` (outputs in `results/full/`).
`docs/VALIDATION_REPORT.md` documents the calibration checks and the diagnostics of the exposure-conversion mechanism.

## Status summary

| Component | Status |
|---|---|
| Prosper calibration (Table 2) | reproduced exactly, tested |
| Simulator (Table 9), policies, metrics | implemented, 23 tests pass |
| Audit / TOST / equal-volume estimator | implemented, tested on synthetic curves with known answers |
| Positive control, attention / exposure cost, capital locking | implemented; smoke-run only |
| Results of the paper (Tables 3-7, 10, Figs. 1-3, Section 6.7) | produced by `run_all.sh` (results/full) |

Before publishing, follow `docs/DEPOSIT_CHECKLIST.md`. Selection of intensities: `scripts/03_tune.py` writes both the pre-specified training rule and the out-of-sample rule; scripts 04 and 07-10 use the latter (`common.load_tuned`).

## Quick start

```bash
conda env create -f environment.yml && conda activate stride-repro     # or: pip install -r requirements.txt
make test                                                               # 23 unit tests, ~5 s
STRIDE_PROFILE=smoke STRIDE_PROSPER_CSV=data/prosperLoanData.csv ./run_all.sh   # end-to-end check, minutes
STRIDE_PROFILE=full  STRIDE_PROSPER_CSV=data/prosperLoanData.csv ./run_all.sh   # full seed sets of Table 8 (hours)
```

All scripts are resumable (per-replication CSVs are appended and skipped if already present).

## Data

`data/prosperLoanData.csv` is **not redistributed** (see `data/README.md`). Aggregated, non-identifying cell counts
derived from it (`data/derived/calibration_cells.csv`, `calibration_summary.json`) are included, so every simulation
script runs without the raw file; only `scripts/01_calibrate.py` needs it.
Source-file checksum (SHA-256, CRLF-terminated distribution used by the authors):
`71c1c1931f65bc4d2e3a8f3603d865e074e327b2271590f3a06829197b9cce0f`.
LF-terminated public mirrors have the checksum `fce13408ac22e8201363e71e1a16d9795305f4aaf8c0f67efcd80424bc5b9e02`;
the script normalises line endings and checks the first value.

## Layout

| Path | Content |
|---|---|
| `src/stride/simulator.py` | simulator (Table 9), all policies, metrics, extensions for the reviewers' requests |
| `src/stride/streams.py` | seed-to-stream mapping (Table 8) |
| `src/stride/calibration.py` | Prosper preprocessing, cell table, Wilson intervals, ratio bootstrap |
| `src/stride/stats.py` | paired CIs, Holm, equal-volume estimator (bracket, mismatch, discarded resamples), TOST, MDE |
| `config/*.yaml` | defaults, tuning/frontier grids (coarse and fine), 27 scenarios, global sensitivity ranges |
| `scripts/01..11` | pipeline (see below) |
| `tests/` | pytest suite |
| `results/<profile>/` | per-replication CSVs, tables, figures |

| Script | Output (manuscript item) |
|---|---|
| `01_calibrate.py` | cell table, Table 2 values, Fig. 1, checksum |
| `02_calibrate_scarcity.py` | capital-scarcity calibration (Hybrid funds 55% of listed volume, seeds 900-902) |
| `03_tune.py` | tuning grids/selection (seeds 101-104); training constraint margins; out-of-sample selection rule on validation seeds 105-112 |
| `04_main.py` | Tables 3-4; evaluation constraint margins and paired volume-ratio bounds |
| `05_frontiers.py` | frontiers (seeds 201-216), coarse and fine comparator grids |
| `06_equal_volume.py` | Tables 5, 6, 10: equal-volume differences, brackets, mismatches, discarded resamples, finer-grid shift, TOST p-values, minimum detectable differences |
| `07_scenarios.py` | Table 7 (27 scenarios, seeds 301-305) |
| `08_global_sensitivity.py` | Fig. 3, realised parameter draws, Spearman associations (`--draws`, `--reps` to increase) |
| `09_positive_control.py` | oracle / controlled-AUC scores and alternative attention and exposure-cost mechanisms |
| `10_capital_lock.py` | mechanism in which outstanding commitments reduce investable capital |
| `11_make_figures.py` | Figs. 2-3 (single column, no panel letters) |

## Seeds and random streams

`numpy.random.default_rng(SeedSequence([seed, stream]))`; streams: 0 world, 1000+t daily choices, 3000 shuffled scores,
3001 controlled-AUC noise, 4000+t random policy, 5000+t SVD sketch, 7000+t ExpCap batches. Seed sets: calibration 900-902,
tuning 101-104, validation 105-112, main 1-30, frontiers 201-216, scenarios 301-305, global 400+10d+{0,1,2},
positive control 501-516, capital 601-616. All policies of one replication share the world and the 20-day burn-in.

## Modelling choices

The stranger-term score of Eqs. (2)-(3) is implemented as
`Score(u,i) = (1-w3)/2 * (SCF + SContent) + w3 * s_u * 1[i in I_new or I_tail]` with `s_u` the Stranger Score (uniform:
population mean; shuffled: permuted; oracle: latent preference rescaled to the same mean and s.d.). The investor commitment
probability is `sigmoid(utility)/(1+0.25(k-1))`; the daily participation share is the capital-scarcity knob of this
simulator (tau is kept at 1.18). Tie-breaking by lower index is implemented with an epsilon of 1e-9 per index.

## License and citation

MIT (code). The Prosper data keep their original terms. See `CITATION.cff`.
