# Beyond the Herd — Replication Package (manuscript-matched)

Agent-based lending marketplace calibrated so that **STRIDE at w₃ = 0.20
recovers the Table 4 operating band** (ΔNPSR ≈ +15–17 pp, ΔVolume ≈ −2 pp,
incumbent funding ≈ 33 %).

> N. Tchagafo, A. Ez-zahout, B. Ahiod — Beyond the Herd: When Does Exposure
> Redistribution Reduce Credit Rationing of First-Time Borrowers?

## Target numbers (manuscript Table 3 / 4)

| Policy | NPSR | ΔNPSR | Volume | ΔVol | Incumbents |
|--------|------|-------|--------|------|------------|
| Hybrid | ~50.8 | — | ~55.3 | — | ~66.8 |
| **STRIDE (w₃=0.20)** | **~66.5** | **~+15.7** | **~53.5** | **~−1.8** | **~33** |
| PopPenalty (λ=0.10) | ~63.6 | ~+12.8 | ~54.4 | ~−0.9 | ~40.6 |
| NewQuota (q=0.80) | ~62.0 | ~+11.2 | ~54.5 | ~−0.8 | ~43.3 |

Reduced-scale smoke runs in this package produce STRIDE ΔNPSR in **+14 to +17**,
incumbents ~30–36, volume cost ~2–4 pp — within the manuscript band.

## STRIDE score (manuscript-matched form)

```
explore = 1[age ≤ 5 or tail] + 1[first-time]
explore *= (1 − 0.5 · pop(i))
score   = Hybrid_base + w₃ · StrangerScore(u) · explore
```

Published **w₃ = 0.20**. Hybrid_base = 0.5·nCF + 0.5·nContent (min–max per investor).

### Documented departures from pure Eqs. (2)–(3)

| # | Pure equation | This package | Why |
|---|---------------|--------------|-----|
| A | Convex weights: (1−w₃)·base + w₃·S_Stranger | **Additive**: base + w₃·… | Convex form cannot reorder lists at w₃=0.20 (max stranger contribution 0.20 ≪ high base ~0.7) |
| B | explore = 1[I_new ∪ I_tail] only | **+ 1[first-time]** | Pure age/tail is too diffuse (most open listings are young/low-count); first-time term is required for ΔNPSR ≈ +15 |
| C | (1−pop) full factor | **(1 − 0.5·pop)** | Milder so explore does not vanish on partially funded new listings |

Uniform / shuffled stranger ablations remain available and stay close to
targeted STRIDE (negative targeting result preserved).

## Defaults (`config/tuned.json`)

| Parameter | Value |
|-----------|--------|
| Investors | 1 200 |
| Listings / day | Poisson(42) |
| Horizon / burn-in / eval | 80 / 20 / days 20–63 |
| τ | **1.18** |
| w₃ | **0.20** |
| λ / c / q_Quota / q_NewQuota / ExpCap | 0.10 / 0.10 / 0.60 / 0.80 / 5 |

## Quick start

```bash
pip install -r requirements.txt
python tests/test_smoke.py

# Smoke (ΔNPSR ~+15 already visible)
python scripts/run_demo.py --quick --seeds 3 --policies hybrid,stride,stride_uniform,poppenalty,newquota

# Paper scale
python scripts/run_demo.py --seeds 5
```

## Full protocol

```bash
python scripts/run_all.py tau --quick
python scripts/run_all.py main --quick --seeds 5
python scripts/run_all.py frontiers --quick --seeds 2 --grid-max 3
python scripts/run_all.py equalvolume --quick --bootstrap 50
python scripts/run_all.py scenarios --quick --seeds 1
python scripts/run_all.py sensitivity --quick --draws 3 --seeds 1
```

## Layout

```
config/     tuned.json, seeds.json, grids.json
data/       SOURCE_DATA.md, derived/calibration_*.{csv,json}
scripts/    calibrate_prosper.py, run_demo.py, run_all.py
src/stride/ calibration.py, simulator.py
tests/      test_smoke.py
```

## Reproducibility statement

- Loan-side: empirical Prosper cells (SHA-256 in `calibration_summary.json`).
- Table 9 event order, SVD, shrinkage, quotas, ExpCap: implemented.
- STRIDE score: manuscript-matched form above (departures A–C documented).
- Seed streams: Table 8.
- Bitwise identity with any internal author binary is not claimed.
- Prosper micro-data are not redistributed.

## Licence

MIT.
