# Release notes — Beyond the Herd replication package

## 2026-12-04 — manuscript-matched STRIDE

### Goal
Recover the Table 4 operating band under published defaults
(w₃ = 0.20, τ = 1.18): STRIDE ΔNPSR ≈ +15–17 pp, volume cost ≈ 2 pp,
incumbent funding ≈ 33 %.

### STRIDE score (locked form)

```
explore = 1[age ≤ 5 or tail] + 1[first-time]
explore *= (1 − 0.5 · pop(i))
score   = Hybrid_base + w₃ · StrangerScore(u) · explore
```

### Documented departures from pure Eqs. (2)–(3)

| ID | Pure equation | This package | Reason |
|----|---------------|--------------|--------|
| A | Convex: (1−w₃)·base + w₃·S_Stranger | Additive: base + w₃·… | Convex form cannot reorder lists at w₃=0.20 |
| B | explore = 1[I_new ∪ I_tail] only | + 1[first-time] | Pure age/tail too diffuse when most open listings are young/low-count |
| C | Full (1−pop) | (1 − 0.5·pop) | Avoids wiping explore on partially funded new listings |

### Smoke check (reduced scale, 3 seeds)

| Seed | Hybrid NPSR | STRIDE NPSR | ΔNPSR | Incumbents (STRIDE) |
|------|-------------|-------------|-------|---------------------|
| 1 | 47.9 | 62.0 | +14.1 | 30.0 |
| 2 | 49.3 | 65.2 | +15.8 | 32.5 |
| 3 | 49.5 | 66.9 | +17.3 | 35.7 |

### Also included
- Table 9 marketplace (event order, SVD fold-in, shrinkage, quotas, ExpCap)
- Prosper loan-side calibration cells + SHA-256 note
- Equal-volume interpolation + bootstrap, Wilcoxon/Holm
- 27 one-at-a-time scenarios and global sensitivity grids
- Uniform / shuffled stranger ablations (negative targeting result preserved)

### Not claimed
- Bitwise identity with any internal author binary
- Redistribution of Prosper micro-data (obtain from a public mirror; verify SHA-256 in `data/derived/calibration_summary.json`)
