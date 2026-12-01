# Changelog

## v1.0.0
- Loan-side calibration on the public Prosper data (checksum-verified, tested).
- Seeded simulator specified in Table 9 of the paper, thirteen policies, metrics, extensions (oracle scores, limited attention, exposure cost, capital locking).
- Analysis pipeline (scripts 01-11): tuning and out-of-sample selection, main comparison, frontiers, equal-volume estimator with audit (Tables 5, 6, 10), scenarios, global sensitivity, positive control, capital locking, figures.
- Per-replication outputs for every table and figure of the paper in `results/full`.
- 23 unit tests, pinned environment, Makefile.
