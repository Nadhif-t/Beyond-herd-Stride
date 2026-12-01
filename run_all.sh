#!/usr/bin/env bash
# Usage: STRIDE_PROFILE=smoke|full STRIDE_PROSPER_CSV=/path/prosperLoanData.csv ./run_all.sh
set -euo pipefail
export PYTHONPATH="$(pwd)/src"
export STRIDE_PROFILE="${STRIDE_PROFILE:-full}"
if [ -n "${STRIDE_PROSPER_CSV:-}" ]; then python scripts/01_calibrate.py "$STRIDE_PROSPER_CSV"; else echo "[skip] 01_calibrate (cells in data/derived are used)"; fi
for s in 02_calibrate_scarcity 03_tune 04_main 05_frontiers 06_equal_volume 07_scenarios 08_global_sensitivity 09_positive_control 10_capital_lock 11_make_figures; do
  echo "=== $s ($STRIDE_PROFILE) ==="; python scripts/$s.py
done
