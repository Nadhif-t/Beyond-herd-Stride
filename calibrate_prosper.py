#!/usr/bin/env python3
"""
Calibrate loan-side cells from prosperLoanData.csv (Section 4.1–4.2, Table 2).

Filter: 36-month loans listed July 2009 – February 2011, with a Prosper rating,
resolved (Completed / Chargedoff / Defaulted). First-time = TotalProsperLoans empty.

Usage
-----
  # Place prosperLoanData.csv in data/raw/ (or pass --csv)
  python scripts/calibrate_prosper.py --csv data/raw/prosperLoanData.csv

  # Verify SHA-256 only
  python scripts/calibrate_prosper.py --csv data/raw/prosperLoanData.csv --check-only

Expected SHA-256 (Udacity public mirror, 113,937 rows):
  71c1c1931f65bc4d2e3a8f3603d865e074e327b2271590f3a06829197b9cce0f
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256 = "71c1c1931f65bc4d2e3a8f3603d865e074e327b2271590f3a06829197b9cce0f"
EXPECTED_N_ROWS = 113937

GRADE_ORDER = ["AA", "A", "B", "C", "D", "E", "HR"]
RESOLVED = {"Completed", "Chargedoff", "Defaulted"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_date(s: str):
    if not s:
        return None
    s = s.strip().strip('"')
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:26], fmt)
        except ValueError:
            continue
    return None


def is_default(status: str) -> bool:
    return status in ("Chargedoff", "Defaulted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "data" / "raw" / "prosperLoanData.csv",
        help="path to prosperLoanData.csv",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "derived",
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        print(f"ERROR: file not found: {args.csv}", file=sys.stderr)
        print(
            "Download from a public Prosper mirror, e.g.\n"
            "  mkdir -p data/raw\n"
            "  curl -L -o data/raw/prosperLoanData.csv \\\n"
            "    https://s3.amazonaws.com/udacity-hosted-downloads/ud651/prosperLoanData.csv",
            file=sys.stderr,
        )
        sys.exit(1)

    digest = sha256_file(args.csv)
    print(f"File:   {args.csv}")
    print(f"SHA-256: {digest}")
    if digest != EXPECTED_SHA256:
        print(
            f"WARNING: SHA-256 does not match the manuscript checksum\n"
            f"  expected: {EXPECTED_SHA256}\n"
            f"  got:      {digest}",
            file=sys.stderr,
        )
    else:
        print("SHA-256 matches manuscript checksum.")

    if args.check_only:
        return

    # ---- load and filter ----
    t0 = datetime(2009, 7, 1)
    t1 = datetime(2011, 3, 1)  # exclusive end → through Feb 2011

    cells = defaultdict(lambda: {"n": 0, "defaults": 0, "rate_sum": 0.0})
    n_total = 0
    n_window = 0
    n_resolved_window = 0

    with args.csv.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            # Term
            try:
                term = int(float(row.get("Term") or 0))
            except ValueError:
                continue
            if term != 36:
                continue

            listed = parse_date(row.get("ListingCreationDate") or "")
            if listed is None or listed < t0 or listed >= t1:
                continue

            rating = (row.get("ProsperRating (Alpha)") or "").strip()
            if rating not in GRADE_ORDER:
                continue

            n_window += 1
            status = (row.get("LoanStatus") or "").strip()
            if status not in RESOLVED:
                continue
            n_resolved_window += 1

            # First-time: TotalProsperLoans empty / null
            tpl = (row.get("TotalProsperLoans") or "").strip()
            is_first = tpl == ""
            btype = "first" if is_first else "repeat"

            try:
                rate = float(row.get("BorrowerRate") or 0.0)
            except ValueError:
                rate = 0.0

            key = (btype, rating)
            cells[key]["n"] += 1
            cells[key]["defaults"] += int(is_default(status))
            cells[key]["rate_sum"] += rate

    print(f"Rows in file:           {n_total} (expected {EXPECTED_N_ROWS})")
    print(f"36m + rating in window: {n_window}")
    print(f"Resolved in window:     {n_resolved_window}")

    # ---- write cells ----
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells_path = args.out_dir / "calibration_cells.csv"
    with cells_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "borrower_type",
                "grade",
                "n",
                "defaults",
                "default_rate",
                "mean_borrower_rate",
                "wilson_low",
                "wilson_high",
            ]
        )
        n_first = n_repeat = 0
        def_first = def_repeat = 0
        for btype in ("first", "repeat"):
            for g in GRADE_ORDER:
                c = cells[(btype, g)]
                n = c["n"]
                d = c["defaults"]
                dr = d / n if n else 0.0
                mr = c["rate_sum"] / n if n else 0.0
                # Wilson 95% interval
                if n > 0:
                    z = 1.96
                    ph = dr
                    denom = 1 + z * z / n
                    centre = ph + z * z / (2 * n)
                    margin = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5)
                    lo = max(0.0, (centre - margin) / denom)
                    hi = min(1.0, (centre + margin) / denom)
                else:
                    lo = hi = 0.0
                w.writerow(
                    [
                        btype,
                        g,
                        n,
                        d,
                        f"{dr:.6f}",
                        f"{mr:.6f}",
                        f"{lo:.6f}",
                        f"{hi:.6f}",
                    ]
                )
                if btype == "first":
                    n_first += n
                    def_first += d
                else:
                    n_repeat += n
                    def_repeat += d

    dr_f = def_first / n_first if n_first else 0.0
    dr_r = def_repeat / n_repeat if n_repeat else 0.0
    ratio = dr_f / dr_r if dr_r else float("nan")

    summary = {
        "source_file": str(args.csv),
        "sha256": digest,
        "sha256_expected": EXPECTED_SHA256,
        "sha256_match": digest == EXPECTED_SHA256,
        "n_rows_file": n_total,
        "n_resolved_window": n_resolved_window,
        "n_first": n_first,
        "n_repeat": n_repeat,
        "share_first_time": n_first / (n_first + n_repeat) if (n_first + n_repeat) else None,
        "default_first": dr_f,
        "default_repeat": dr_r,
        "ratio_first_repeat": ratio,
        "lgd": 0.63,
        "window": "2009-07-01 .. 2011-02-28",
        "term_months": 36,
        "resolved_statuses": sorted(RESOLVED),
    }
    summary_path = args.out_dir / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # bootstrap ratio CI (loan-level)
    import random

    first_flags = []
    for btype in ("first", "repeat"):
        for g in GRADE_ORDER:
            c = cells[(btype, g)]
            first_flags.extend(
                [(btype == "first", True)] * c["defaults"]
                + [(btype == "first", False)] * (c["n"] - c["defaults"])
            )
    rng = random.Random(0)
    ratios = []
    for _ in range(2000):
        sample = [first_flags[rng.randrange(len(first_flags))] for _ in range(len(first_flags))]
        nf = sum(1 for is_f, _ in sample if is_f)
        nr = len(sample) - nf
        df = sum(1 for is_f, dec in sample if is_f and dec)
        dr = sum(1 for is_f, dec in sample if (not is_f) and dec)
        if nr and nf and dr:
            ratios.append((df / nf) / (dr / nr))
    ratios.sort()
    if ratios:
        summary["ratio_ci_low"] = ratios[int(0.025 * len(ratios))]
        summary["ratio_ci_high"] = ratios[int(0.975 * len(ratios))]
        summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Wrote {cells_path}")
    print(f"Wrote {summary_path}")
    print(
        f"First-time: n={n_first} default={dr_f:.4f} | "
        f"Repeat: n={n_repeat} default={dr_r:.4f} | ratio={ratio:.3f}"
    )
    if "ratio_ci_low" in summary:
        print(
            f"Ratio 95% bootstrap CI: [{summary['ratio_ci_low']:.3f}, {summary['ratio_ci_high']:.3f}]"
        )


if __name__ == "__main__":
    main()
