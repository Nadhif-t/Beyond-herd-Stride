"""
Calibration and preprocessing script for the Prosper loan dataset (prosperLoanData.csv).
Filters 36-month resolved loans listed between July 2009 and February 2011 (n = 8,676),
computes cell-level default rates, mean borrower rates, 95% Wilson confidence intervals,
loan-size log-standard deviation, loss given default, and loan-level bootstrap CI for the
first-time / repeat default ratio.
"""

import argparse
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm

EXPECTED_SHA256 = "3bccc872f6eb986a8b2ef57c25f14518074279fb09098d8c53689fd5469e6f16"  # mirror used for this study (lines wrapped in quotes)
GRADES = ["AA", "A", "B", "C", "D", "E", "HR"]


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prosper(path: str) -> pd.DataFrame:
    """Read prosperLoanData.csv. Some public mirrors re-save the file with every line wrapped in an extra pair of
    double quotes (inner quotes doubled); such lines are unwrapped before parsing so that both variants load identically."""
    import io
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        first = f.readline()
        f.seek(0)
        if first.startswith('"ListingKey,'):
            lines = []
            for line in f:
                line = line.rstrip("\r\n")
                if line.startswith('"') and line.endswith('"'):
                    line = line[1:-1].replace('""', '"')
                lines.append(line)
            return pd.read_csv(io.StringIO("\n".join(lines)), low_memory=False)
    return pd.read_csv(path, low_memory=False)


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return 0.0, 0.0
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_default_ratio(df_first: pd.DataFrame, df_repeat: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y_first = df_first["is_default"].to_numpy()
    y_repeat = df_repeat["is_default"].to_numpy()
    n1, n2 = len(y_first), len(y_repeat)
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        m1 = y_first[rng.integers(0, n1, size=n1)].mean()
        m2 = y_repeat[rng.integers(0, n2, size=n2)].mean()
        ratios[b] = m1 / m2 if m2 > 0 else np.nan
    return float(np.mean(y_first) / np.mean(y_repeat)), float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def calibrate(data_path: str, out_csv: str = "calibration_cells.csv"):
    digest = compute_sha256(data_path)
    print(f"SHA-256: {digest}")
    if digest != EXPECTED_SHA256:
        print("Warning: SHA-256 differs from the file used in the paper; counts below should still match Table 2.")

    df = load_prosper(data_path)
    df["ListingCreationDate"] = pd.to_datetime(df["ListingCreationDate"], format="ISO8601")

    # Filter: 36-month term, July 2009 to February 2011, valid ProsperRating (Alpha)
    mask_window = (
        (df["Term"] == 36)
        & (df["ListingCreationDate"] >= "2009-07-01")
        & (df["ListingCreationDate"] <= "2011-02-28 23:59:59")
        & (df["ProsperRating (Alpha)"].isin(GRADES))
    )
    sub = df.loc[mask_window].copy()

    # Keep resolved loans only (Completed, Chargedoff, Defaulted)
    resolved_statuses = {"Completed", "Chargedoff", "Defaulted"}
    sub = sub[sub["LoanStatus"].isin(resolved_statuses)].copy()
    sub["is_default"] = sub["LoanStatus"].isin({"Chargedoff", "Defaulted"}).astype(int)
    sub["borrower_type"] = np.where(sub["TotalProsperLoans"].isna(), "first_time", "repeat")

    # Loss given default: net principal loss as a share of the original loan amount, averaged over defaulted loans
    # (= 0.629 on the 1,457 defaults of the calibration window)
    defaults = sub[sub["is_default"] == 1]
    lgd = float((defaults["LP_NetPrincipalLoss"] / defaults["LoanOriginalAmount"]).mean())

    log_sd = float(np.std(np.log(sub["LoanOriginalAmount"]), ddof=1))
    share_first = float((sub["borrower_type"] == "first_time").mean())
    ratio_est, ci_lo, ci_hi = bootstrap_default_ratio(
        sub[sub["borrower_type"] == "first_time"],
        sub[sub["borrower_type"] == "repeat"],
        n_boot=2000,
        seed=0,
    )

    print(f"Resolved loans: {len(sub)} (First-time: {(sub['borrower_type']=='first_time').sum()}, Repeat: {(sub['borrower_type']=='repeat').sum()})")
    print(f"Share first-time: {share_first:.3f} | Log-SD amount: {log_sd:.3f} | LGD: {lgd:.3f}")
    print(f"Default ratio (first/repeat): {ratio_est:.2f} (95% CI: {ci_lo:.2f} - {ci_hi:.2f})")

    rows = []
    for btype in ["first_time", "repeat"]:
        for grade in GRADES:
            cell = sub[(sub["borrower_type"] == btype) & (sub["ProsperRating (Alpha)"] == grade)]
            n = len(cell)
            k = int(cell["is_default"].sum())
            d_rate = k / n if n > 0 else 0.0
            b_rate = float(cell["BorrowerRate"].mean()) if n > 0 else 0.0
            lo, hi = wilson_ci(k, n)
            rows.append({
                "borrower_type": btype,
                "grade": grade,
                "n_loans": n,
                "default_rate": round(d_rate, 6),
                "mean_borrower_rate": round(b_rate, 6),
                "ci_low_95": round(lo, 6),
                "ci_high_95": round(hi, 6),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"Saved cell calibration table to {out_csv}")
    import json
    summary = {"sha256": digest, "n_resolved": int(len(sub)), "n_first_time": int((sub["borrower_type"] == "first_time").sum()),
               "n_repeat": int((sub["borrower_type"] == "repeat").sum()), "share_first_time": round(share_first, 4),
               "default_first_time": round(float(sub.loc[sub.borrower_type == "first_time", "is_default"].mean()), 4),
               "default_repeat": round(float(sub.loc[sub.borrower_type == "repeat", "is_default"].mean()), 4),
               "ratio_first_over_repeat": round(ratio_est, 3), "ratio_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
               "lgd": round(lgd, 4), "n_defaults": int(len(defaults)), "loan_log_sd": round(log_sd, 4),
               "unresolved_share_in_window": round(1 - len(sub) / int(mask_window.sum()), 4)}
    with open(out_csv.replace(".csv", "_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to prosperLoanData.csv")
    parser.add_argument("--out", type=str, default="calibration_cells.csv")
    args = parser.parse_args()
    calibrate(args.data, args.out)
