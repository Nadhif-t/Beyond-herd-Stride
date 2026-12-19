"""
Metrics calculation, Holm multiple-testing adjustment, and equal-volume frontier interpolation
(Section 5.2, Section 5.3, and Table 9 specification).
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests


def compute_replication_metrics(df: pd.DataFrame) -> Dict[str, float]:
    first = df[df["is_first_time"]]
    inc = df[~df["is_first_time"]]
    solv_first = first[first["is_creditworthy"]]
    funded_df = df[df["funded"]]

    npsr = float(first["funded"].mean()) * 100.0 if len(first) > 0 else 0.0
    solv_new_funded = (
        float(solv_first.loc[solv_first["funded"], "m_tickets"].sum() / solv_first["m_tickets"].sum()) * 100.0
        if solv_first["m_tickets"].sum() > 0 else 0.0
    )
    funded_vol = float(funded_df["m_tickets"].sum() / df["m_tickets"].sum()) * 100.0
    inc_funded = float(inc["funded"].mean()) * 100.0 if len(inc) > 0 else 0.0

    if funded_df["m_tickets"].sum() > 0:
        w = funded_df["m_tickets"].to_numpy(dtype=float)
        net_return = float(np.average(funded_df["net_return"], weights=w)) * 100.0
        loss_rate = float(np.average(funded_df["expected_loss"], weights=w)) * 100.0
    else:
        net_return = 0.0
        loss_rate = 0.0

    tot_cap_days = float(df["total_cap_days"].sum())
    idle_capital = float(df["locked_cap_days"].sum() / tot_cap_days) * 100.0 if tot_cap_days > 0 else 0.0

    # Exposure / funded-ticket Gini across evaluation listings
    x = np.sort(np.where(df["funded"], df["m_tickets"], 0).astype(float))
    n = len(x)
    gini = float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1) / n) if np.sum(x) > 0 else 0.0

    imp_all = float(df["imp_total"].sum()); imp_y = float(df["imp_young"].sum())
    nf, ni = max(1, len(first)), max(1, len(inc))
    return {
        "imp_share_first": float(first["imp_total"].sum() / imp_all) * 100.0 if imp_all > 0 else 0.0,
        "imp_young_share_first": float(first["imp_young"].sum() / imp_y) * 100.0 if imp_y > 0 else 0.0,
        "imp_per_first": float(first["imp_total"].sum() / nf),
        "imp_per_inc": float(inc["imp_total"].sum() / ni),
        "imp_young_per_first": float(first["imp_young"].sum() / nf),
        "imp_young_per_inc": float(inc["imp_young"].sum() / ni),
        "n_first": float(len(first)), "n_inc": float(len(inc)),
        "NPSR": npsr,
        "solvent_new_funded": solv_new_funded,
        "funded_volume": funded_vol,
        "incumbents_funded": inc_funded,
        "net_return": net_return,
        "loss_rate": loss_rate,
        "idle_capital": idle_capital,
        "exposure_gini": gini,
    }


def paired_comparison_table(
    policy_metrics: Dict[str, pd.DataFrame],
    reference_policy: str = "Hybrid",
    metrics: List[str] = None,
) -> pd.DataFrame:
    if metrics is None:
        metrics = [
            "NPSR", "solvent_new_funded", "funded_volume",
            "incumbents_funded", "net_return", "loss_rate", "idle_capital"
        ]
    ref_df = policy_metrics[reference_policy]
    rows = []
    raw_pvals = []

    for pol, df in policy_metrics.items():
        if pol == reference_policy:
            continue
        for m in metrics:
            diff = df[m].to_numpy() - ref_df[m].to_numpy()
            mean_d = float(np.mean(diff))
            se_d = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
            t_stat, p_val = ttest_rel(df[m], ref_df[m])
            try:
                _, w_pval = wilcoxon(diff)
            except ValueError:
                w_pval = 1.0
            rows.append({
                "policy": pol,
                "metric": m,
                "mean_diff": mean_d,
                "ci95_half": 1.96 * se_d,
                "p_raw": float(p_val),
                "p_wilcoxon": float(w_pval),
            })
            raw_pvals.append(float(p_val))

    out = pd.DataFrame(rows)
    if len(out) > 0:
        _, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
        out["p_holm"] = p_holm
        out["significant_holm"] = out["p_holm"] < 0.05
    return out


def _interpolate_curve_at_volume(vols, vals, params, target_vol):
    """Linear interpolation of the comparator mean curve ordered by volume.
    Returns (value, valid, audit) ; audit holds the bracket (parameters and volumes) and the number of crossings."""
    order = np.argsort(vols)
    v_s, y_s, p_s = vols[order], vals[order], np.asarray(params)[order]
    audit = {"bracket_lo": np.nan, "bracket_hi": np.nan, "vol_lo": np.nan, "vol_hi": np.nan, "crossings": 0}
    if target_vol < v_s[0] or target_vol > v_s[-1]:
        return np.nan, False, audit
    cross = np.where((v_s[:-1] <= target_vol) & (v_s[1:] >= target_vol))[0]
    audit["crossings"] = int(len(cross))
    if len(cross) >= 1:
        k = cross[0]
        audit.update(bracket_lo=float(p_s[k]), bracket_hi=float(p_s[k + 1]), vol_lo=float(v_s[k]), vol_hi=float(v_s[k + 1]))
    if len(cross) != 1:
        return np.nan, False, audit
    return float(np.interp(target_vol, v_s, y_s)), True, audit


def interpolation_error(comp_grid_reps, metric="NPSR"):
    """Leave-one-out interpolation error of the comparator curve: each interior grid point is predicted by
    linear interpolation between its two neighbours (ordered by volume). Returns RMS and max abs error (pp)."""
    params = sorted(comp_grid_reps.keys())
    v = np.array([comp_grid_reps[p]["funded_volume"].mean() for p in params])
    y = np.array([comp_grid_reps[p][metric].mean() for p in params])
    o = np.argsort(v); v, y = v[o], y[o]
    errs = []
    for k in range(1, len(v) - 1):
        errs.append(np.interp(v[k], [v[k - 1], v[k + 1]], [y[k - 1], y[k + 1]]) - y[k])
    errs = np.array(errs)
    if len(errs) == 0:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(errs ** 2))), float(np.max(np.abs(errs)))


def equal_volume_bootstrap(stride_reps, comp_grid_reps, metric="NPSR", n_boot=1000, seed=0, margin_pp=2.0, margin_check_pp=1.0):
    """STRIDE operating point versus a comparator curve at equal funded volume.
    Replication indices are resampled jointly for all policies and settings and the interpolation is repeated
    inside every resample. Returns the point estimate, percentile interval, the interpolation bracket, the
    volume mismatch, the number of discarded resamples, and the verdicts at the main and check margins."""
    n_reps = len(stride_reps)
    grid_params = sorted(comp_grid_reps.keys())
    target_vol = float(stride_reps["funded_volume"].mean())
    stride_val = float(stride_reps[metric].mean())
    comp_vols = np.array([comp_grid_reps[p]["funded_volume"].mean() for p in grid_params])
    comp_vals = np.array([comp_grid_reps[p][metric].mean() for p in grid_params])
    interp_val, valid, audit = _interpolate_curve_at_volume(comp_vols, comp_vals, grid_params, target_vol)
    point_diff = stride_val - interp_val if valid else np.nan
    mismatch = float(np.min(np.abs(comp_vols - target_vol)))
    rms, mx = interpolation_error(comp_grid_reps, metric)
    sv = stride_reps["funded_volume"].to_numpy(); sy = stride_reps[metric].to_numpy()
    cv = {p: comp_grid_reps[p]["funded_volume"].to_numpy() for p in grid_params}
    cy = {p: comp_grid_reps[p][metric].to_numpy() for p in grid_params}
    rng = np.random.default_rng(seed)
    boot, discarded = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, n_reps, size=n_reps)
        c_v = np.array([cv[p][idx].mean() for p in grid_params]); c_y = np.array([cy[p][idx].mean() for p in grid_params])
        iv, ok, _ = _interpolate_curve_at_volume(c_v, c_y, grid_params, float(sv[idx].mean()))
        if ok:
            boot.append(float(sy[idx].mean()) - iv)
        else:
            discarded += 1
    out = {"target_volume": target_vol, "point_diff": point_diff, "stride_value": stride_val, "interp_value": interp_val,
           "bracket_lo": audit["bracket_lo"], "bracket_hi": audit["bracket_hi"], "vol_lo": audit["vol_lo"], "vol_hi": audit["vol_hi"],
           "crossings": audit["crossings"], "volume_mismatch": mismatch,
           "n_boot": n_boot, "discarded_resamples": discarded, "interp_rms_error": rms, "interp_max_error": mx}
    if len(boot) < 50 or not valid:
        out.update(valid=False, ci95_low=np.nan, ci95_high=np.nan, verdict="Unresolved (no valid interpolation)")
        return out
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    out.update(valid=True, ci95_low=lo, ci95_high=hi, verdict=verdict(lo, hi, margin_pp), verdict_check=verdict(lo, hi, margin_check_pp))
    return out


def verdict(lo, hi, m):
    if lo >= -m and hi <= m:
        return "similar"
    if lo > m or hi < -m:
        return "different"
    return "unresolved"
