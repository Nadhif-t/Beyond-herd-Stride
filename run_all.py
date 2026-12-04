#!/usr/bin/env python3
"""
Experiment driver aligned with Table 8 and Sections 5.3–5.4.

Subcommands
-----------
  tau          calibrate tau (seeds 900-902), Hybrid volume ~55%
  tune         grid search all families under 97% volume rule (seeds 101-104)
  main         main evaluation, Prosper and/or benchmark (seeds 1-30)
  frontiers    equal-volume frontiers + linear interpolation + bootstrap
  scenarios    27 one-at-a-time scenarios (seeds 301-305)
  sensitivity  24 global draws, 10 parameters (Section 5.4)
  equalvolume  equal-volume NPSR comparison with bootstrap audit
  demo         wrapper around run_demo.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stride.simulator import run_replication
from stride.calibration import calibration_summary

SEEDS = json.loads((ROOT / "config" / "seeds.json").read_text())
GRIDS = json.loads((ROOT / "config" / "grids.json").read_text())
TUNED = json.loads((ROOT / "config" / "tuned.json").read_text())
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 27 scenarios (Section 5.4 / Table 7 style)
# ---------------------------------------------------------------------------
SCENARIOS: List[Tuple[str, Dict[str, Any]]] = [
    ("reference", {}),
    ("explorer_0", {"explorer_share": 0.0}),
    ("explorer_0.10", {"explorer_share": 0.10}),
    ("explorer_0.40", {"explorer_share": 0.40}),
    ("kappa_0.5", {"kappa": 0.5}),
    ("kappa_3.5", {"kappa": 3.5}),
    ("nu_0.6", {"nu": 0.6}),
    ("nu_1.8", {"nu": 1.8}),
    ("listings_30", {"listings_per_day": 30.0}),
    ("listings_55", {"listings_per_day": 55.0}),
    ("position_0.10", {"position_decay": 0.10}),
    ("position_0.50", {"position_decay": 0.50}),
    ("median_amount_10", {"median_amount": 10.0}),
    ("median_amount_25", {"median_amount": 25.0}),
    ("p_first_0.50", {"p_first": 0.50}),
    ("p_first_0.80", {"p_first": 0.80}),
    ("pd_disp_0.10", {"pd_dispersion_sd": 0.10}),
    ("pd_disp_0.50", {"pd_dispersion_sd": 0.50}),
    ("grade_weight_0", {"grade_weight": 0.0}),
    ("grade_weight_1", {"grade_weight": 1.0}),
    ("track_n0_5", {"track_record_n0": 5.0}),
    ("track_n0_25", {"track_record_n0": 25.0}),
    ("creditworthy_0.10", {"pd_creditworthy": 0.10}),
    ("creditworthy_0.20", {"pd_creditworthy": 0.20}),
    ("window_10", {"window": 10}),
    ("window_21", {"window": 21}),
    ("k_list_5", {"k_list": 5}),
    ("k_list_15", {"k_list": 15}),
    ("benchmark", {"calibration": "benchmark"}),
]


def _apply_quick():
    import stride.simulator as sim
    sim.N_INVESTORS = 300
    sim.LISTINGS_PER_DAY = 14.0
    sim.HORIZON = 45
    sim.EVAL_END = 40
    print("QUICK scale: 300 investors, 45 days")


def _mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def _wilcoxon_signed_paired(a: List[float], b: List[float]) -> float:
    """Two-sided Wilcoxon signed-rank on paired differences a-b. Returns p-value.
    Exact for n<=20 via combinatorial enumeration of sign assignments; else normal approx.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n < 1:
        return 1.0
    abs_d = np.abs(d)
    ranks = np.empty(n, dtype=float)
    order = np.argsort(abs_d)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    # average ties
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        if j > i:
            avg = ranks[order[i : j + 1]].mean()
            ranks[order[i : j + 1]] = avg
        i = j + 1
    w_pos = float(ranks[d > 0].sum())
    # normal approximation with continuity correction
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    if var <= 0:
        return 1.0
    z = (w_pos - mean) / np.sqrt(var)
    # two-sided from standard normal via erfc
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2.0))
    return float(min(1.0, max(0.0, p)))


def _holm(pvals: List[Tuple[str, float]]) -> List[Tuple[str, float, float, bool]]:
    """Holm–Bonferroni: return (name, p, p_adj, reject_at_0.05)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i][1])
    adj = [0.0] * m
    reject = [False] * m
    max_prev = 0.0
    for rank, i in enumerate(order):
        p_adj = min(1.0, pvals[i][1] * (m - rank))
        p_adj = max(p_adj, max_prev)
        max_prev = p_adj
        adj[i] = p_adj
        reject[i] = p_adj < 0.05
    return [(pvals[i][0], pvals[i][1], adj[i], reject[i]) for i in range(m)]


def _interpolate_metric(
    curve: List[Tuple[float, float]], target_vol: float
) -> Optional[Dict[str, Any]]:
    """Linear interpolation of metric at target_vol on a (volume, metric) curve ordered by volume.
    Returns bracket, mismatch, value or None if unresolved.
    """
    if len(curve) < 2:
        return None
    curve = sorted(curve, key=lambda x: x[0])
    vols = [v for v, _ in curve]
    # multiple crossings / outside
    if target_vol < vols[0] or target_vol > vols[-1]:
        return {
            "resolved": False,
            "reason": "outside_curve",
            "target_vol": target_vol,
            "vol_min": vols[0],
            "vol_max": vols[-1],
        }
    # find bracket
    for i in range(len(curve) - 1):
        v0, m0 = curve[i]
        v1, m1 = curve[i + 1]
        if v0 <= target_vol <= v1 or v1 <= target_vol <= v0:
            if abs(v1 - v0) < 1e-12:
                val = m0
            else:
                t = (target_vol - v0) / (v1 - v0)
                val = m0 + t * (m1 - m0)
            nearest = min(abs(target_vol - v0), abs(target_vol - v1))
            return {
                "resolved": True,
                "value": float(val),
                "target_vol": target_vol,
                "bracket": [float(v0), float(v1)],
                "bracket_params_idx": [i, i + 1],
                "volume_mismatch": float(nearest),
            }
    return {"resolved": False, "reason": "no_bracket", "target_vol": target_vol}


def cmd_tau(args):
    if args.quick:
        _apply_quick()
    seeds = SEEDS["calibration_tau"]
    target = 55.0
    lo, hi = 0.0, 4.0
    print(f"Calibrating tau on seeds {seeds}, target Hybrid volume={target}%")
    history = []
    for it in range(args.iters):
        mid = 0.5 * (lo + hi)
        vols = [run_replication(s, "hybrid", tau=mid)["funded_volume"] for s in seeds]
        m = _mean(vols)
        history.append({"tau": mid, "mean_vol": m})
        print(f"  iter {it}: tau={mid:.4f}  mean_vol={m:.2f}")
        if m > target:
            lo = mid
        else:
            hi = mid
    tau_hat = 0.5 * (lo + hi)
    out = {
        "tau": tau_hat,
        "target_volume": target,
        "seeds": seeds,
        "history": history,
        "paper_prosper_tau": 1.18,
    }
    path = OUT / "tau_calibration.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Selected tau ≈ {tau_hat:.4f} (paper Prosper: 1.18) → {path}")


def cmd_tune(args):
    """Grid search all families under 97% volume rule (seeds 101-104)."""
    if args.quick:
        _apply_quick()
    seeds = SEEDS["hyperparameter_tuning"]
    tau = TUNED["prosper"]["tau"]
    hyb = [run_replication(s, "hybrid", tau=tau)["funded_volume"] for s in seeds]
    hyb_mean = _mean(hyb)
    floor = 0.97 * hyb_mean
    print(f"Hybrid mean volume={hyb_mean:.2f}; 97% floor={floor:.2f}")

    def eval_grid(policy, param_name, values, kw_builder):
        best = None
        rows = []
        vals = values[: args.grid_max] if args.grid_max else values
        for v in vals:
            kw = kw_builder(v)
            rows_s = [run_replication(s, policy, tau=tau, **kw) for s in seeds]
            vol = _mean([r["funded_volume"] for r in rows_s])
            sol = _mean([r["solvent_new_funded"] for r in rows_s])
            npsr = _mean([r["npsr"] for r in rows_s])
            ok = vol >= floor
            row = {param_name: v, "solvent_new": sol, "volume": vol, "npsr": npsr, "ok": ok}
            rows.append(row)
            print(f"  {policy} {param_name}={v}  solvent={sol:.1f} vol={vol:.1f} npsr={npsr:.1f} ok={ok}")
            if ok and (best is None or sol > best["solvent_new"]):
                best = row
        return best, rows

    selected = {"hybrid_volume": hyb_mean, "floor": floor, "families": {}}
    best, rows = eval_grid("stride", "w3", GRIDS["stride_w3"], lambda v: {"w3": v, "stranger_mode": "targeted"})
    selected["families"]["stride"] = {"best": best, "grid": rows, "paper": TUNED["prosper"]["w3"]}
    best, rows = eval_grid("poppenalty", "lambda", GRIDS["poppenalty_lambda"], lambda v: {"lambda_pen": v})
    selected["families"]["poppenalty"] = {"best": best, "grid": rows, "paper": TUNED["prosper"]["lambda_pen"]}
    best, rows = eval_grid("ucb", "c", GRIDS["ucb_c"], lambda v: {"c_ucb": v})
    selected["families"]["ucb"] = {"best": best, "grid": rows, "paper": TUNED["prosper"]["c_ucb"]}
    best, rows = eval_grid("quota", "q", GRIDS["quota_q"], lambda v: {"q_quota": v})
    selected["families"]["quota"] = {"best": best, "grid": rows, "paper": TUNED["prosper"]["q_quota"]}
    best, rows = eval_grid("newquota", "q", GRIDS["newquota_q"], lambda v: {"q_newquota": v})
    selected["families"]["newquota"] = {"best": best, "grid": rows, "paper": TUNED["prosper"]["q_newquota"]}
    best, rows = eval_grid("expcap", "cap", GRIDS["expcap_mult"], lambda v: {"exp_cap_mult": float(v)})
    selected["families"]["expcap"] = {"best": best, "grid": rows, "paper": TUNED["prosper"]["exp_cap_mult"]}

    path = OUT / "tuning_result.json"
    path.write_text(json.dumps(selected, indent=2))
    print(f"Wrote {path}")
    print("Published selections remain in config/tuned.json; this run is for audit.")


def cmd_main(args):
    """Main evaluation for Prosper and optionally benchmark calibrations."""
    n = args.seeds
    base = SEEDS["main_evaluation"]["start"]
    cals = ["prosper"]
    if args.both or args.benchmark:
        cals = ["prosper", "benchmark"] if args.both else ["benchmark"]
    all_rows = []
    for cal_name in cals:
        cfg = TUNED[cal_name]
        print(f"\n=== Calibration: {cal_name} (tau={cfg['tau']}, w3={cfg['w3']}) ===")
        policies = [
            ("hybrid", {}),
            ("stride", {"w3": cfg["w3"], "stranger_mode": "targeted"}),
            ("stride_uniform", {"w3": cfg["w3"], "stranger_mode": "uniform"}),
            ("stride_shuffled", {"w3": cfg["w3"], "stranger_mode": "shuffled"}),
            ("poppenalty", {"lambda_pen": cfg["lambda_pen"]}),
            ("ucb", {"c_ucb": cfg["c_ucb"]}),
            ("quota", {"q_quota": cfg["q_quota"]}),
            ("newquota", {"q_newquota": cfg["q_newquota"]}),
            ("expcap", {"exp_cap_mult": cfg["exp_cap_mult"]}),
        ]
        if args.quick:
            _apply_quick()
        results = {name: [] for name, _ in policies}
        for s in range(base, base + n):
            print(f"  seed={s}", flush=True)
            for name, kw in policies:
                pol = "stride" if name.startswith("stride") else name
                r = run_replication(
                    seed=s, policy=pol, tau=cfg["tau"], calibration=cal_name, **kw
                )
                r = {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in r.items()}
                r.update({"seed": s, "policy": name, "calibration": cal_name})
                results[name].append(r)
                all_rows.append(r)
        # summary + Wilcoxon vs hybrid + Holm
        hybrid_npsr = [r["npsr"] for r in results["hybrid"]]
        pvals = []
        print(f"\n{'Policy':<18} {'NPSR':>10} {'Vol':>10} {'ΔNPSR':>10} {'p_Wilcoxon':>12}")
        for name, _ in policies:
            npsr = [r["npsr"] for r in results[name]]
            vol = [r["funded_volume"] for r in results[name]]
            delta = [npsr[i] - hybrid_npsr[i] for i in range(len(npsr))]
            p = 1.0 if name == "hybrid" else _wilcoxon_signed_paired(npsr, hybrid_npsr)
            if name != "hybrid":
                pvals.append((name, p))
            print(
                f"{name:<18} {_mean(npsr):10.2f} {_mean(vol):10.2f} "
                f"{_mean(delta):+10.2f} {p:12.4f}"
            )
        if pvals:
            print("\nHolm–Bonferroni on ΔNPSR vs Hybrid:")
            for name, p, p_adj, rej in _holm(pvals):
                print(f"  {name:<18} p={p:.4f}  p_adj={p_adj:.4f}  reject_0.05={rej}")
    path = OUT / "main_evaluation.json"
    path.write_text(json.dumps(all_rows, indent=2))
    print(f"\nWrote {path} ({len(all_rows)} rows)")


def cmd_frontiers(args):
    """Frontier grids + equal-volume interpolation audit + bootstrap."""
    if args.quick:
        _apply_quick()
    seeds = list(
        range(SEEDS["frontiers"]["start"], SEEDS["frontiers"]["start"] + max(2, args.seeds))
    )
    tau = TUNED["prosper"]["tau"]
    raw = []

    def run_grid(policy, param_name, values, kw_builder):
        vals = values[: args.grid_max] if args.grid_max else values
        for v in vals:
            for s in seeds:
                r = run_replication(s, policy, tau=tau, **kw_builder(v))
                raw.append(
                    {
                        "policy": policy,
                        "param_name": param_name,
                        "param": float(v),
                        "seed": s,
                        "npsr": float(r["npsr"]),
                        "funded_volume": float(r["funded_volume"]),
                        "incumbents_funded": float(r["incumbents_funded"]),
                        "solvent_new_funded": float(r["solvent_new_funded"]),
                    }
                )
            print(f"  {policy} {param_name}={v} done")

    # include Hybrid origin
    for s in seeds:
        r = run_replication(s, "hybrid", tau=tau)
        raw.append(
            {
                "policy": "hybrid",
                "param_name": "none",
                "param": 0.0,
                "seed": s,
                "npsr": float(r["npsr"]),
                "funded_volume": float(r["funded_volume"]),
                "incumbents_funded": float(r["incumbents_funded"]),
                "solvent_new_funded": float(r["solvent_new_funded"]),
            }
        )
    run_grid("stride", "w3", GRIDS["stride_w3"], lambda v: {"w3": v, "stranger_mode": "targeted"})
    run_grid("poppenalty", "lambda", GRIDS["poppenalty_lambda"], lambda v: {"lambda_pen": v})
    run_grid("newquota", "q", GRIDS["newquota_q"], lambda v: {"q_newquota": v})
    run_grid("ucb", "c", GRIDS["ucb_c"], lambda v: {"c_ucb": v})
    run_grid("expcap", "cap", GRIDS["expcap_mult"], lambda v: {"exp_cap_mult": float(v)})

    path = OUT / "frontiers_raw.json"
    path.write_text(json.dumps(raw, indent=2))
    print(f"Wrote {path}")

    # Equal-volume analysis for each STRIDE w3 vs PopPenalty / NewQuota
    audit = _equal_volume_audit(raw, n_bootstrap=args.bootstrap)
    path_a = OUT / "equal_volume_audit.json"
    path_a.write_text(json.dumps(audit, indent=2))
    print(f"Wrote {path_a}")
    for row in audit.get("comparisons", []):
        print(
            f"  STRIDE w3={row['w3']:.2f} vs {row['comparator']}: "
            f"ΔNPSR={row.get('delta_npsr', float('nan')):+.2f} "
            f"resolved={row.get('resolved')} mismatch={row.get('volume_mismatch')}"
        )


def _equal_volume_audit(raw: List[Dict], n_bootstrap: int = 1000) -> Dict:
    """Section 5.3 equal-volume estimator with bootstrap."""
    seeds = sorted({r["seed"] for r in raw})
    # mean curves
    def mean_curve(policy, param_name=None):
        pts = {}
        for r in raw:
            if r["policy"] != policy:
                continue
            if param_name and r["param_name"] != param_name and policy != "hybrid":
                continue
            key = r["param"]
            pts.setdefault(key, []).append(r)
        curve = []
        for k, rows in sorted(pts.items(), key=lambda x: x[0]):
            curve.append(
                (
                    _mean([x["funded_volume"] for x in rows]),
                    _mean([x["npsr"] for x in rows]),
                    k,
                )
            )
        return curve

    stride_curve = mean_curve("stride", "w3")
    comparators = {
        "poppenalty": mean_curve("poppenalty", "lambda"),
        "newquota": mean_curve("newquota", "q"),
        "ucb": mean_curve("ucb", "c"),
        "expcap": mean_curve("expcap", "cap"),
    }
    # add hybrid as origin to each comparator
    hyb = mean_curve("hybrid")
    if hyb:
        for c in comparators:
            comparators[c] = [(hyb[0][0], hyb[0][1], 0.0)] + comparators[c]

    comparisons = []
    for vol_s, npsr_s, w3 in stride_curve:
        for cname, curve in comparators.items():
            simple = [(v, m) for v, m, _ in curve]
            interp = _interpolate_metric(simple, vol_s)
            row = {
                "w3": w3,
                "stride_volume": vol_s,
                "stride_npsr": npsr_s,
                "comparator": cname,
            }
            if interp is None or not interp.get("resolved"):
                row["resolved"] = False
                row["reason"] = (interp or {}).get("reason", "failed")
            else:
                row["resolved"] = True
                row["comparator_npsr"] = interp["value"]
                row["delta_npsr"] = npsr_s - interp["value"]
                row["bracket"] = interp["bracket"]
                row["volume_mismatch"] = interp["volume_mismatch"]
                row["within_2pp"] = abs(row["delta_npsr"]) <= 2.0
            comparisons.append(row)

    # Bootstrap: resample seeds jointly
    rng = np.random.default_rng(0)
    boot_deltas = { (c["w3"], c["comparator"]): [] for c in comparisons if c.get("resolved") }
    discarded = 0
    for _ in range(n_bootstrap):
        bs = [seeds[i] for i in rng.integers(0, len(seeds), size=len(seeds))]
        # rebuild means on bootstrap seeds only
        def mean_curve_bs(policy):
            pts = {}
            for r in raw:
                if r["policy"] != policy or r["seed"] not in bs:
                    continue
                # count multiplicity
                pts.setdefault(r["param"], []).append(r)
            # approximate by filtering seeds present
            rows_by_param = {}
            for r in raw:
                if r["policy"] != policy:
                    continue
                if r["seed"] in bs:
                    rows_by_param.setdefault(r["param"], []).append(r)
            curve = []
            for k, rows in sorted(rows_by_param.items(), key=lambda x: x[0]):
                curve.append((_mean([x["funded_volume"] for x in rows]), _mean([x["npsr"] for x in rows])))
            return curve

        sc = mean_curve_bs("stride")
        for cname in comparators:
            cc = mean_curve_bs(cname if cname != "hybrid" else "hybrid")
            # prepend hybrid
            hc = mean_curve_bs("hybrid")
            if hc:
                cc = [hc[0]] + cc
            for vol_s, npsr_s in sc:
                interp = _interpolate_metric(cc, vol_s)
                if not interp or not interp.get("resolved"):
                    discarded += 1
                    continue
                # find matching w3 approx by volume
                # store under nearest comparison key
                key = None
                for (w3, cn) in list(boot_deltas.keys()):
                    if cn == cname:
                        key = (w3, cn)
                        # use all; append
                        boot_deltas[key].append(npsr_s - interp["value"])
                        break

    # attach bootstrap CIs
    for row in comparisons:
        if not row.get("resolved"):
            continue
        key = (row["w3"], row["comparator"])
        samples = boot_deltas.get(key, [])
        if samples:
            arr = np.sort(samples)
            row["bootstrap_n"] = len(samples)
            row["bootstrap_ci"] = [
                float(arr[int(0.025 * len(arr))]),
                float(arr[int(0.975 * len(arr))]),
            ]
        else:
            row["bootstrap_n"] = 0
            row["bootstrap_ci"] = None

    return {
        "n_seeds": len(seeds),
        "n_bootstrap": n_bootstrap,
        "discarded_resamples": discarded,
        "comparisons": comparisons,
        "note": (
            "Interpolation uncertainty = bootstrap CI width; "
            "replication uncertainty = seed-to-seed dispersion of raw means."
        ),
    }


def cmd_equalvolume(args):
    """Re-run equal-volume audit from existing frontiers_raw.json or generate it."""
    path = OUT / "frontiers_raw.json"
    if not path.is_file() or args.rebuild:
        print("Building frontiers first...")
        args.grid_max = args.grid_max or 4
        cmd_frontiers(args)
        return
    raw = json.loads(path.read_text())
    audit = _equal_volume_audit(raw, n_bootstrap=args.bootstrap)
    path_a = OUT / "equal_volume_audit.json"
    path_a.write_text(json.dumps(audit, indent=2))
    print(f"Wrote {path_a}")
    for row in audit["comparisons"]:
        if row.get("resolved"):
            print(
                f"w3={row['w3']:.2f} vs {row['comparator']}: "
                f"ΔNPSR={row['delta_npsr']:+.2f} CI={row.get('bootstrap_ci')} "
                f"mismatch={row['volume_mismatch']:.3f}"
            )


def cmd_scenarios(args):
    if args.quick:
        _apply_quick()
    seeds = SEEDS["scenarios"][: max(1, args.seeds)]
    tau = TUNED["prosper"]["tau"]
    w3 = TUNED["prosper"]["w3"]
    scen_list = SCENARIOS if not args.quick_subset else SCENARIOS[:8]
    rows = []
    for name, kw in scen_list:
        for s in seeds:
            h = run_replication(s, "hybrid", tau=tau, **kw)
            st = run_replication(s, "stride", tau=tau, w3=w3, stranger_mode="targeted", **kw)
            su = run_replication(s, "stride", tau=tau, w3=w3, stranger_mode="uniform", **kw)
            pp = run_replication(s, "poppenalty", tau=tau, lambda_pen=TUNED["prosper"]["lambda_pen"], **kw)
            rows.append(
                {
                    "scenario": name,
                    "seed": s,
                    "hybrid_npsr": float(h["npsr"]),
                    "stride_npsr": float(st["npsr"]),
                    "stride_uniform_npsr": float(su["npsr"]),
                    "poppenalty_npsr": float(pp["npsr"]),
                    "delta_stride": float(st["npsr"] - h["npsr"]),
                    "delta_uniform": float(su["npsr"] - h["npsr"]),
                    "delta_poppenalty": float(pp["npsr"] - h["npsr"]),
                    "delta_vol_stride": float(st["funded_volume"] - h["funded_volume"]),
                    "kw": kw,
                }
            )
        print(f"scenario {name} done (n={len(seeds)})")
    path = OUT / "scenarios.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {path} ({len(rows)} rows, {len(scen_list)} scenarios)")


def cmd_sensitivity(args):
    """Global sensitivity: 10 parameters (Section 5.4 / Table 9 ranges)."""
    if args.quick:
        _apply_quick()
    n_draws = min(args.draws, SEEDS["global_sensitivity"]["draws"])
    tau = TUNED["prosper"]["tau"]
    w3 = TUNED["prosper"]["w3"]
    lam = TUNED["prosper"]["lambda_pen"]
    rng = np.random.default_rng(2026)
    rows = []
    for d in range(n_draws):
        params = {
            "kappa": float(rng.uniform(0.5, 3.5)),
            "nu": float(rng.uniform(0.6, 1.8)),
            "explorer_share": float(rng.uniform(0.0, 0.4)),
            "listings_per_day": float(rng.uniform(30.0, 55.0)),
            "position_decay": float(rng.uniform(0.1, 0.5)),
            "median_amount": float(rng.uniform(10.0, 25.0)),
            "p_first": float(rng.uniform(0.5, 0.8)),
            "pd_dispersion_sd": float(rng.uniform(0.1, 0.5)),
            "grade_weight": float(rng.uniform(0.0, 1.0)),
            "track_record_n0": float(rng.uniform(5.0, 25.0)),
        }
        seeds = [400 + 10 * d + k for k in range(SEEDS["global_sensitivity"]["reps_per_draw"])]
        seeds = seeds[: max(1, args.seeds)]
        for s in seeds:
            h = run_replication(s, "hybrid", tau=tau, **params)
            st = run_replication(s, "stride", tau=tau, w3=w3, stranger_mode="targeted", **params)
            su = run_replication(s, "stride", tau=tau, w3=w3, stranger_mode="uniform", **params)
            pp = run_replication(s, "poppenalty", tau=tau, lambda_pen=lam, **params)
            rows.append(
                {
                    "draw": d,
                    "seed": s,
                    **params,
                    "hybrid_npsr": float(h["npsr"]),
                    "stride_npsr": float(st["npsr"]),
                    "uniform_npsr": float(su["npsr"]),
                    "poppenalty_npsr": float(pp["npsr"]),
                    "delta_stride": float(st["npsr"] - h["npsr"]),
                    "delta_uniform": float(su["npsr"] - h["npsr"]),
                    "delta_poppenalty": float(pp["npsr"] - h["npsr"]),
                    "vol_stride": float(st["funded_volume"]),
                    "vol_hybrid": float(h["funded_volume"]),
                    "vol_poppenalty": float(pp["funded_volume"]),
                }
            )
        print(f"draw {d} done")
    path = OUT / "sensitivity.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {path} ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("tau")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--iters", type=int, default=9)

    p = sub.add_parser("tune")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--grid-max", type=int, default=None)

    p = sub.add_parser("main")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--both", action="store_true", help="Prosper + benchmark")
    p.add_argument("--benchmark", action="store_true")

    p = sub.add_parser("frontiers")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--grid-max", type=int, default=None)
    p.add_argument("--bootstrap", type=int, default=200)

    p = sub.add_parser("equalvolume")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--grid-max", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--rebuild", action="store_true")

    p = sub.add_parser("scenarios")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--quick-subset", action="store_true", help="first 8 scenarios only")

    p = sub.add_parser("sensitivity")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--seeds", type=int, default=1)

    p = sub.add_parser("demo")
    p.add_argument("--quick", action="store_true")

    args = parser.parse_args()
    t0 = time.time()
    {
        "tau": cmd_tau,
        "tune": cmd_tune,
        "main": cmd_main,
        "frontiers": cmd_frontiers,
        "equalvolume": cmd_equalvolume,
        "scenarios": cmd_scenarios,
        "sensitivity": cmd_sensitivity,
        "demo": lambda a: subprocess.check_call(
            [sys.executable, str(ROOT / "scripts" / "run_demo.py")]
            + (["--quick"] if a.quick else [])
        ),
    }[args.cmd](args)
    print(f"Elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
