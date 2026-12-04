#!/usr/bin/env python3
"""
Main comparison runner (Table 3 / Table 4 style).

Uses published hyper-parameters from config/tuned.json (tau=1.18, w3=0.20, ...).
All 13 policy variants of the main evaluation can be selected.

Usage
-----
    python scripts/run_demo.py --seeds 5
    python scripts/run_demo.py --quick --seeds 2
    python scripts/run_demo.py --policies hybrid,stride,stride_uniform,stride_shuffled,poppenalty,newquota,ucb,quota,expcap
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stride.simulator import run_replication
from stride.calibration import calibration_summary

TUNED = json.loads((ROOT / "config" / "tuned.json").read_text())["prosper"]

ALL_POLICIES = [
    ("hybrid", {}),
    ("stride", {"w3": TUNED["w3"], "stranger_mode": "targeted"}),
    ("stride_uniform", {"w3": TUNED["w3"], "stranger_mode": "uniform"}),
    ("stride_shuffled", {"w3": TUNED["w3"], "stranger_mode": "shuffled"}),
    ("poppenalty", {"lambda_pen": TUNED["lambda_pen"]}),
    ("ucb", {"c_ucb": TUNED["c_ucb"]}),
    ("quota", {"q_quota": TUNED["q_quota"]}),
    ("newquota", {"q_newquota": TUNED["q_newquota"]}),
    ("expcap", {"exp_cap_mult": TUNED["exp_cap_mult"]}),
]


def mean_ci(xs, z=1.96):
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = xs.mean()
    se = xs.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return float(m), float(z * se)


def main():
    parser = argparse.ArgumentParser(description="STRIDE marketplace — main comparison")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=1)
    parser.add_argument("--w3", type=float, default=TUNED["w3"], help="STRIDE w3 (paper: 0.20)")
    parser.add_argument("--tau", type=float, default=TUNED["tau"], help="capital scarcity (paper: 1.18)")
    parser.add_argument("--lambda-pen", type=float, default=TUNED["lambda_pen"])
    parser.add_argument("--quick", action="store_true", help="reduced market for smoke tests")
    parser.add_argument(
        "--policies",
        type=str,
        default="hybrid,stride,stride_uniform,stride_shuffled,poppenalty,newquota,ucb,quota,expcap",
        help="comma-separated policy names",
    )
    args = parser.parse_args()

    print("=" * 64)
    print("STRIDE marketplace simulator — Table 9 reference implementation")
    print("=" * 64)
    print("Published defaults: tau={tau}, w3={w3}, lambda={lam}".format(
        tau=args.tau, w3=args.w3, lam=args.lambda_pen
    ))
    print("Calibration targets (loan side):")
    for k, v in calibration_summary().items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print()

    if args.quick:
        import stride.simulator as sim
        sim.N_INVESTORS = 300
        sim.LISTINGS_PER_DAY = 14.0
        sim.HORIZON = 45
        sim.EVAL_END = 40
        print("QUICK mode: 300 investors, 45 days (not paper scale)\n")

    want = {x.strip() for x in args.policies.split(",") if x.strip()}
    policies = []
    for name, kw in ALL_POLICIES:
        if name not in want:
            continue
        kw = dict(kw)
        if name.startswith("stride"):
            kw["w3"] = args.w3
        if name == "poppenalty":
            kw["lambda_pen"] = args.lambda_pen
        policies.append((name, kw))

    seeds = list(range(args.base_seed, args.base_seed + args.seeds))
    results = {name: [] for name, _ in policies}

    t0 = time.time()
    for s in seeds:
        print(f"Replication seed={s} ...", flush=True)
        for name, kw in policies:
            pol = "stride" if name.startswith("stride") else name
            res = run_replication(seed=s, policy=pol, tau=args.tau, **kw)
            results[name].append(res)
            print(
                f"  {name:16s}  NPSR={res['npsr']:5.1f}  "
                f"Vol={res['funded_volume']:5.1f}  "
                f"Inc={res['incumbents_funded']:5.1f}  "
                f"SolventNew={res['solvent_new_funded']:5.1f}"
            )
    print(f"\nDone in {time.time() - t0:.1f}s\n")

    metrics = [
        "npsr",
        "solvent_new_funded",
        "funded_volume",
        "incumbents_funded",
        "net_return",
        "idle_capital",
    ]
    print(f"{'Policy':<18} " + " ".join(f"{m:>14}" for m in metrics))
    print("-" * (18 + 15 * len(metrics)))
    for name, _ in policies:
        row = []
        for m in metrics:
            vals = [r[m] for r in results[name]]
            mu, half = mean_ci(vals)
            row.append(f"{mu:5.1f}±{half:4.1f}")
        print(f"{name:<18} " + " ".join(f"{x:>14}" for x in row))

    if "hybrid" in results and results["hybrid"]:
        print("\nPaired differences vs Hybrid (pp):")
        print(f"{'Policy':<18} {'ΔNPSR':>12} {'ΔVolume':>12} {'ΔIncumbents':>12}")
        hybrid = results["hybrid"]
        for name, _ in policies:
            if name == "hybrid":
                continue
            d_npsr = [results[name][i]["npsr"] - hybrid[i]["npsr"] for i in range(len(seeds))]
            d_vol = [results[name][i]["funded_volume"] - hybrid[i]["funded_volume"] for i in range(len(seeds))]
            d_inc = [
                results[name][i]["incumbents_funded"] - hybrid[i]["incumbents_funded"]
                for i in range(len(seeds))
            ]
            mn, hn = mean_ci(d_npsr)
            mv, hv = mean_ci(d_vol)
            mi, hi = mean_ci(d_inc)
            print(f"{name:<18} {mn:+5.1f}±{hn:4.1f}  {mv:+5.1f}±{hv:4.1f}  {mi:+5.1f}±{hi:4.1f}")

    print("\nDefaults follow config/tuned.json (paper Section 5.1).")
    print("Paper Table 4 (evaluation seeds): Hybrid NPSR 50.8, STRIDE 66.5 (Δ +15.7), volume 55.3 → 53.5.")


if __name__ == "__main__":
    main()
