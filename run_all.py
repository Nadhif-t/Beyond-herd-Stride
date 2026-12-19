"""Master runner. Every mode only *generates runs* (cached in results/cache.jsonl); tables and figures are
produced from the cache by make_tables.py.  Re-run a mode until it prints DONE (it resumes where it stopped).

  python run_all.py --mode calibrate_tau | tune | main | frontiers | mechanisms | scenarios | global | calibration_unc | validation | all
Set STRIDE_BUDGET=<seconds> to stop cleanly after that many seconds (useful on time-limited machines).
"""
import argparse, sys
import numpy as np, pandas as pd
import common
from common import TUNED, SEEDS, SCEN, MECH, run, reps, save_tuned, OutOfTime, global_seeds
from evaluation import paired_comparison_table

TARGET_VOLUME = 55.0   # percent of listed volume funded by Hybrid

def calibrate_tau():
    """Bisection on tau (9 halvings of [2, 8], resolution ~0.012) on seeds 900-902; one tau per configuration."""
    targets = {"prosper": "prosper", "benchmark": "benchmark", **{f"mech:{m}": f"mech:{m}" for m in MECH if m != "baseline"}}
    for label, base in targets.items():
        done = (label == "prosper" and TUNED.get("calibrated_prosper")) or (label.startswith("mech:") and label[5:] in TUNED.get("mech_tau", {}) and label[5:] != "attention3") or (label == "benchmark" and TUNED.get("calibrated_benchmark"))
        if done: continue
        lo, hi = (0.0, 8.0) if label.startswith("mech:") and label[5:] in ("attention3",) else (2.0, 8.0)
        for _ in range(9):
            mid = round(0.5 * (lo + hi), 4)
            vol = np.mean([run(f"taucal:{base}:{mid}", "Hybrid", 0.0, s)["funded_volume"] for s in SEEDS["tau"]])
            if vol > TARGET_VOLUME: lo = mid
            else: hi = mid
        tau = round(0.5 * (lo + hi), 3)
        if label == "prosper": TUNED["prosper_calibration"]["tau"] = tau
        elif label == "benchmark": TUNED["benchmark_calibration"]["tau"] = tau
        else: TUNED.setdefault("mech_tau", {})[label[5:]] = tau
        TUNED.setdefault("mech_tau", {})["baseline"] = TUNED["prosper_calibration"]["tau"]
        if label == "prosper": TUNED["calibrated_prosper"] = True
        elif label == "benchmark": TUNED["calibrated_benchmark"] = True
        save_tuned(); print("tau", label, tau, flush=True)

GRIDS = TUNED["tuning_protocol"]["grids"]
FAMILIES = [("STRIDE", "STRIDE_w3"), ("PopPenalty", "PopPenalty_lambda"), ("UCB", "UCB_c"),
            ("Quota", "Quota_q"), ("NewQuota", "NewQuota_q"), ("ExpCap", "ExpCap_cap")]
PARAM_KEY = {"STRIDE": "w3", "PopPenalty": "lambda", "UCB": "c", "Quota": "q", "NewQuota": "q", "ExpCap": "cap"}

def tune():
    seeds = SEEDS["tuning"]
    hyb = reps("prosper", "Hybrid", 0.0, seeds); FLOOR = TUNED["tuning_protocol"]["volume_floor"]; floor = FLOOR * hyb["funded_volume"].mean(); rows = []
    for pol, gk in FAMILIES:
        for v in GRIDS[gk]:
            r = reps("prosper", pol, v, seeds)
            rows.append(dict(policy=pol, param=v, mean_funded_volume=r["funded_volume"].mean(),
                             mean_solvent_new_funded=r["solvent_new_funded"].mean(), mean_NPSR=r["NPSR"].mean(),
                             meets_floor=bool(r["funded_volume"].mean() >= floor)))
    df = pd.DataFrame(rows); df["floor"] = floor; df["hybrid_volume_tuning"] = hyb["funded_volume"].mean()
    df.to_csv(f"{common.OUT}/tuning_grid_results.csv", index=False)
    sel = TUNED["prosper_calibration"]["selected_hyperparameters"]
    for pol, _ in FAMILIES:
        ok = df[(df.policy == pol) & df.meets_floor]
        best = ok.loc[ok.mean_solvent_new_funded.idxmax()] if len(ok) else None
        sel[pol] = {PARAM_KEY[pol]: float(best.param) if best is not None else 0.0}
    for a in ("STRIDE_uniform", "STRIDE_shuffled", "STRIDE_oracle"): sel[a] = dict(sel["STRIDE"])
    save_tuned(); print(json.dumps(sel) if (json := __import__("json")) else "", flush=True)

def sel_param(pol):
    key = {"STRIDE_uniform": "STRIDE_uniform", "STRIDE_shuffled": "STRIDE_shuffled", "STRIDE_oracle": "STRIDE_oracle",
           "Random": None, "Popularity": None, "CF": None, "Content": None, "Hybrid": None}.get(pol, pol)
    if key is None: return 0.0
    return list(TUNED["prosper_calibration"]["selected_hyperparameters"][key].values())[0]

MAIN_POLICIES = ["Random", "Popularity", "CF", "Content", "Hybrid", "PopPenalty", "UCB", "Quota", "NewQuota", "ExpCap",
                 "STRIDE", "STRIDE_uniform", "STRIDE_shuffled", "STRIDE_oracle"]
POL_KEY = {"UCB": "UCB"}

def main_eval():
    out = {}
    for pol in MAIN_POLICIES:
        out[pol] = reps("prosper", pol, sel_param(pol), SEEDS["main"])
        out[pol].to_csv(f"{common.OUT}/main_{pol}.csv", index=False)
    print("main DONE", flush=True)

def frontiers():
    seeds = SEEDS["frontier"]; reps("prosper", "Hybrid", 0.0, seeds)
    for pol, gk in [("STRIDE", "STRIDE_w3"), ("STRIDE_uniform", "STRIDE_w3"), ("PopPenalty", "PopPenalty_lambda"),
                    ("UCB", "UCB_c"), ("NewQuota", "NewQuota_q")]:
        for v in GRIDS[gk]: reps("prosper", pol, v, seeds)
    for v in GRIDS["PopPenalty_lambda_fine"]: reps("prosper", "PopPenalty", v, seeds)   # finer comparator grid (sensitivity of the equal-volume comparison)
    # benchmark parameters (6 replications)
    sb = SEEDS["frontier_bench"]; reps("benchmark", "Hybrid", 0.0, sb)
    for v in GRIDS["STRIDE_w3"]: reps("benchmark", "STRIDE", v, sb)
    for v in GRIDS["PopPenalty_lambda"]: reps("benchmark", "PopPenalty", v, sb)
    print("frontiers DONE", flush=True)

def mechanisms():
    """Positive control (oracle score from latent novelty preference) under alternative behavioural mechanisms."""
    seeds = SEEDS["mechanism"]
    for m in MECH:
        name = f"mech:{m}"
        for pol in ["Hybrid", "STRIDE", "STRIDE_uniform", "STRIDE_oracle", "PopPenalty"]:
            reps(name, pol, sel_param(pol), seeds)
    print("mechanisms DONE", flush=True)

def scenarios():
    for sc in SCEN:
        name = f"scen:{sc}"
        for pol in ["Hybrid", "STRIDE", "STRIDE_uniform", "PopPenalty"]:
            reps(name, pol, sel_param(pol), SEEDS["scenario"])
    print("scenarios DONE", flush=True)

def global_sens():
    for d in range(24):
        name = f"glob:{d}"; sd = global_seeds(d)
        for pol, v in [("Hybrid", 0.0), ("STRIDE", sel_param("STRIDE")), ("STRIDE_uniform", sel_param("STRIDE")),
                       ("PopPenalty", 0.1), ("PopPenalty", 0.2), ("PopPenalty", 0.3)]:
            reps(name, pol, v, sd)
    print("global DONE", flush=True)

def calibration_unc():
    """Propagate the sampling uncertainty of the 14 (type, grade) cell default rates (parametric bootstrap)."""
    for k, s in enumerate(SEEDS["calibration_unc"]):
        for nm in (f"calib:{k}", "prosper"):
            for pol in ["Hybrid", "STRIDE", "PopPenalty"]:
                run(nm, pol, sel_param(pol), s)
    print("calibration_unc DONE", flush=True)

def validation():
    """Constraint margins on tuning vs validation vs evaluation seeds (Section 5.1)."""
    for s in SEEDS["validation"]:
        for w in GRIDS["STRIDE_w3"]:
            run("prosper", "STRIDE", w, s)
        run("prosper", "Hybrid", 0.0, s)
    for w in GRIDS["STRIDE_w3"]:
        for s in SEEDS["tuning"] + SEEDS["main"]: run("prosper", "STRIDE", w, s)
        # (tuning seeds already cached by tune(); main-seed STRIDE grid is needed for the fallback-rule illustration)
    for s in SEEDS["main"]: run("prosper", "Hybrid", 0.0, s)
    print("validation DONE", flush=True)

MODES = dict(calibrate_tau=calibrate_tau, tune=tune, main=main_eval, frontiers=frontiers, mechanisms=mechanisms,
             scenarios=scenarios, **{"global": global_sens}, calibration_unc=calibration_unc, validation=validation)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="all", choices=list(MODES) + ["all"])
    a = ap.parse_args()
    try:
        for m in (MODES if a.mode == "all" else [a.mode]):
            MODES[m]()
    except OutOfTime as e:
        print("INCOMPLETE (time budget reached at", e, ") - run the same command again to resume"); sys.exit(3)
