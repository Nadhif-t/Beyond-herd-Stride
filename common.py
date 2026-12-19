"""Shared infrastructure: configuration registry, resumable run cache, seed sets.
Every simulation run is identified by (configuration name, policy, parameter, seed) and appended to
results/cache.jsonl, so long experiments can be interrupted and resumed and every table is regenerated
from the per-replication records."""
import copy, json, os, time
import numpy as np
import pandas as pd
from simulator import MarketplaceSimulator, SimConfig
from evaluation import compute_replication_metrics

OUT = os.environ.get("STRIDE_OUT", "results")
BUDGET = float(os.environ.get("STRIDE_BUDGET", "1e9"))   # seconds available in this invocation
_T0 = time.time()

class OutOfTime(Exception):
    pass

with open("tuned.json", encoding="utf-8") as f:
    TUNED = json.load(f)
CALIB = pd.read_csv("calibration_cells.csv")

# ---------------- seeds (Table 8) ----------------
SEEDS = {
    "tau": [900, 901, 902], "tuning": [101, 102, 103, 104], "main": list(range(1, 31)),
    "frontier": list(range(201, 217)), "frontier_bench": list(range(201, 207)), "scenario": list(range(301, 306)),
    "mechanism": list(range(501, 511)), "calibration_unc": list(range(601, 617)),
    "validation": list(range(701, 711)),
}
def global_seeds(d): return [400 + 10 * d + o for o in (0, 1, 2)]

# ---------------- scenarios (Table 7) ----------------
SCEN = {
    "Reference": {}, "Explorers 0%": {"explorer_share": 0.0}, "Explorers 10%": {"explorer_share": 0.10},
    "Explorers 40%": {"explorer_share": 0.40}, "Weak herding (kappa=0.5)": {"kappa": 0.5},
    "Strong herding (kappa=3.5)": {"kappa": 3.5}, "Abundant capital (30/day)": {"lam_listings": 30.0},
    "Scarce capital (55/day)": {"lam_listings": 55.0}, "Weak novelty taste (nu=0.6)": {"nu": 0.6},
    "Strong novelty taste (nu=1.8)": {"nu": 1.8}, "Steeper position bias (0.5)": {"pos_decay": 0.5},
    "Flatter position bias (0.1)": {"pos_decay": 0.1}, "Small loans (median 10)": {"median_loan_size": 10.0},
    "Large loans (median 25)": {"median_loan_size": 25.0}, "Longer window (W=21)": {"window_days": 21},
    "Shorter window (W=7)": {"window_days": 7}, "List length K=5": {"list_k": 5}, "List length K=20": {"list_k": 20},
    "Fewer first-time (50%)": {"share_first_time": 0.50}, "More first-time (80%)": {"share_first_time": 0.80},
    "Weaker track-record (n0=5)": {"n0_mean": 5.0}, "Stronger track-record (n0=25)": {"n0_mean": 25.0},
    "No grade signal (0)": {"grade_weight": 0.0}, "Strong grade signal (1.0)": {"grade_weight": 1.0},
    "Creditworthy PD<=10%": {"creditworthy_pd_max": 0.10}, "Creditworthy PD<=20%": {"creditworthy_pd_max": 0.20},
    "Benchmark parameters": {"benchmark_mode": True, "lgd": 0.60, "_tau": "benchmark"},
}

# ---------------- behavioural mechanisms for the positive-control study ----------------
MECH = {
    "baseline": {},                                                     # original architecture
    "attention5": {"choice_mode": "mnl", "attn_cap": 5},                # limited attention, 5 inspected positions
    "attention3": {"choice_mode": "mnl", "attn_cap": 3},                # scarce attention, 3 inspected positions
    "aversion": {"novelty_aversion": 1.2},                              # unfamiliar items cost non-explorers utility
    "lockup": {"lock_capital": True, "max_outstanding": 3},             # outstanding commitments consume capital
}

# ---------------- global sensitivity draws (Table 9 order) ----------------
def global_draws():
    rng = np.random.default_rng(2026); rows = []
    for d in range(24):
        rows.append(dict(kappa=float(rng.uniform(0.5, 3.5)), nu=float(rng.uniform(0.6, 1.8)),
                         explorer_share=float(rng.uniform(0.0, 0.4)), lam_listings=float(rng.uniform(30.0, 55.0)),
                         pos_decay=float(rng.uniform(0.1, 0.5)), median_loan_size=float(rng.uniform(10.0, 25.0)),
                         share_first_time=float(rng.uniform(0.5, 0.8)), pd_dispersion_sd=float(rng.uniform(0.1, 0.5)),
                         grade_weight=float(rng.uniform(0.0, 1.0)), n0_mean=float(rng.uniform(5.0, 25.0))))
    return rows
GLOBAL = global_draws()

def perturbed_calibration(k):
    """Parametric bootstrap of the cell estimates: defaults ~ Binomial(n, d) / n in every (type, grade) cell."""
    rng = np.random.default_rng(10_000 + k); df = CALIB.copy()
    df["default_rate"] = [rng.binomial(int(n), d) / n for n, d in zip(df["n_loans"], df["default_rate"])]
    return df

def _base(tau=None):
    p = TUNED["prosper_calibration"]
    return SimConfig(tau=p["tau"] if tau is None else tau, lgd=p["lgd"], share_first_time=p["share_first_time"],
                     loan_log_sd=p["loan_log_sd"], median_loan_size=p["median_loan_size"], clip_min=p["clip_min"],
                     clip_max=p["clip_max"], creditworthy_pd_max=p["creditworthy_pd_max"])

def make_config(name):
    """name -> (SimConfig, calibration dataframe)"""
    calib = CALIB
    if name == "prosper":
        return _base(), calib
    if name == "benchmark":
        cfg = _base(TUNED["benchmark_calibration"]["tau"]); cfg.benchmark_mode = True; cfg.lgd = 0.60
        return cfg, calib
    if name.startswith("scen:"):
        ov = dict(SCEN[name[5:]]); cfg = _base()
        if ov.pop("_tau", None) == "benchmark":
            cfg.tau = TUNED["benchmark_calibration"]["tau"]
        for k, v in ov.items(): setattr(cfg, k, v)
        return cfg, calib
    if name.startswith("glob:"):
        cfg = _base()
        for k, v in GLOBAL[int(name[5:])].items(): setattr(cfg, k, v)
        return cfg, calib
    if name.startswith("mech:"):
        m = name[5:]; cfg = _base(TUNED.get("mech_tau", {}).get(m, TUNED["prosper_calibration"]["tau"]))
        for k, v in MECH[m].items(): setattr(cfg, k, v)
        return cfg, calib
    if name.startswith("calib:"):
        return _base(), perturbed_calibration(int(name[6:]))
    if name.startswith("taucal:"):          # taucal:<config>:<tau>
        _, rest = name.split(":", 1); base_name, tau = rest.rsplit(":", 1); cfg, calib = make_config(base_name); cfg.tau = float(tau); return cfg, calib
    raise KeyError(name)

# ---------------- resumable run cache ----------------
os.makedirs(OUT, exist_ok=True)
_CACHE_PATH = os.path.join(OUT, "cache.jsonl")
_CACHE = {}
if os.path.exists(_CACHE_PATH):
    with open(_CACHE_PATH) as f:
        for line in f:
            r = json.loads(line); _CACHE[r["key"]] = r["m"]
_SIMS = {}

def run(name, policy, param, seed):
    key = f"{name}|{policy}|{param}|{seed}"
    if key in _CACHE:
        return _CACHE[key]
    if time.time() - _T0 > BUDGET:
        raise OutOfTime(key)
    if name not in _SIMS:
        cfg, calib = make_config(name); _SIMS[name] = MarketplaceSimulator(cfg, calib)
    df, diag = _SIMS[name].run_policy(seed, policy, param)
    m = compute_replication_metrics(df); m.update(diag); m.update(seed=seed)
    _CACHE[key] = m
    with open(_CACHE_PATH, "a") as f:
        f.write(json.dumps({"key": key, "m": m}) + "\n")
    return m

def reps(name, policy, param, seeds):
    return pd.DataFrame([run(name, policy, param, s) for s in seeds])

def save_tuned():
    with open("tuned.json", "w", encoding="utf-8") as f:
        json.dump(TUNED, f, indent=2)
