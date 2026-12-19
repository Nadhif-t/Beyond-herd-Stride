"""Regenerates every table and figure of the paper from results/cache.jsonl (no new simulation is needed once
run_all.py has completed).  Outputs: results/*.csv, results/summary.json, figures/*.png"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import common
from common import TUNED, SEEDS, SCEN, MECH, GLOBAL, reps, global_seeds
from evaluation import paired_comparison_table, equal_volume_bootstrap, verdict

OUT = common.OUT; os.makedirs("figures", exist_ok=True)
SEL = TUNED["prosper_calibration"]["selected_hyperparameters"]
G = TUNED["tuning_protocol"]["grids"]
METS = ["NPSR", "solvent_new_funded", "funded_volume", "incumbents_funded", "net_return", "loss_rate", "idle_capital", "exposure_gini"]
def sel(p):
    k = {"STRIDE_uniform": "STRIDE_uniform", "STRIDE_shuffled": "STRIDE_shuffled", "STRIDE_oracle": "STRIDE_oracle"}.get(p, p)
    return 0.0 if k in ("Random", "Popularity", "CF", "Content", "Hybrid") else list(SEL[k].values())[0]
def ci(x): x = np.asarray(x, float); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return h
S = {}

# ---------- Table 3 / 4 : main evaluation ----------
POL = ["Random", "Popularity", "CF", "Content", "Hybrid", "PopPenalty", "UCB", "Quota", "NewQuota", "ExpCap",
       "STRIDE", "STRIDE_uniform", "STRIDE_shuffled", "STRIDE_oracle"]
main = {p: reps("prosper", p, sel(p), SEEDS["main"]) for p in POL}
rows = []
for p in POL:
    r = {"policy": p, "param": sel(p)}
    for m in METS: r[m] = main[p][m].mean(); r[m + "_ci"] = ci(main[p][m])
    rows.append(r)
pd.DataFrame(rows).round(3).to_csv(f"{OUT}/table3_main.csv", index=False)
paired = paired_comparison_table(main)
paired.to_csv(f"{OUT}/table4_paired_vs_hybrid.csv", index=False)
# further paired contrasts (not versus Hybrid): STRIDE vs uniform / shuffled / oracle ; STRIDE vs PopPenalty
extra = []
for a, b in [("STRIDE", "STRIDE_uniform"), ("STRIDE", "STRIDE_shuffled"), ("STRIDE_oracle", "STRIDE_uniform"), ("STRIDE_oracle", "STRIDE"), ("STRIDE", "PopPenalty")]:
    for m in ["NPSR", "solvent_new_funded", "funded_volume", "incumbents_funded", "net_return", "idle_capital"]:
        d = main[a][m].to_numpy() - main[b][m].to_numpy()
        extra.append(dict(a=a, b=b, metric=m, mean_diff=d.mean(), ci95_half=ci(d), p_raw=stats.ttest_rel(main[a][m], main[b][m]).pvalue))
extra = pd.DataFrame(extra)
from statsmodels.stats.multitest import multipletests
extra["p_holm"] = multipletests(extra.p_raw, method="holm")[1]; extra.round(4).to_csv(f"{OUT}/table4b_other_contrasts.csv", index=False)

# ---------- exposure overlap between "new" and "first-time" ----------
ov = []
for p in ["Hybrid", "STRIDE", "PopPenalty", "STRIDE_oracle"]:
    d = main[p]
    ov.append(dict(policy=p, share_first_of_listings=(d.n_first / (d.n_first + d.n_inc)).mean() * 100,
                   imp_share_first=d.imp_share_first.mean(), imp_young_share_first=d.imp_young_share_first.mean(),
                   imp_per_first=d.imp_per_first.mean(), imp_per_inc=d.imp_per_inc.mean(),
                   imp_young_per_first=d.imp_young_per_first.mean(), imp_young_per_inc=d.imp_young_per_inc.mean()))
pd.DataFrame(ov).round(2).to_csv(f"{OUT}/table_exposure_overlap.csv", index=False)

# ---------- equal-volume comparisons with audit ----------
fseeds = SEEDS["frontier"]; hyb_f = reps("prosper", "Hybrid", 0.0, fseeds)
def curve(pol, grid, base=hyb_f):
    c = {0.0: base}
    for v in grid: c[float(v)] = reps("prosper", pol, v, fseeds)
    return c
curves = {"PopPenalty": curve("PopPenalty", sorted(G["PopPenalty_lambda"] + G["PopPenalty_lambda_fine"])), "UCB": curve("UCB", G["UCB_c"]),
          "NewQuota": curve("NewQuota", G["NewQuota_q"]), "STRIDE_uniform": curve("STRIDE_uniform", G["STRIDE_w3"])}
stride_f = reps("prosper", "STRIDE", sel("STRIDE"), fseeds)
ev = []
for name, c in curves.items():
    for m in ["NPSR", "solvent_new_funded", "incumbents_funded"]:
        r = equal_volume_bootstrap(stride_f, c, metric=m, n_boot=2000, seed=11); r.update(comparator=name, metric=m); ev.append(r)
ev = pd.DataFrame(ev); ev.round(3).to_csv(f"{OUT}/table7_audit_tuned_w015.csv", index=False)
# grid-density sensitivity for NewQuota: coarse (0.2,0.4,0.6,0.8,1.0) versus dense (10 points)
coarse = {k: v for k, v in curves["NewQuota"].items() if k in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)}
gs = []
for lab, c in (("dense (10 points)", curves["NewQuota"]), ("coarse (5 points)", coarse)):
    r = equal_volume_bootstrap(stride_f, c, metric="NPSR", n_boot=2000, seed=11); r.update(grid=lab); gs.append(r)
pd.DataFrame(gs).round(3).to_csv(f"{OUT}/table_newquota_grid_sensitivity.csv", index=False)

# benchmark parameters (6 replications)
bs = SEEDS["frontier_bench"]; hb = reps("benchmark", "Hybrid", 0.0, bs)
bc = {0.0: hb}; [bc.__setitem__(float(v), reps("benchmark", "PopPenalty", v, bs)) for v in G["PopPenalty_lambda"]]
bst = reps("benchmark", "STRIDE", sel("STRIDE"), bs)
bres = equal_volume_bootstrap(bst, bc, metric="NPSR", n_boot=2000, seed=5)
pd.DataFrame([bres]).round(3).to_csv(f"{OUT}/table_benchmark_equal_volume.csv", index=False)

# ---------- scenarios ----------
sc = []
for s in SCEN:
    nm = f"scen:{s}"; sd = SEEDS["scenario"]
    R = {p: reps(nm, p, sel(p), sd) for p in ["Hybrid", "STRIDE", "STRIDE_uniform", "PopPenalty"]}
    row = {"scenario": s, "Hybrid_NPSR": R["Hybrid"].NPSR.mean(), "Hybrid_volume": R["Hybrid"].funded_volume.mean()}
    for p in ["STRIDE", "STRIDE_uniform", "PopPenalty"]:
        row[f"d{p}_NPSR"] = (R[p].NPSR - R["Hybrid"].NPSR).mean(); row[f"d{p}_vol"] = (R[p].funded_volume - R["Hybrid"].funded_volume).mean()
        row[f"d{p}_NPSR_ci"] = ci(R[p].NPSR - R["Hybrid"].NPSR)
    row["STRIDE_minus_uniform_NPSR"] = (R["STRIDE"].NPSR - R["STRIDE_uniform"].NPSR).mean()
    row["STRIDE_minus_uniform_ci"] = ci(R["STRIDE"].NPSR - R["STRIDE_uniform"].NPSR)
    row["STRIDE_minus_PopPenalty_NPSR"] = (R["STRIDE"].NPSR - R["PopPenalty"].NPSR).mean()
    row["STRIDE_minus_PopPenalty_vol"] = (R["STRIDE"].funded_volume - R["PopPenalty"].funded_volume).mean()
    sc.append(row)
sc = pd.DataFrame(sc); sc.round(2).to_csv(f"{OUT}/table8_scenarios.csv", index=False)

# ---------- global sensitivity (24 draws) ----------
gl = []
for d in range(24):
    sd = global_seeds(d); nm = f"glob:{d}"
    H = reps(nm, "Hybrid", 0.0, sd); ST = reps(nm, "STRIDE", sel("STRIDE"), sd); SU = reps(nm, "STRIDE_uniform", sel("STRIDE"), sd)
    pts = [(H.funded_volume.mean(), H.NPSR.mean())] + [(reps(nm, "PopPenalty", l, sd).funded_volume.mean(), reps(nm, "PopPenalty", l, sd).NPSR.mean()) for l in (0.1, 0.2, 0.3)]
    pts = sorted(pts); v = [p[0] for p in pts]; y = [p[1] for p in pts]; tv = ST.funded_volume.mean()
    pp_at = float(np.interp(tv, v, y)) if v[0] <= tv <= v[-1] else np.nan
    gl.append(dict(draw=d, **GLOBAL[d], hybrid_NPSR=H.NPSR.mean(), hybrid_vol=H.funded_volume.mean(), dSTRIDE_NPSR=ST.NPSR.mean() - H.NPSR.mean(),
                   dVol=ST.funded_volume.mean() - H.funded_volume.mean(), STRIDE_minus_uniform=(ST.NPSR - SU.NPSR).mean(),
                   STRIDE_minus_PopPenalty_eqvol=ST.NPSR.mean() - pp_at))
gl = pd.DataFrame(gl); gl.round(3).to_csv(f"{OUT}/table_global_draws.csv", index=False)
pcols = [c for c in GLOBAL[0]]
cor = []
for outcome in ["dSTRIDE_NPSR", "STRIDE_minus_uniform", "STRIDE_minus_PopPenalty_eqvol"]:
    ok = gl[outcome].notna()
    for pcol in pcols:
        rho, pv = stats.spearmanr(gl.loc[ok, pcol], gl.loc[ok, outcome]); cor.append(dict(outcome=outcome, param=pcol, spearman=rho, p=pv))
pd.DataFrame(cor).round(3).to_csv(f"{OUT}/table_global_spearman.csv", index=False)
# main effects + pairwise interactions (OLS on standardised inputs, leave-one-out R2 as out-of-sample check)
from itertools import combinations
X = (gl[pcols] - gl[pcols].mean()) / gl[pcols].std()
def design(X, inter):
    D = X.copy()
    if inter:
        for a, b in combinations(pcols, 2): D[a + "*" + b] = X[a] * X[b]
    D.insert(0, "const", 1.0); return D.to_numpy()
def loo_r2(y, inter):
    n = len(y); pr = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i; D = design(X, inter)
        b = np.linalg.lstsq(D[m], y[m], rcond=None)[0] if not inter else np.linalg.pinv(D[m]) @ y[m]
        pr[i] = D[i] @ b
    return 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
reg = []
for outcome in ["dSTRIDE_NPSR", "STRIDE_minus_uniform"]:
    y = gl[outcome].to_numpy(); reg.append(dict(outcome=outcome, loo_R2_main_effects=loo_r2(y, False), loo_R2_with_interactions=loo_r2(y, True)))
pd.DataFrame(reg).round(3).to_csv(f"{OUT}/table_global_regression.csv", index=False)

# ---------- mechanisms / positive control ----------
mc = []
for m in MECH:
    nm = f"mech:{m}"; sd = SEEDS["mechanism"]
    R = {p: reps(nm, p, sel(p), sd) for p in ["Hybrid", "STRIDE", "STRIDE_uniform", "STRIDE_oracle", "PopPenalty"]}
    row = {"mechanism": m, "tau": TUNED["mech_tau"][m], "Hybrid_NPSR": R["Hybrid"].NPSR.mean(), "Hybrid_vol": R["Hybrid"].funded_volume.mean(), "Hybrid_inc": R["Hybrid"].incumbents_funded.mean()}
    for p in ["STRIDE", "STRIDE_uniform", "STRIDE_oracle", "PopPenalty"]:
        for met in ["NPSR", "funded_volume", "incumbents_funded", "net_return", "idle_capital"]:
            dd = R[p][met] - R["Hybrid"][met]; row[f"d{p}_{met}"] = dd.mean(); row[f"d{p}_{met}_ci"] = ci(dd)
    for met in ["NPSR", "funded_volume", "incumbents_funded"]:
        dd = R["STRIDE"][met] - R["STRIDE_uniform"][met]; row[f"STRIDE_minus_uniform_{met}"] = dd.mean(); row[f"STRIDE_minus_uniform_{met}_ci"] = ci(dd)
        dd = R["STRIDE_oracle"][met] - R["STRIDE_uniform"][met]; row[f"oracle_minus_uniform_{met}"] = dd.mean(); row[f"oracle_minus_uniform_{met}_ci"] = ci(dd)
    mc.append(row)
pd.DataFrame(mc).round(2).to_csv(f"{OUT}/table9_mechanisms.csv", index=False)

# ---------- calibration uncertainty ----------
cu = []
for k, s in enumerate(SEEDS["calibration_unc"]):
    row = {"draw": k, "seed": s}
    for lab, nm in (("perturbed", f"calib:{k}"), ("base", "prosper")):
        H = common.run(nm, "Hybrid", 0.0, s); ST = common.run(nm, "STRIDE", sel("STRIDE"), s); PP = common.run(nm, "PopPenalty", sel("PopPenalty"), s)
        row[f"{lab}_dSTRIDE_NPSR"] = ST["NPSR"] - H["NPSR"]; row[f"{lab}_dSTRIDE_vol"] = ST["funded_volume"] - H["funded_volume"]
        row[f"{lab}_dSTRIDE_inc"] = ST["incumbents_funded"] - H["incumbents_funded"]; row[f"{lab}_dPP_NPSR"] = PP["NPSR"] - H["NPSR"]
        row[f"{lab}_hybrid_NPSR"] = H["NPSR"]
        for m_, k_ in (("solvent_new_funded", "dSTRIDE_solvent"), ("net_return", "dSTRIDE_net_return"), ("idle_capital", "dSTRIDE_idle")):
            row[f"{lab}_{k_}"] = ST[m_] - H[m_]
    cu.append(row)
cu = pd.DataFrame(cu); cu.round(2).to_csv(f"{OUT}/table10_calibration_uncertainty.csv", index=False)

# ---------- constraint margins: tuning vs validation vs evaluation seeds ----------
cm = []
w = sel("STRIDE")
for lab, sd in (("tuning", SEEDS["tuning"]), ("validation", SEEDS["validation"]), ("evaluation (main)", SEEDS["main"])):
    H = reps("prosper", "Hybrid", 0.0, sd); ST = reps("prosper", "STRIDE", w, sd)
    ratio = (ST.funded_volume.to_numpy() / H.funded_volume.to_numpy()) * 100
    bs_ = np.random.default_rng(3).choice(ratio, size=(5000, len(ratio))).mean(1)
    cm.append(dict(seed_set=lab, n=len(sd), volume_ratio_mean=ratio.mean(), ratio_ci_low=np.percentile(bs_, 2.5), ratio_ci_high=np.percentile(bs_, 97.5),
                   margin_to_95pct_floor=ratio.mean() - 95.0, share_reps_below_floor=(ratio < 95).mean() * 100))
pd.DataFrame(cm).round(2).to_csv(f"{OUT}/table_constraint_margins.csv", index=False)
# fallback rule: pick the largest w3 whose lower 95% bound of the volume ratio on the validation seeds is >= 95%
fb = []
for wv in G["STRIDE_w3"]:
    H = reps("prosper", "Hybrid", 0.0, SEEDS["validation"]); ST = reps("prosper", "STRIDE", wv, SEEDS["validation"])
    r = ST.funded_volume.to_numpy() / H.funded_volume.to_numpy() * 100; lo = r.mean() - ci(r)
    Hm = reps("prosper", "Hybrid", 0.0, SEEDS["main"]); Sm = reps("prosper", "STRIDE", wv, SEEDS["main"])
    fb.append(dict(w3=wv, validation_ratio=r.mean(), validation_lower95=lo, passes_validation=lo >= 95.0,
                   eval_ratio=(Sm.funded_volume / Hm.funded_volume).mean() * 100, eval_dNPSR=(Sm.NPSR - Hm.NPSR).mean()))
pd.DataFrame(fb).round(2).to_csv(f"{OUT}/table_fallback_rule.csv", index=False)

# ---------- figures ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
cmap = {"STRIDE": "C3", "STRIDE_uniform": "C1", "PopPenalty": "C0", "UCB": "C2", "NewQuota": "C4"}
for a, met, yl in ((ax[0], "NPSR", "Solvent new-borrower share served (NPSR), %"), (ax[1], "incumbents_funded", "Incumbents funded, %")):
    allc = {"STRIDE": curve("STRIDE", G["STRIDE_w3"]), **curves}
    for nm, c in allc.items():
        ks = sorted(c); a.plot([c[k].funded_volume.mean() for k in ks], [c[k][met].mean() for k in ks], marker="o", ms=3, label=nm, color=cmap[nm])
    a.scatter([hyb_f.funded_volume.mean()], [hyb_f[met].mean()], marker="s", color="k", zorder=5, label="Hybrid")
    a.set_xlabel("Funded volume, %"); a.set_ylabel(yl); a.grid(alpha=.3)
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("figures/fig_frontier.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
mm = pd.DataFrame(mc)
xs = np.arange(len(mm)); wd = 0.2
for i, (p, lab) in enumerate((("STRIDE", "STRIDE"), ("STRIDE_uniform", "STRIDE-uniform"), ("STRIDE_oracle", "STRIDE-oracle"), ("PopPenalty", "PopPenalty"))):
    ax.bar(xs + (i - 1.5) * wd, mm[f"d{p}_NPSR"], wd, yerr=mm[f"d{p}_NPSR_ci"], label=lab, capsize=2)
ax.set_xticks(xs); ax.set_xticklabels(mm.mechanism, fontsize=8); ax.set_ylabel("ΔNPSR vs Hybrid (pp)"); ax.axhline(0, color="k", lw=.5); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig_mechanisms.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7, 7))
sc2 = sc.iloc[::-1]
ax.errorbar(sc2.STRIDE_minus_uniform_NPSR, range(len(sc2)), xerr=sc2.STRIDE_minus_uniform_ci, fmt="o", ms=3)
ax.set_yticks(range(len(sc2))); ax.set_yticklabels(sc2.scenario, fontsize=6); ax.axvline(0, color="k", lw=.5)
ax.set_xlabel("NPSR: STRIDE − STRIDE-uniform (pp), 95% CI over 5 replications"); plt.tight_layout(); plt.savefig("figures/fig_scenarios.png", dpi=200); plt.close()

S["hybrid"] = {m: float(main["Hybrid"][m].mean()) for m in METS}; S["stride"] = {m: float(main["STRIDE"][m].mean()) for m in METS}
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=2)
print("tables written")
