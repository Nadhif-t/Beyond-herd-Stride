"""Figures (IJIES format) and the additional numbers quoted in the paper. Run after make_tables.py."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
import common
from common import TUNED, SEEDS, SCEN, MECH, GLOBAL, reps, global_seeds, make_config
from evaluation import equal_volume_bootstrap
from simulator import MarketplaceSimulator
plt.rcParams.update({"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14, "legend.fontsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
os.makedirs("figures", exist_ok=True); OUT = common.OUT
G = TUNED["tuning_protocol"]["grids"]; SEL = TUNED["prosper_calibration"]["selected_hyperparameters"]
sel = lambda p: list(SEL[p].values())[0]
N = {}

# ---- simulated loan-side moments (Table 2), 10 independent worlds ----
cfg, calib = make_config("prosper"); sim = MarketplaceSimulator(cfg, calib)
rows = []
for s in range(1, 11):
    w = sim._generate_world(s)["listings"]; L = pd.DataFrame(w)
    amt = L.m_tickets
    rows.append(dict(share_first=L.is_first_time.mean(), pd_first=L[L.is_first_time].pd_latent.mean(), pd_rep=L[~L.is_first_time].pd_latent.mean(),
                     cap_hit=(L.pd_latent >= 0.95).mean(), sd_log_tickets=np.log(amt).std(), dcell_first=L[L.is_first_time].d_cell.mean(), dcell_rep=L[~L.is_first_time].d_cell.mean()))
M = pd.DataFrame(rows).mean()
N["sim_moments"] = dict(share_first=M.share_first * 100, pd_first=M.pd_first * 100, pd_rep=M.pd_rep * 100, ratio=M.pd_first / M.pd_rep, cap_hit=M.cap_hit * 100,
                        sd_log_tickets=M.sd_log_tickets, dcell_first=M.dcell_first * 100, dcell_rep=M.dcell_rep * 100)

# ---- Tables 5-6 : STRIDE weight grid against PopPenalty and NewQuota, with audit ----
fs = SEEDS["frontier"]; hyb = reps("prosper", "Hybrid", 0.0, fs)
def curve(pol, grid):
    c = {0.0: hyb}; [c.__setitem__(float(v), reps("prosper", pol, v, fs)) for v in grid]; return c
CV = {"PopPenalty": curve("PopPenalty", sorted(G["PopPenalty_lambda"] + G["PopPenalty_lambda_fine"])), "NewQuota": curve("NewQuota", G["NewQuota_q"])}
t56 = []
for w3 in (0.10, 0.15, 0.20, 0.25, 0.30):
    st = reps("prosper", "STRIDE", w3, fs)
    for cn, c in CV.items():
        row = dict(w3=w3, comparator=cn)
        for m in ("NPSR", "solvent_new_funded", "incumbents_funded", "idle_capital"):
            r = equal_volume_bootstrap(st, c, metric=m, n_boot=2000, seed=11)
            row[m] = r["point_diff"]; row[m + "_lo"] = r["ci95_low"]; row[m + "_hi"] = r["ci95_high"]
            if m == "NPSR": row.update({k: r[k] for k in ("target_volume", "bracket_lo", "bracket_hi", "vol_lo", "vol_hi", "volume_mismatch", "crossings", "discarded_resamples", "interp_rms_error", "interp_max_error", "verdict", "verdict_check")})
        t56.append(row)
pd.DataFrame(t56).to_csv(f"{OUT}/table5_6_7_w3_grid.csv", index=False)

# ---- scenarios with Holm-adjusted paired tests (STRIDE vs STRIDE-uniform) ----
ps = []
for s in SCEN:
    nm = f"scen:{s}"; sd = SEEDS["scenario"]
    a = reps(nm, "STRIDE", sel("STRIDE"), sd).NPSR.to_numpy(); b = reps(nm, "STRIDE_uniform", sel("STRIDE"), sd).NPSR.to_numpy()
    ps.append(stats.ttest_rel(a, b).pvalue if np.ptp(a - b) > 0 else 1.0)
ph = multipletests(ps, method="holm")[1]
sc = pd.read_csv(f"{OUT}/table8_scenarios.csv"); sc["holm_p"] = ph; sc.to_csv(f"{OUT}/table8_scenarios.csv", index=False)
# creditworthiness-threshold scenarios: solvent measure (NPSR does not depend on the threshold)
cw = {}
for s in ("Reference", "Creditworthy PD<=10%", "Creditworthy PD<=20%"):
    nm = f"scen:{s}"; sd = SEEDS["scenario"]
    cw[s] = dict(hybrid=reps(nm, "Hybrid", 0.0, sd).solvent_new_funded.mean(), stride=reps(nm, "STRIDE", sel("STRIDE"), sd).solvent_new_funded.mean())
N["creditworthy_scenarios"] = cw

# ---- global draws summary ----
g = pd.read_csv(f"{OUT}/table_global_draws.csv"); ok = g.STRIDE_minus_PopPenalty_eqvol.notna()
x = g.loc[ok, "STRIDE_minus_PopPenalty_eqvol"]
N["global"] = dict(n_valid=int(ok.sum()), dSTRIDE_min=g.dSTRIDE_NPSR.min(), dSTRIDE_max=g.dSTRIDE_NPSR.max(), dSTRIDE_mean=g.dSTRIDE_NPSR.mean(),
                   eqvol_mean=x.mean(), eqvol_min=x.min(), eqvol_max=x.max(), eqvol_within2=(x.abs() <= 2).mean() * 100, eqvol_pos=(x > 0).mean() * 100,
                   eqvol_p=stats.ttest_1samp(x, 0).pvalue, uni_mean=g.STRIDE_minus_uniform.mean(), uni_nonpos=(g.STRIDE_minus_uniform <= 0).mean() * 100,
                   uni_p=stats.ttest_1samp(g.STRIDE_minus_uniform, 0).pvalue, dvol_mean=g.dVol.mean())
json.dump(N, open(f"{OUT}/paper_numbers.json", "w"), indent=2, default=float)

# ---- figures ----
C = {"STRIDE": "#c0392b", "STRIDE-uniform": "#e67e22", "PopPenalty": "#2c6fbb", "UCB": "#27ae60", "NewQuota": "#8e44ad"}
# Fig. 1 : real-data calibration (two stacked panels, no panel letters)
cells = pd.read_csv("calibration_cells.csv")
cells["w_def"] = cells.default_rate * cells.n_loans; cells["w_rate"] = cells.mean_borrower_rate * cells.n_loans
gr = ["AA", "A", "B", "C", "D", "E", "HR"]; agg = cells.groupby("grade")[["w_def", "w_rate", "n_loans"]].sum().loc[gr]
fig, ax = plt.subplots(2, 1, figsize=(6.4, 7.4))
xx = np.arange(7); ax[0].bar(xx - .2, agg.w_def / agg.n_loans * 100, .4, label="Realised default (%)", color="#2c6fbb"); ax[0].bar(xx + .2, agg.w_rate / agg.n_loans * 100, .4, label="Mean borrower rate (%)", color="#e0a030")
ax[0].set_xticks(xx); ax[0].set_xticklabels(gr); ax[0].set_title("Prosper grades, 8,676 resolved loans", fontsize=14); ax[0].legend(frameon=False)
for t, col, lab in (("first_time", "#c0392b", "First-time"), ("repeat", "#2c6fbb", "Repeat")):
    s = cells[cells.borrower_type == t].set_index("grade").loc[gr]; ax[1].bar(xx + (-.2 if t == "first_time" else .2), s.default_rate * 100, .4, color=col, label=lab)
ax[1].set_xticks(xx); ax[1].set_xticklabels(gr); ax[1].set_ylabel("Realised default (%)"); ax[1].set_title("Default by borrower type and grade"); ax[1].legend(frameon=False)
ax[0].set_ylabel("Percent"); plt.tight_layout(); plt.savefig("figures/fig1_calibration.png", dpi=220); plt.close()
# Fig. 2 : frontiers (stacked)
allc = {"STRIDE": curve("STRIDE", G["STRIDE_w3"]), "STRIDE-uniform": curve("STRIDE_uniform", G["STRIDE_w3"]), "PopPenalty": CV["PopPenalty"], "UCB": curve("UCB", G["UCB_c"]), "NewQuota": CV["NewQuota"]}
fig, ax = plt.subplots(3, 1, figsize=(6.4, 10.2))
for nm, c in allc.items():
    ks = sorted(c); v = [c[k].funded_volume.mean() for k in ks]; n = [c[k].NPSR.mean() for k in ks]; i = [c[k].incumbents_funded.mean() for k in ks]; idl = [c[k].idle_capital.mean() for k in ks]
    ax[0].plot(v, n, "-o", ms=3, color=C[nm], label=nm); ax[1].plot(n, i, "-o", ms=3, color=C[nm]); ax[2].plot(n, idl, "-o", ms=3, color=C[nm])
for a, (xl, yl) in zip(ax, (("Funded volume (%)", "NPSR (%)"), ("NPSR (%)", "Incumbents funded (%)"), ("NPSR (%)", "Idle capital (%)"))):
    a.set_xlabel(xl); a.set_ylabel(yl); a.grid(alpha=.3)
ax[0].scatter([hyb.funded_volume.mean()], [hyb.NPSR.mean()], marker="*", s=140, color="k", zorder=5, label="Hybrid"); ax[1].scatter([hyb.NPSR.mean()], [hyb.incumbents_funded.mean()], marker="*", s=140, color="k", zorder=5); ax[2].scatter([hyb.NPSR.mean()], [hyb.idle_capital.mean()], marker="*", s=140, color="k", zorder=5)
ax[0].legend(frameon=False, loc="lower right"); plt.tight_layout(); plt.savefig("figures/fig2_frontiers.png", dpi=220); plt.close()
# Fig. 3 : global draws (stacked)
sp = pd.read_csv(f"{OUT}/table_global_spearman.csv"); sp = sp[sp.outcome == "STRIDE_minus_PopPenalty_eqvol"].sort_values("spearman")
fig, ax = plt.subplots(3, 1, figsize=(6.4, 10.0))
ax[0].bar(g.draw, g.STRIDE_minus_PopPenalty_eqvol.fillna(0), color="#2c6fbb"); ax[0].axhline(2, ls=":", c="k"); ax[0].axhline(-2, ls=":", c="k"); ax[0].set_ylabel("NPSR gap (pp)"); ax[0].set_xlabel("Parameter draw"); ax[0].set_title("STRIDE minus PopPenalty, equal volume", fontsize=14)
ax[1].bar(g.draw, g.STRIDE_minus_uniform, color="#c0392b"); ax[1].axhline(0, c="k", lw=.6); ax[1].set_ylabel("NPSR gap (pp)"); ax[1].set_xlabel("Parameter draw"); ax[1].set_title("Targeted minus uniform score", fontsize=14)
ax[2].barh(sp.param, sp.spearman, color="#555"); ax[2].set_xlabel("Spearman correlation with the gap"); ax[2].axvline(0, c="k", lw=.6)
plt.tight_layout(); plt.savefig("figures/fig3_global.png", dpi=220); plt.close()
# Fig. 4 : mechanisms and positive control (stacked)
mm = pd.read_csv(f"{OUT}/table9_mechanisms.csv"); xs = np.arange(len(mm)); wd = .2
fig, ax = plt.subplots(2, 1, figsize=(6.4, 8.2))
for a, met, yl in ((ax[0], "NPSR", "Change in NPSR vs Hybrid (pp)"), (ax[1], "funded_volume", "Change in funded volume vs Hybrid (pp)")):
    for k, (p, lab, col) in enumerate((("STRIDE", "STRIDE", "#c0392b"), ("STRIDE_uniform", "STRIDE-uniform", "#e67e22"), ("STRIDE_oracle", "STRIDE-oracle", "#16a085"), ("PopPenalty", "PopPenalty", "#2c6fbb"))):
        a.bar(xs + (k - 1.5) * wd, mm[f"d{p}_{met}"], wd, yerr=mm[f"d{p}_{met}_ci"], capsize=2, color=col, label=lab)
    a.set_xticks(xs); a.set_xticklabels(["Base", "Att. 5", "Att. 3", "Avers.", "Lock-up"], fontsize=14); a.set_ylabel(yl); a.axhline(0, c="k", lw=.6)
ax[0].legend(frameon=False, ncol=2); plt.tight_layout(); plt.savefig("figures/fig4_mechanisms.png", dpi=220); plt.close()
print("assets written")
