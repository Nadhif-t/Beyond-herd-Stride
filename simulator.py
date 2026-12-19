"""
Agent-based Lending Marketplace Simulator (Table 8 & Table 9 specification).
Implements:
- Deterministic independent RNG streams: (s, 0), (s, 1000+t), (s, 5000+t), (s, 7000+t)
- 20-day common burn-in under Hybrid (days 0..19), policy evaluation on days 20..63 (horizon 80 days)
- Policies: Random, Popularity, CF, Content, Hybrid, STRIDE, STRIDE_uniform, STRIDE_shuffled,
  PopPenalty, UCB, Quota, NewQuota, ExpCap.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr


@dataclass
class SimConfig:
    n_investors: int = 1200
    n_sectors: int = 8
    lam_listings: float = 42.0
    window_days: int = 14
    horizon_days: int = 80
    burnin_days: int = 20
    eval_start_day: int = 20
    eval_end_day: int = 63
    list_k: int = 10
    daily_budget: int = 2
    kappa: float = 2.0               # Herding strength
    nu: float = 1.2                  # Novelty taste
    tau: float = 1.179               # Capital scarcity
    explorer_share: float = 0.25
    pos_decay: float = 0.25          # 1 / (1 + pos_decay * (k - 1))
    grade_weight: float = 0.5
    grade_noise_sd: float = 0.4
    n0_mean: float = 15.0            # Track-record / popularity scale (pop = ln(1+n)/ln(61))
    share_first_time: float = 0.651
    median_loan_size: float = 15.0
    loan_log_sd: float = 0.755
    clip_min: int = 3
    clip_max: int = 60
    pd_dispersion_sd: float = 0.25
    lgd: float = 0.63
    creditworthy_pd_max: float = 0.15
    tau_age: int = 5
    svd_rank: int = 12
    svd_refresh_days: int = 3
    shrinkage_prior_n: float = 3.0
    benchmark_mode: bool = False
    bench_pd_first: float = 0.07
    bench_pd_repeat: float = 0.045
    bench_rate_first: float = 0.14
    bench_rate_repeat: float = 0.11
    # --- extensions added for the revision (all default to the original behaviour) ---
    lock_capital: bool = False       # outstanding unresolved commitments reduce investable capital
    max_outstanding: int = 4         # tickets an investor may have in unresolved listings (lock_capital)
    choice_mode: str = "logit_pos"   # "logit_pos" (original) or "mnl" (limited-attention multinomial logit)
    attn_cap: int = 5                # number of list positions an investor inspects in "mnl" mode
    novelty_aversion: float = 0.0    # disutility of an unfamiliar (young) listing for non-explorers


def make_rng(seed: int, stream_id: int) -> np.random.Generator:
    ss = np.random.SeedSequence([int(seed), int(stream_id)])
    return np.random.default_rng(ss)


class MarketplaceSimulator:
    def __init__(self, cfg: SimConfig, calib_df: pd.DataFrame):
        self.cfg = cfg
        self.calib_df = calib_df
        self._prepare_calibration_tables()

    def _prepare_calibration_tables(self):
        grades = ["AA", "A", "B", "C", "D", "E", "HR"]
        self.grades = grades
        self.grade_probs = {}
        self.cell_pd = {}
        self.cell_rate = {}
        for btype in ["first_time", "repeat"]:
            sub = self.calib_df[self.calib_df["borrower_type"] == btype].set_index("grade").loc[grades]
            counts = sub["n_loans"].to_numpy(dtype=float)
            self.grade_probs[btype] = counts / counts.sum()
            self.cell_pd[btype] = sub["default_rate"].to_numpy(dtype=float)
            self.cell_rate[btype] = sub["mean_borrower_rate"].to_numpy(dtype=float)

    def _generate_world(self, seed: int):
        rng = make_rng(seed, 0)
        c = self.cfg

        # Investors
        affinities = rng.uniform(0.0, 1.0, size=(c.n_investors, c.n_sectors))
        is_explorer = rng.random(c.n_investors) < c.explorer_share
        zeta = np.where(
            is_explorer,
            rng.uniform(0.7, 1.0, size=c.n_investors),
            rng.uniform(0.0, 0.3, size=c.n_investors),
        )

        # Daily arrivals over the 80-day horizon
        daily_counts = rng.poisson(c.lam_listings, size=c.horizon_days)
        listings = []
        lid = 0
        for day in range(c.horizon_days):
            n_new = int(daily_counts[day])
            for _ in range(n_new):
                is_first = bool(rng.random() < c.share_first_time)
                btype = "first_time" if is_first else "repeat"
                sector = int(rng.integers(0, c.n_sectors))

                if c.benchmark_mode:
                    g_idx = int(rng.integers(0, len(self.grades)))
                    d_cell = c.bench_pd_first if is_first else c.bench_pd_repeat
                    rate = c.bench_rate_first if is_first else c.bench_rate_repeat
                else:
                    g_idx = int(rng.choice(len(self.grades), p=self.grade_probs[btype]))
                    d_cell = float(self.cell_pd[btype][g_idx])
                    rate = float(self.cell_rate[btype][g_idx])

                # Mean-preserving lognormal dispersion on latent PD
                z_pd = rng.normal(0.0, 1.0)
                sd = c.pd_dispersion_sd
                pd_latent = min(0.95, d_cell * np.exp(sd * z_pd - 0.5 * (sd ** 2)))

                # Loan size in tickets
                z_size = rng.normal(0.0, 1.0)
                raw_amt = c.median_loan_size * np.exp(c.loan_log_sd * z_size)
                clipped_amt = np.clip(raw_amt, c.clip_min, c.clip_max)
                m_tickets = max(2, int(np.round(clipped_amt)))

                # Observed noisy grade term qi = clip(1 - d / 0.3, 0.05, 0.95) + logit noise
                q_base = float(np.clip(1.0 - d_cell / 0.30, 0.05, 0.95))
                logit_q = np.log(q_base / (1.0 - q_base)) + rng.normal(0.0, c.grade_noise_sd)
                q_obs = float(1.0 / (1.0 + np.exp(-logit_q)))

                # Track-record effect: a repeat borrower's listing starts with n0 visible prior investors
                n_prior = 0 if is_first else int(rng.poisson(c.n0_mean))

                listings.append({
                    "n_prior": n_prior,
                    "id": lid,
                    "created_day": day,
                    "expiry_day": day + c.window_days,
                    "is_first_time": is_first,
                    "grade_idx": g_idx,
                    "sector": sector,
                    "m_tickets": m_tickets,
                    "d_cell": d_cell,
                    "q_base": q_base,
                    "q_obs": q_obs,
                    "pd_latent": pd_latent,
                    "rate": rate,
                })
                lid += 1

        return {
            "affinities": affinities,
            "is_explorer": is_explorer,
            "zeta": zeta,
            "listings": listings,
        }

    def _compute_stranger_scores(
        self,
        inv_total: np.ndarray,
        inv_sector_counts: np.ndarray,
        inv_rcs_sum: np.ndarray,
        inv_sap_sum: np.ndarray,
    ) -> np.ndarray:
        c = self.cfg
        n_inv = c.n_investors
        has_hist = inv_total > 0

        # 1. Normalized sector entropy H(u)
        entropy = np.zeros(n_inv)
        if np.any(has_hist):
            probs = inv_sector_counts[has_hist] / inv_total[has_hist, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                log_p = np.where(probs > 0, np.log(probs), 0.0)
            entropy[has_hist] = -np.sum(probs * log_p, axis=1) / np.log(c.n_sectors)

        # 2. Relative cold-start score RCS(u)
        rcs = np.zeros(n_inv)
        rcs[has_hist] = inv_rcs_sum[has_hist] / inv_total[has_hist]

        # 3. Structural anti-popularity SAP(u)
        sap = np.zeros(n_inv)
        sap[has_hist] = inv_sap_sum[has_hist] / inv_total[has_hist]

        # Population priors (mean over investors with >= 1 investment, else 0.5)
        prior_h = float(entropy[has_hist].mean()) if np.any(has_hist) else 0.5
        prior_rcs = float(rcs[has_hist].mean()) if np.any(has_hist) else 0.5
        prior_sap = float(sap[has_hist].mean()) if np.any(has_hist) else 0.5

        k0 = c.shrinkage_prior_n
        shrunk_h = (inv_total * entropy + k0 * prior_h) / (inv_total + k0)
        shrunk_rcs = (inv_total * rcs + k0 * prior_rcs) / (inv_total + k0)
        shrunk_sap = (inv_total * sap + k0 * prior_sap) / (inv_total + k0)

        return (shrunk_h + shrunk_rcs + shrunk_sap) / 3.0

    @staticmethod
    def _minmax_norm_rows(mat: np.ndarray) -> np.ndarray:
        row_min = mat.min(axis=1, keepdims=True)
        row_max = mat.max(axis=1, keepdims=True)
        span = row_max - row_min
        out = np.zeros_like(mat)
        valid = span > 1e-12
        out = np.where(valid, (mat - row_min) / np.where(valid, span, 1.0), 0.0)
        return out

    def _topk(self, scores: np.ndarray, k: int) -> np.ndarray:
        """Top-k column indices per row (stable: ties broken by lower index); -1 where invalid."""
        n_open = scores.shape[1]
        k_eff = min(k, n_open)
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k_eff]
        vals = np.take_along_axis(scores, order, axis=1)
        order = np.where(vals > -1e8, order, -1)
        out = np.full((scores.shape[0], k), -1, dtype=int)
        out[:, :k_eff] = order
        return out

    def _quota_lists(self, sc, prot_mask, already, r_slots):
        c = self.cfg
        sc = np.where(already, -1e9, sc)
        sc_p = np.where(prot_mask[None, :] & ~already, sc, -1e9)
        if r_slots > 0:
            op = np.argsort(-sc_p, axis=1, kind="stable")[:, :r_slots]
            vp = np.take_along_axis(sc_p, op, axis=1) > -1e8
        else:
            op = np.zeros((sc.shape[0], 0), dtype=int)
            vp = np.zeros((sc.shape[0], 0), dtype=bool)
        chosen = np.zeros(sc.shape, dtype=bool)
        rows = np.repeat(np.arange(sc.shape[0])[:, None], op.shape[1], axis=1)
        chosen[rows[vp], op[vp]] = True
        sc_final = np.where(chosen, 1e6 + sc, sc)
        k_eff = min(c.list_k, sc.shape[1])
        idx = np.argsort(-sc_final, axis=1, kind="stable")[:, :k_eff]
        sc_sel = np.take_along_axis(sc, idx, axis=1)
        o2 = np.argsort(-sc_sel, axis=1, kind="stable")      # final list ordered by Hybrid score
        idx = np.take_along_axis(idx, o2, axis=1)
        sc_sel = np.take_along_axis(sc_sel, o2, axis=1)
        idx = np.where(sc_sel > -1e8, idx, -1)
        out = np.full((sc.shape[0], c.list_k), -1, dtype=int)
        out[:, :k_eff] = idx
        return out

    def run_policy(self, seed: int, policy: str, param: float = 0.0) -> Tuple[pd.DataFrame, Dict[str, float]]:
        c = self.cfg
        world = self._generate_world(seed)
        affinities = world["affinities"]
        zeta = world["zeta"]
        is_explorer = world["is_explorer"]
        listings = world["listings"]
        n_listings = len(listings)
        n_inv = c.n_investors

        committed = np.zeros(n_listings, dtype=int)
        funded = np.zeros(n_listings, dtype=bool)
        closed = np.zeros(n_listings, dtype=bool)
        funded_day = np.full(n_listings, -1, dtype=int)
        committed_capital_days = np.zeros(n_listings, dtype=float)
        imp_total = np.zeros(n_listings, dtype=float)
        imp_young = np.zeros(n_listings, dtype=float)
        invs_of: List[List[int]] = [[] for _ in range(n_listings)]
        outstanding = np.zeros(n_inv, dtype=int)

        invested_matrix = np.zeros((n_inv, n_listings), dtype=np.float32)
        inv_total = np.zeros(n_inv, dtype=float)
        inv_sector_counts = np.zeros((n_inv, c.n_sectors), dtype=float)
        inv_rcs_sum = np.zeros(n_inv, dtype=float)
        inv_sap_sum = np.zeros(n_inv, dtype=float)

        U_svd: Optional[np.ndarray] = None
        auc_records = []

        by_day: List[List[int]] = [[] for _ in range(c.horizon_days)]
        for item in listings:
            by_day[item["created_day"]].append(item["id"])
        m_arr_all = np.array([it["m_tickets"] for it in listings])
        sector_all = np.array([it["sector"] for it in listings])
        qb_all = np.array([it["q_base"] for it in listings])
        qo_all = np.array([it["q_obs"] for it in listings])
        first_all = np.array([it["is_first_time"] for it in listings])
        created_all = np.array([it["created_day"] for it in listings])
        prior_all = np.array([it["n_prior"] for it in listings], dtype=float)

        open_set: List[int] = []
        pos_factors = 1.0 / (1.0 + c.pos_decay * np.arange(c.list_k))

        def release(lid):
            for u_ in invs_of[lid]:
                outstanding[u_] -= 1

        for t in range(c.horizon_days):
            active_policy = "Hybrid" if t < c.burnin_days else policy
            active_param = 0.0 if t < c.burnin_days else param

            open_set.extend(by_day[t])
            still_open = []
            for lid in open_set:
                if funded[lid]:
                    continue
                if t >= listings[lid]["expiry_day"]:
                    closed[lid] = True
                    release(lid)
                else:
                    still_open.append(lid)
            open_set = still_open
            if not open_set:
                continue

            open_arr = np.array(open_set, dtype=int)
            n_open = len(open_arr)

            counts_sod = committed[open_arr].astype(float) + prior_all[open_arr]   # visible investor count n_i
            pop_sod = np.minimum(1.0, np.log1p(counts_sod) / np.log(61.0))
            pop_choice = np.minimum(1.0, np.log1p(counts_sod) / np.log(1.0 + 4.0 * c.n0_mean))  # investor-side track-record signal (= pop_sod at n0 = 15)
            ages_sod = t - created_all[open_arr]
            is_new_listing = ages_sod <= c.tau_age
            q70 = np.quantile(counts_sod, 0.70)
            is_tail_listing = counts_sod <= q70
            eligible_stranger = is_new_listing | is_tail_listing
            is_first_arr = first_all[open_arr]
            sectors_arr = sector_all[open_arr]
            q_base_arr = qb_all[open_arr]
            q_obs_arr = qo_all[open_arr]

            if t > 0 and (t % c.svd_refresh_days == 0):
                max_lid = int(open_arr.max()) + 1
                sub_mat = invested_matrix[:, :max_lid]
                rank = min(c.svd_rank, min(sub_mat.shape) - 1)
                if rank >= 1 and np.count_nonzero(sub_mat) > 0:
                    rng_svd = make_rng(seed, 5000 + t)
                    v0 = rng_svd.normal(size=min(sub_mat.shape))
                    u, _, _ = svds(csr_matrix(sub_mat), k=rank, v0=v0)
                    U_svd = u

            rng_choice = make_rng(seed, 1000 + t)

            if U_svd is not None:
                c_open = invested_matrix[:, open_arr]
                cf_norm = self._minmax_norm_rows(U_svd @ (U_svd.T @ c_open))
            else:
                cf_norm = np.zeros((n_inv, n_open), dtype=float)

            sector_shares = np.zeros((n_inv, c.n_sectors), dtype=float)
            has_hist = inv_total > 0
            sector_shares[has_hist] = inv_sector_counts[has_hist] / inv_total[has_hist, None]
            content_raw = sector_shares[:, sectors_arr] + c.grade_weight * q_base_arr[None, :]
            content_norm = self._minmax_norm_rows(content_raw)
            hybrid_score = 0.5 * cf_norm + 0.5 * content_norm

            stranger_u = self._compute_stranger_scores(inv_total, inv_sector_counts, inv_rcs_sum, inv_sap_sum)
            if t == 40 and len(np.unique(is_explorer)) > 1:
                auc_records.append((float(roc_auc_score(is_explorer, stranger_u)),
                                    float(spearmanr(zeta, stranger_u).statistic)))

            already_inv = invested_matrix[:, open_arr] > 0.5
            rec_lists = np.full((n_inv, c.list_k), -1, dtype=int)

            if active_policy == "Random":
                rs = rng_choice.random(size=(n_inv, n_open))
                rs[already_inv] = -1e9
                rec_lists = self._topk(rs, c.list_k)
            elif active_policy == "ExpCap":
                rng_cap = make_rng(seed, 7000 + t)
                batches = np.array_split(rng_cap.permutation(n_inv), 8)
                impressions = np.zeros(n_open, dtype=int)
                cap_limit = active_param * n_inv * c.list_k / max(1, n_open)
                for batch in batches:
                    capped = impressions >= cap_limit
                    scores_b = hybrid_score[batch].copy()
                    scores_b[already_inv[batch]] = -1e9
                    scores_b[:, capped] = -1e9
                    lb = self._topk(scores_b, c.list_k)
                    rec_lists[batch] = lb
                    v = lb[lb >= 0]
                    # impressions accrue after each investor in the original; batch granularity is the spec
                    impressions += np.bincount(v, minlength=n_open)
            elif active_policy in {"Quota", "NewQuota"}:
                r_slots = int(np.round(active_param * c.list_k))
                prot = is_new_listing if active_policy == "Quota" else is_first_arr
                rec_lists = self._quota_lists(hybrid_score, prot, already_inv, r_slots)
            else:
                if active_policy == "Popularity":
                    scores = np.broadcast_to(pop_sod[None, :], (n_inv, n_open)).copy()
                elif active_policy == "CF":
                    scores = cf_norm.copy()
                elif active_policy == "Content":
                    scores = content_norm.copy()
                elif active_policy == "Hybrid":
                    scores = hybrid_score.copy()
                elif active_policy == "PopPenalty":
                    scores = hybrid_score - active_param * pop_sod[None, :]
                elif active_policy == "UCB":
                    scores = hybrid_score + (active_param / np.sqrt(1.0 + counts_sod))[None, :]
                elif active_policy in {"STRIDE", "STRIDE_uniform", "STRIDE_shuffled", "STRIDE_oracle"}:
                    w3 = active_param
                    w1 = w2 = (1.0 - w3) / 2.0
                    if active_policy == "STRIDE_uniform":
                        s_vec = np.full(n_inv, float(stranger_u.mean()))
                    elif active_policy == "STRIDE_shuffled":
                        s_vec = rng_choice.permutation(stranger_u)
                    elif active_policy == "STRIDE_oracle":
                        s_vec = zeta.copy()          # positive control: latent novelty preference
                    else:
                        s_vec = stranger_u
                    s_term = s_vec[:, None] * ((1.0 - pop_sod) * eligible_stranger)[None, :]
                    scores = w1 * cf_norm + w2 * content_norm + w3 * s_term
                else:
                    raise ValueError(f"Unknown policy: {active_policy}")
                scores[already_inv] = -1e9
                rec_lists = self._topk(scores, c.list_k)

            # impressions (exposure) bookkeeping
            valid_rl = rec_lists >= 0
            flat = rec_lists[valid_rl]
            if flat.size:
                cnt = np.bincount(flat, minlength=n_open).astype(float)
                imp_total[open_arr] += cnt
                imp_young[open_arr[is_new_listing]] += cnt[is_new_listing]

            # utilities of listed items (static within the day)
            safe = np.where(valid_rl, rec_lists, 0)
            util = (affinities[np.arange(n_inv)[:, None], sectors_arr[safe]]
                    + c.grade_weight * q_obs_arr[safe]
                    + c.kappa * (1.0 - zeta)[:, None] * pop_choice[safe]
                    + (c.nu * zeta)[:, None] * is_new_listing[safe]
                    - (c.novelty_aversion * (1.0 - zeta))[:, None] * is_new_listing[safe]
                    - c.tau)

            if c.lock_capital:
                budgets_cap = lambda u_: outstanding[u_] < c.max_outstanding
            else:
                budgets_cap = lambda u_: True
            budgets = np.full(n_inv, c.daily_budget, dtype=int)

            def commit(u_, j_):
                lid_ = open_arr[j_]
                committed[lid_] += 1
                budgets[u_] -= 1
                invested_matrix[u_, lid_] = 1.0
                inv_total[u_] += 1.0
                inv_sector_counts[u_, sectors_arr[j_]] += 1.0
                if is_new_listing[j_]:
                    inv_rcs_sum[u_] += 1.0
                inv_sap_sum[u_] += (1.0 - pop_sod[j_])
                invs_of[lid_].append(u_)
                outstanding[u_] += 1
                if committed[lid_] >= m_arr_all[lid_]:
                    funded[lid_] = True
                    funded_day[lid_] = t
                    release(lid_)

            if c.choice_mode == "logit_pos":
                prob = (1.0 / (1.0 + np.exp(-util))) * pos_factors[None, :]
                want = (rng_choice.random(size=(n_inv, c.list_k)) < prob) & valid_rl
                for k in range(c.list_k):
                    inv_order = rng_choice.permutation(n_inv)
                    cand = inv_order[want[inv_order, k]]
                    for u in cand:
                        if budgets[u] <= 0 or not budgets_cap(u):
                            continue
                        j = rec_lists[u, k]
                        lid = open_arr[j]
                        if funded[lid] or invested_matrix[u, lid] > 0.5:
                            continue
                        commit(u, j)
            else:  # limited-attention multinomial logit with outside option
                A = min(c.attn_cap, c.list_k)
                inv_order = rng_choice.permutation(n_inv)
                dr = rng_choice.random(size=(n_inv, c.daily_budget))
                for u in inv_order:
                    seen = [k for k in range(A) if rec_lists[u, k] >= 0]
                    for b in range(c.daily_budget):
                        if budgets[u] <= 0 or not budgets_cap(u):
                            break
                        seen = [k for k in seen if (not funded[open_arr[rec_lists[u, k]]])
                                and invested_matrix[u, open_arr[rec_lists[u, k]]] < 0.5]
                        if not seen:
                            break
                        e = np.exp(util[u, seen])
                        p = e / (1.0 + e.sum())
                        cum = np.cumsum(p)
                        pick = np.searchsorted(cum, dr[u, b], side="right")
                        if pick >= len(seen):
                            break                      # outside option
                        commit(u, rec_lists[u, seen[pick]])

            mask_open = np.array([not funded[l] for l in open_set])
            for lid in np.array(open_set)[mask_open]:
                committed_capital_days[lid] += committed[lid]

        records = []
        ev = (created_all >= c.eval_start_day) & (created_all <= c.eval_end_day)
        for lid in np.where(ev)[0]:
            item = listings[lid]
            is_f = bool(funded[lid])
            pd_l = item["pd_latent"]
            records.append({
                "id": int(lid), "created_day": item["created_day"],
                "is_first_time": item["is_first_time"], "m_tickets": item["m_tickets"],
                "pd_latent": pd_l, "is_creditworthy": pd_l <= c.creditworthy_pd_max,
                "funded": is_f,
                "net_return": item["rate"] * (1.0 - pd_l) - c.lgd * pd_l,
                "expected_loss": c.lgd * pd_l,
                "locked_cap_days": committed_capital_days[lid] if not is_f else 0.0,
                "total_cap_days": committed_capital_days[lid] + (item["m_tickets"] if is_f else 0.0),
                "imp_total": imp_total[lid], "imp_young": imp_young[lid],
            })
        df_eval = pd.DataFrame(records)
        diag = {"stranger_auc": auc_records[0][0] if auc_records else np.nan,
                "stranger_spearman": auc_records[0][1] if auc_records else np.nan}
        return df_eval, diag
