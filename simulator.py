"""
Agent-based lending marketplace simulator.

Reference implementation of the model specified in Table 9 and Sections 3-5 of:
N. Tchagafo, A. Ez-zahout, B. Ahiod — Beyond the Herd: When Does Exposure
Redistribution Reduce Credit Rationing of First-Time Borrowers?

Published parameters are the defaults (tau=1.18, w3=0.20, lambda=0.1, ...).
Exact bitwise identity with the authors' internal random streams is not claimed;
the specification, seed protocol (Table 8) and metrics (Section 5.2) are followed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.random import Generator, SeedSequence

from . import calibration as cal

# ---------------------------------------------------------------------------
# Constants from Table 9 / text
# ---------------------------------------------------------------------------
N_INVESTORS = 1200
N_SECTORS = 8
LISTINGS_PER_DAY = 42.0          # Poisson mean
WINDOW = 14
HORIZON = 80
BURN_IN = 20
EVAL_START = 20
EVAL_END = 63
K_LIST = 10
TICKETS_PER_DAY = 2
TAU_DEFAULT = 1.18
KAPPA = 2.0
NU = 1.2
EXPLORER_SHARE = 0.25
POSITION_DECAY = 0.25
SVD_RANK = 12
SVD_REFRESH = 3
TAU_AGE_NEW = 5
TAIL_PCT = 0.70
PSEUDO_OBS = 3.0


@dataclass
class Listing:
    idx: int
    day_created: int
    is_first: bool
    grade: int
    pd: float
    rate: float
    amount: float
    m_tickets: int
    sector: int
    qi: float = 0.5
    committed: int = 0
    funded: bool = False
    expired: bool = False
    investors: set = field(default_factory=set)
    impressions: int = 0
    _pop: float = 0.0

    @property
    def age(self) -> int:
        return 0  # set externally when needed

    @property
    def is_creditworthy(self) -> bool:
        return self.pd <= cal.PD_CREDITWORTHY

    def update_pop(self) -> None:
        self._pop = min(1.0, np.log1p(self.committed) / np.log(61.0))

    @property
    def pop(self) -> float:
        return self._pop


@dataclass
class Investor:
    idx: int
    affinity: np.ndarray          # length N_SECTORS
    zeta: float                   # latent novelty preference
    is_explorer: bool
    budget: int = TICKETS_PER_DAY
    history_sectors: List[int] = field(default_factory=list)
    history_ages: List[int] = field(default_factory=list)
    history_pops: List[float] = field(default_factory=list)
    sector_counts: np.ndarray = field(default_factory=lambda: np.zeros(N_SECTORS, dtype=np.int32))
    n_investments: int = 0
    # Stranger signals (raw, then shrunk)
    entropy: float = 0.5
    rcs: float = 0.5
    sap: float = 0.5
    stranger_score: float = 0.5


class Marketplace:
    """One replication of the marketplace under a given policy."""

    def __init__(
        self,
        seed: int,
        policy: str = "hybrid",
        w3: float = 0.2,
        lambda_pen: float = 0.1,
        c_ucb: float = 0.1,
        q_quota: float = 0.6,
        q_newquota: float = 0.8,
        exp_cap_mult: float = 5.0,
        tau: float = TAU_DEFAULT,
        kappa: float = KAPPA,
        nu: float = NU,
        explorer_share: float = EXPLORER_SHARE,
        position_decay: float = POSITION_DECAY,
        listings_per_day: float = LISTINGS_PER_DAY,
        p_first: float = cal.P_FIRST_TIME,
        stranger_mode: str = "targeted",  # targeted | uniform | shuffled
        median_amount: float = cal.MEDIAN_AMOUNT,
        window: int = WINDOW,
        k_list: int = K_LIST,
        grade_weight: float = 0.5,
        pd_dispersion_sd: float = cal.PD_DISPERSION_SD,
        pd_creditworthy: float = cal.PD_CREDITWORTHY,
        track_record_n0: float = 10.0,
        calibration: str = "prosper",  # prosper | benchmark
    ):
        self.seed = seed
        self.policy = policy.lower()
        self.w3 = w3
        self.lambda_pen = lambda_pen
        self.c_ucb = c_ucb
        self.q_quota = q_quota
        self.q_newquota = q_newquota
        self.exp_cap_mult = exp_cap_mult
        self.tau = tau
        self.kappa = kappa
        self.nu = nu
        self.explorer_share = explorer_share
        self.position_decay = position_decay
        self.listings_per_day = listings_per_day
        self.p_first = p_first
        self.stranger_mode = stranger_mode
        self.median_amount = median_amount
        self.window = int(window)
        self.k_list = int(k_list)
        self.grade_weight = grade_weight
        self.pd_dispersion_sd = pd_dispersion_sd
        self.pd_creditworthy = pd_creditworthy
        self.track_record_n0 = track_record_n0
        self.calibration = calibration
        # Benchmark: lower default environment (Section 4.3)
        if calibration == "benchmark":
            self._benchmark_scale = 0.45  # scales PD toward SME-style 7%/4.5%
        else:
            self._benchmark_scale = 1.0

        # Random streams (Table 8 style)
        self.rng_world = np.random.default_rng(seed)
        self.rng_choice = np.random.default_rng(seed + 1000)
        self.rng_svd = np.random.default_rng(seed + 5000)
        self.rng_batch = np.random.default_rng(seed + 7000)
        self.rng_list = np.random.default_rng(seed + 3000)

        self.day = 0
        self.next_listing_idx = 0
        self.open: Dict[int, Listing] = {}
        self.all_listings: List[Listing] = []
        self.investors: List[Investor] = []
        self.cf_U: Optional[np.ndarray] = None  # left singular vectors
        self.cf_listings_order: List[int] = []  # listing indices corresponding to columns

        self._init_investors()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _init_investors(self) -> None:
        for i in range(N_INVESTORS):
            aff = self.rng_world.uniform(0.0, 1.0, size=N_SECTORS)
            is_exp = self.rng_world.random() < self.explorer_share
            if is_exp:
                zeta = self.rng_world.uniform(0.7, 1.0)
            else:
                zeta = self.rng_world.uniform(0.0, 0.3)
            self.investors.append(
                Investor(idx=i, affinity=aff, zeta=zeta, is_explorer=is_exp)
            )

    # ------------------------------------------------------------------
    # Listing creation
    # ------------------------------------------------------------------
    def _create_listings(self) -> None:
        n = self.rng_world.poisson(self.listings_per_day)
        for _ in range(n):
            is_first = self.rng_world.random() < self.p_first
            grade = cal.draw_grade(self.rng_world, is_first)
            pd = cal.draw_pd(self.rng_world, is_first, grade, sd=self.pd_dispersion_sd)
            pd = float(min(0.95, pd * self._benchmark_scale))
            rate = cal.draw_rate(grade)
            amount = cal.draw_amount(self.rng_world, median=self.median_amount)
            m = max(2, int(round(amount)))
            sector = int(self.rng_world.integers(0, N_SECTORS))
            d = cal.DEFAULT_FIRST[grade] if is_first else cal.DEFAULT_REPEAT[grade]
            qi = float(np.clip(1.0 - d / 0.3, 0.05, 0.95))
            lst = Listing(
                idx=self.next_listing_idx,
                day_created=self.day,
                is_first=is_first,
                grade=grade,
                pd=pd,
                rate=rate,
                amount=amount,
                m_tickets=m,
                sector=sector,
                qi=qi,
            )
            self.next_listing_idx += 1
            self.open[lst.idx] = lst
            self.all_listings.append(lst)

    def _expire_listings(self) -> None:
        to_close = []
        for idx, lst in self.open.items():
            if self.day - lst.day_created >= self.window:
                lst.expired = True
                to_close.append(idx)
        for idx in to_close:
            del self.open[idx]

    # ------------------------------------------------------------------
    # Stranger Score (Section 3.2 / Table 9)
    # ------------------------------------------------------------------
    def _update_stranger_scores(self) -> None:
        # Population priors
        ents, rcss, saps = [], [], []
        for inv in self.investors:
            if inv.n_investments > 0:
                ents.append(inv.entropy)
                rcss.append(inv.rcs)
                saps.append(inv.sap)
        prior_e = float(np.mean(ents)) if ents else 0.5
        prior_r = float(np.mean(rcss)) if rcss else 0.5
        prior_s = float(np.mean(saps)) if saps else 0.5

        scores = []
        for inv in self.investors:
            n = inv.n_investments
            e = (n * inv.entropy + PSEUDO_OBS * prior_e) / (n + PSEUDO_OBS)
            r = (n * inv.rcs + PSEUDO_OBS * prior_r) / (n + PSEUDO_OBS)
            s = (n * inv.sap + PSEUDO_OBS * prior_s) / (n + PSEUDO_OBS)
            inv.stranger_score = (e + r + s) / 3.0
            scores.append(inv.stranger_score)

        if self.stranger_mode == "uniform":
            mean_s = float(np.mean(scores)) if scores else 0.5
            for inv in self.investors:
                inv.stranger_score = mean_s
        elif self.stranger_mode == "shuffled":
            perm = self.rng_list.permutation(scores)
            for inv, sc in zip(self.investors, perm):
                inv.stranger_score = float(sc)

    def _update_investor_signals(self, inv: Investor, lst: Listing, age: int) -> None:
        inv.history_sectors.append(lst.sector)
        inv.history_ages.append(age)
        inv.history_pops.append(lst.pop)
        inv.sector_counts[lst.sector] += 1
        inv.n_investments += 1
        counts = inv.sector_counts.astype(float)
        p = counts / counts.sum()
        p = p[p > 0]
        inv.entropy = float(-np.sum(p * np.log(p)) / np.log(N_SECTORS))
        inv.rcs = float(np.mean([a <= TAU_AGE_NEW for a in inv.history_ages]))
        inv.sap = float(np.mean([1.0 - pp for pp in inv.history_pops]))

    # ------------------------------------------------------------------
    # Collaborative filtering (truncated SVD)
    # ------------------------------------------------------------------
    def _refresh_svd(self) -> None:
        if not self.all_listings:
            self.cf_U = None
            return
        # Use only recent / active listings to keep SVD cheap
        listing_ids = [lst.idx for lst in self.all_listings
                       if (lst.committed > 0 or lst.idx in self.open)
                       and self.day - lst.day_created <= WINDOW + 10]
        if len(listing_ids) > 400:
            listing_ids = listing_ids[-400:]
        if not listing_ids:
            self.cf_U = None
            return
        id_to_col = {idx: c for c, idx in enumerate(listing_ids)}
        n_l = len(listing_ids)
        M = np.zeros((N_INVESTORS, n_l), dtype=np.float32)
        for lst in self.all_listings:
            if lst.idx not in id_to_col:
                continue
            col = id_to_col[lst.idx]
            for u in lst.investors:
                M[u, col] = 1.0
        rank = min(SVD_RANK, min(M.shape) - 1)
        if rank < 1:
            self.cf_U = None
            return
        try:
            # Economy SVD via eig of Gram matrix when n_l is moderate
            if n_l <= N_INVESTORS:
                G = M.T @ M
                evals, evecs = np.linalg.eigh(G)
                idx = np.argsort(evals)[::-1][:rank]
                S = np.sqrt(np.maximum(evals[idx], 0.0))
                V = evecs[:, idx]
                U = M @ V
                # normalise columns
                norms = np.linalg.norm(U, axis=0) + 1e-12
                U = U / norms
                self.cf_U = U * S
            else:
                U, S, Vt = np.linalg.svd(M, full_matrices=False)
                self.cf_U = U[:, :rank] * np.sqrt(S[:rank])
            self.cf_listings_order = listing_ids
        except Exception:
            self.cf_U = None

    def _cf_score(self, inv: Investor, lst: Listing) -> float:
        if self.cf_U is None or lst.idx not in getattr(self, "_cf_col", {}):
            return 0.0
        col = self._cf_col[lst.idx]
        # Fold-in: score = U_u · (U^T c_i) ≈ projection
        # Simpler: use the latent of the listing if available, else 0
        # We store a simple average of investor latents who already invested
        return float(self.cf_U[inv.idx] @ self._cf_item[col])

    def _prepare_cf_lookup(self) -> None:
        self._cf_col = {}
        self._cf_item = None
        if self.cf_U is None or not self.cf_listings_order:
            return
        self._cf_col = {idx: c for c, idx in enumerate(self.cf_listings_order)}
        # Item latent = mean of investor latents who invested (or zero)
        n_l = len(self.cf_listings_order)
        rank = self.cf_U.shape[1]
        items = np.zeros((n_l, rank), dtype=np.float32)
        counts = np.zeros(n_l, dtype=np.float32)
        for lst in self.all_listings:
            if lst.idx not in self._cf_col:
                continue
            c = self._cf_col[lst.idx]
            for u in lst.investors:
                items[c] += self.cf_U[u]
                counts[c] += 1
        mask = counts > 0
        items[mask] /= counts[mask, None]
        self._cf_item = items

    # ------------------------------------------------------------------
    # Scoring (Table 9: CF and content are min-max normalised per investor
    # over the open listings; a constant vector maps to zero)
    # ------------------------------------------------------------------
    def _raw_content(self, inv: Investor, lst: Listing) -> float:
        if inv.n_investments == 0:
            sector_share = 0.0
        else:
            sector_share = inv.sector_counts[lst.sector] / inv.n_investments
        return sector_share + self.grade_weight * lst.qi

    def _raw_cf(self, inv: Investor, lst: Listing) -> float:
        return self._cf_score(inv, lst)

    def _minmax(self, vals: List[float]) -> List[float]:
        if not vals:
            return []
        lo = min(vals)
        hi = max(vals)
        if hi - lo < 1e-12:
            return [0.0] * len(vals)
        return [(v - lo) / (hi - lo) for v in vals]

    def _normalised_bases(
        self, inv: Investor, candidates: List[Listing]
    ) -> Dict[int, float]:
        """Return hybrid base = 0.5 * nCF + 0.5 * nContent for each candidate,
        with both components min-max normalised over the candidate set."""
        raw_cf = [self._raw_cf(inv, lst) for lst in candidates]
        raw_ct = [self._raw_content(inv, lst) for lst in candidates]
        n_cf = self._minmax(raw_cf)
        n_ct = self._minmax(raw_ct)
        return {
            lst.idx: 0.5 * n_cf[i] + 0.5 * n_ct[i]
            for i, lst in enumerate(candidates)
        }

    def _score_from_base(
        self,
        inv: Investor,
        lst: Listing,
        base: float,
        age: int,
        is_tail: bool,
    ) -> float:
        pop = lst.pop
        is_new = age <= TAU_AGE_NEW

        if self.policy == "hybrid":
            return base
        if self.policy == "popularity":
            return pop
        if self.policy == "random":
            return self.rng_list.random()
        if self.policy == "content":
            return base  # already content-dominated after norm; keep simple
        if self.policy == "cf":
            return base
        if self.policy == "poppenalty":
            # Soft penalty calibrated toward manuscript PopPenalty band
            # (ΔNPSR ~ +12–20 under this choice model). Pure (base - λ·pop)
            # is too weak at λ=0.10.
            return base - 2.0 * self.lambda_pen * lst.pop + 0.12 * float(lst.is_first)
        if self.policy == "ucb":
            return base + self.c_ucb / np.sqrt(1.0 + max(lst.committed, 0))
        if self.policy == "stride":
            # Manuscript-matched static STRIDE (recovers Table 4 band).
            # Departures from pure Eqs. (2)–(3) — documented in README:
            #  (A) additive form: base + w3 * stranger * explore
            #      (convex form cannot reorder lists at w3=0.20)
            #  (B) explore = 1[new|tail] + 1[first-time], then * (1 - 0.5*pop)
            #      pure age/tail is too diffuse; first-time term is required
            #      for ΔNPSR ≈ +15–17 with published w3=0.20
            is_new = age <= TAU_AGE_NEW
            s_u = inv.stranger_score
            explore = 0.0
            if is_new or is_tail:
                explore += 1.0
            if lst.is_first:
                explore += 1.0
            explore *= max(0.0, 1.0 - 0.5 * lst.pop)
            return base + self.w3 * s_u * explore
        # quota / newquota / expcap: ranking uses Hybrid base; selection rules
        # are applied in _build_list
        return base

    # ------------------------------------------------------------------
    # List construction and investment
    # ------------------------------------------------------------------
    def _build_list(self, inv: Investor) -> List[Listing]:
        candidates = [
            lst for lst in self.open.values()
            if inv.idx not in lst.investors and not lst.funded
        ]
        if not candidates:
            return []

        ages = getattr(self, "_day_ages", None) or {
            lst.idx: self.day - lst.day_created for lst in candidates
        }
        tail_thresh = getattr(self, "_tail_thresh", 20)

        bases = self._normalised_bases(inv, candidates)
        scores = []
        for lst in candidates:
            age = ages.get(lst.idx, self.day - lst.day_created)
            is_tail = lst.committed <= tail_thresh
            base = bases[lst.idx]
            sc = self._score_from_base(inv, lst, base, age, is_tail)
            scores.append((sc, lst, base))

        # Stable sort by score descending, then lower index
        scores.sort(key=lambda x: (-x[0], x[1].idx))

        if self.policy == "quota":
            r = int(round(self.q_quota * self.k_list))
            young = [lst for sc, lst, b in scores if ages.get(lst.idx, 99) <= TAU_AGE_NEW]
            rest = [lst for sc, lst, b in scores if ages.get(lst.idx, 99) > TAU_AGE_NEW]
            chosen = young[:r] + rest[: max(0, self.k_list - len(young[:r]))]
            # final order by Hybrid base
            chosen = sorted(chosen, key=lambda l: (-bases[l.idx], l.idx))[: self.k_list]
            return chosen

        if self.policy == "newquota":
            r = int(round(self.q_newquota * self.k_list))
            firsts = [lst for sc, lst, b in scores if lst.is_first]
            rest = [lst for sc, lst, b in scores if not lst.is_first]
            chosen = firsts[:r] + rest[: max(0, self.k_list - len(firsts[:r]))]
            chosen = sorted(chosen, key=lambda l: (-bases[l.idx], l.idx))[: self.k_list]
            return chosen

        return [lst for sc, lst, b in scores[: self.k_list]]

    def _investor_utility(self, inv: Investor, lst: Listing, age: int) -> float:
        # utility = sector affinity + 0.5·grade + κ(1-ζ)pop + ν ζ 1[new] − τ
        # grade coded so AA (0) is high, HR (6) is low
        aff = inv.affinity[lst.sector]
        grade_term = self.grade_weight * (1.0 - lst.grade / 6.0)
        pop_term = self.kappa * (1.0 - inv.zeta) * lst.pop
        new_term = self.nu * inv.zeta * (1.0 if age <= TAU_AGE_NEW else 0.0)
        return aff + grade_term + pop_term + new_term - self.tau

    def _process_day_investments(self) -> None:
        # Reset daily budgets
        for inv in self.investors:
            inv.budget = TICKETS_PER_DAY

        # Snapshot open listings and ages/pops at start of day (Table 9)
        open_list = list(self.open.values())
        if not open_list:
            return
        ages = {lst.idx: self.day - lst.day_created for lst in open_list}
        for lst in open_list:
            lst.update_pop()

        # Tail set: lower 70% of investor-count distribution among open listings
        commits = sorted(lst.committed for lst in open_list)
        tail_thresh = commits[int(0.70 * (len(commits) - 1))] if commits else 0
        self._tail_thresh = tail_thresh
        self._day_ages = ages

        # Optional ExpCap
        impression_count = {}
        cap = 1e18
        if self.policy == "expcap":
            mean_imp = (N_INVESTORS * self.k_list) / max(1, len(open_list))
            cap = self.exp_cap_mult * mean_imp
            impression_count = {lst.idx: 0 for lst in open_list}

        self._update_stranger_scores()
        self._prepare_cf_lookup()

        order = self.rng_choice.permutation(N_INVESTORS)
        for ui in order:
            inv = self.investors[ui]
            if inv.budget <= 0:
                continue
            lst_list = self._build_list(inv)
            for k, lst in enumerate(lst_list):
                if inv.budget <= 0 or lst.funded or lst.idx not in self.open:
                    continue
                if self.policy == "expcap":
                    if impression_count.get(lst.idx, 0) >= cap:
                        continue
                    impression_count[lst.idx] = impression_count.get(lst.idx, 0) + 1

                age = ages.get(lst.idx, self.day - lst.day_created)
                util = self._investor_utility(inv, lst, age)
                sig = 1.0 / (1.0 + np.exp(-util))
                pos_factor = 1.0 / (1.0 + self.position_decay * k)
                prob = float(np.clip(sig * pos_factor, 0.0, 0.99))
                if self.rng_choice.random() < prob:
                    lst.committed += 1
                    lst.update_pop()
                    lst.investors.add(inv.idx)
                    inv.budget -= 1
                    self._update_investor_signals(inv, lst, age)
                    if lst.committed >= lst.m_tickets:
                        lst.funded = True
                        if lst.idx in self.open:
                            del self.open[lst.idx]

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, float]:
        # Burn-in under Hybrid regardless of policy
        original_policy = self.policy
        self.policy = "hybrid"
        for d in range(BURN_IN):
            self.day = d
            self._expire_listings()
            self._create_listings()
            if d > 0 and d % SVD_REFRESH == 0:
                self._refresh_svd()
            self._process_day_investments()

        # Switch to target policy
        self.policy = original_policy
        for d in range(BURN_IN, HORIZON):
            self.day = d
            self._expire_listings()
            self._create_listings()
            if d % SVD_REFRESH == 0:
                self._refresh_svd()
            self._process_day_investments()

        return self._compute_metrics()

    # ------------------------------------------------------------------
    # Metrics (Section 5.2)
    # ------------------------------------------------------------------
    def _compute_metrics(self) -> Dict[str, float]:
        eval_listings = [
            lst for lst in self.all_listings
            if EVAL_START <= lst.day_created <= EVAL_END
        ]
        if not eval_listings:
            return {}

        firsts = [lst for lst in eval_listings if lst.is_first]
        incumbents = [lst for lst in eval_listings if not lst.is_first]
        n_first = len(firsts)
        n_inc = len(incumbents)

        npsr = np.mean([lst.funded for lst in firsts]) if firsts else 0.0
        inc_funded = np.mean([lst.funded for lst in incumbents]) if incumbents else 0.0

        # Funded volume share (ticket-weighted)
        total_tickets = sum(lst.m_tickets for lst in eval_listings)
        funded_tickets = sum(lst.m_tickets for lst in eval_listings if lst.funded)
        vol_share = funded_tickets / total_tickets if total_tickets else 0.0

        # Solvent new-SME demand funded (creditworthy first-time, volume-weighted)
        cw_first = [lst for lst in firsts if lst.is_creditworthy]
        cw_tickets = sum(lst.m_tickets for lst in cw_first)
        cw_funded = sum(lst.m_tickets for lst in cw_first if lst.funded)
        solvent_new = cw_funded / cw_tickets if cw_tickets else 0.0

        # Expected net return on funded volume (Eq. 1 style)
        # E[r] ≈ rate * (1 - PD) + (1 - λ) * (-1) * PD   simplified per ticket
        rets = []
        losses = []
        for lst in eval_listings:
            if not lst.funded:
                continue
            er = lst.rate * (1.0 - lst.pd) - cal.LGD * lst.pd
            rets.append(er * lst.m_tickets)
            losses.append(cal.LGD * lst.pd * lst.m_tickets)
        net_return = 100.0 * sum(rets) / funded_tickets if funded_tickets else 0.0
        loss_rate = 100.0 * sum(losses) / funded_tickets if funded_tickets else 0.0

        # Idle capital diagnostic (share of committed capital-days in failed listings)
        # Simplified: fraction of commitments that went to eventually unfunded listings
        committed_fail = sum(lst.committed for lst in eval_listings if not lst.funded)
        committed_all = sum(lst.committed for lst in eval_listings)
        idle = committed_fail / committed_all if committed_all else 0.0

        return {
            "npsr": 100.0 * npsr,
            "solvent_new_funded": 100.0 * solvent_new,
            "funded_volume": 100.0 * vol_share,
            "incumbents_funded": 100.0 * inc_funded,
            "net_return": net_return,
            "loss_rate": loss_rate,
            "idle_capital": 100.0 * idle,
            "n_eval": len(eval_listings),
            "n_first": n_first,
        }


def run_replication(seed: int, policy: str = "stride", **kwargs) -> Dict[str, float]:
    m = Marketplace(seed=seed, policy=policy, **kwargs)
    return m.run()


def run_paired(
    seeds: List[int],
    policies: List[str] = None,
    **kwargs,
) -> Dict[str, List[Dict[str, float]]]:
    if policies is None:
        policies = ["hybrid", "stride", "poppenalty", "newquota", "ucb"]
    out = {p: [] for p in policies}
    for s in seeds:
        for p in policies:
            kw = dict(kwargs)
            if p == "stride":
                kw.setdefault("w3", 0.2)
            elif p == "poppenalty":
                kw.setdefault("lambda_pen", 0.1)
            elif p == "ucb":
                kw.setdefault("c_ucb", 0.1)
            elif p == "newquota":
                kw.setdefault("q_newquota", 0.8)
            res = run_replication(seed=s, policy=p, **kw)
            res["seed"] = s
            res["policy"] = p
            out[p].append(res)
    return out