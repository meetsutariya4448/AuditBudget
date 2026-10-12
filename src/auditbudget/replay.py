"""Registered review-budget replay engine.

The evaluator holds a Population (full truth). For every design/budget/repetition it draws one sample of source
indices, registers it with the ReviewGateway, receives a RevealedSample and passes only that object (plus fixed
predictions and known design metadata) to every estimator. All methods, targets and sensitivities in a repetition
share the same sampled sources.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .estimators import FixedScores, estimate_srs, estimate_stratified, serfling_radius, srs_difference, target_arrays
from .review import ReviewGateway
from .sampling import BUDGETS, DESIGN_CODES, SRSDesign, StratifiedDesign, proportional_allocation, rng_for

PAIR_COLS = (0, 3)  # gpt-4-0613 minus llama-2-7b-chat in the fixed generator order


@dataclass(frozen=True)
class Method:
    name: str
    target: str  # global | pair | gen:k | weighted_good
    score: str
    lam: float
    label: str = "primary"
    family: str = "primary"  # primary | pair | sensitivity | slice
    serfling: bool = False


@dataclass
class Population:
    labels_primary: np.ndarray
    labels_nonimplicit: np.ndarray
    eligible_good: np.ndarray
    strata: np.ndarray  # task code per source (0,1,2 alphabetical)
    scores: dict  # name -> (N, 6)
    task_names: tuple = ("Data2txt", "QA", "Summary")
    truth: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return int(self.labels_primary.shape[0])

    def theta(self, m: Method) -> float:
        lab = {"primary": self.labels_primary, "nonimplicit": self.labels_nonimplicit}[m.label].astype(np.float64)
        if m.target == "global":
            return float(lab.mean())
        if m.target == "pair":
            return float((lab[:, PAIR_COLS[0]] - lab[:, PAIR_COLS[1]]).mean())
        if m.target.startswith("gen:"):
            return float(lab[:, int(m.target.split(":")[1])].mean())
        if m.target == "weighted_good":
            E = self.eligible_good.astype(np.float64)
            return float((E * lab).sum() / E.sum())
        raise ValueError(m.target)


def _record(rec: dict, **kw) -> None:
    for k, v in kw.items():
        rec.setdefault(k, []).append(v)


def _est_fields(e, theta):
    return dict(estimate=e.estimate, variance=e.variance, df=e.df, lo_raw=e.lo_raw, hi_raw=e.hi_raw, lo_dom=e.lo_dom, hi_dom=e.hi_dom,
                raw_width=e.raw_width, domain_width=e.domain_width, empty_domain=e.empty_domain, zero_sample_variance=e.zero_sample_variance,
                census=e.census, out_of_domain_estimate=e.out_of_domain_estimate, raw_endpoint_outside=e.raw_endpoint_outside,
                covers=e.covers(theta), theta=theta)


def run_replay(pop: Population, methods: list[Method], R: int, budgets=BUDGETS, designs=("SRS", "STRAT"), task_slices: bool = True,
               progress=None) -> tuple[pd.DataFrame, dict]:
    N = pop.N
    strata_idx = tuple(tuple(np.flatnonzero(pop.strata == h)) for h in range(len(pop.task_names)))
    N_h = tuple(len(s) for s in strata_idx)
    gw = ReviewGateway(pop.labels_primary, pop.labels_nonimplicit, pop.eligible_good, pop.strata)
    elig = gw.eligibility_frame()
    fixed = {k: FixedScores(v, k) for k, v in pop.scores.items()}
    thetas = {m: pop.theta(m) for m in methods}
    Y = pop.labels_primary.astype(np.float64).mean(1)
    task_theta = [float(Y[pop.strata == h].mean()) for h in range(len(N_h))]
    rec: dict = {}
    sample_hashes: dict = {}
    t0 = time.time()
    plan = [(d, b, r) for d in designs for b in budgets for r in range(R)] + [(d, N, 0) for d in designs]
    for d, b, r in plan:
        census = b == N
        if d == "SRS":
            des = SRSDesign(N, b)
            S = des.draw(rng_for("SRS", b, r)) if not census else np.arange(N)
        else:
            alloc = tuple(N_h) if census else proportional_allocation(b, N_h)
            des = StratifiedDesign(strata_idx, alloc)
            S = np.sort(np.concatenate(des.draw(rng_for("STRAT", b, r))))
        sample_hashes.setdefault((d, b), hashlib.sha256())
        sample_hashes[(d, b)].update(S.astype(np.int64).tobytes())
        gw.register_sample(S)
        rs = gw.reveal(S, design=d)
        for m in methods:
            e = (estimate_srs(rs, fixed[m.score], m.lam, m.target, m.label, eligibility=elig) if d == "SRS"
                 else estimate_stratified(rs, fixed[m.score], m.lam, pop.strata, m.target, m.label, eligibility=elig))
            th = thetas[m]
            labels_used = int(rs.eligible_good.sum()) if m.target == "weighted_good" else rs.labels_revealed
            row = dict(design=d, groups=b, rep=r, method=m.name, target=m.target, label=m.label, score=m.score, lam=m.lam, family=m.family,
                       labels_used=labels_used, unavailable=False, **_est_fields(e, th))
            if m.serfling and d == "SRS":
                a, bb = ((-m.lam, 1.0) if m.target != "pair" else (-(1 + m.lam), 1 + m.lam))
                rad = serfling_radius(b, N, a, bb)
                row.update(serfling_covers=bool(abs(e.estimate - th) <= rad), serfling_width=2 * rad)
            else:
                row.update(serfling_covers=np.nan, serfling_width=np.nan)
            _record(rec, **row)
        if task_slices:
            for lam_name, lam in (("human_only", 0.0), ("fixed_shrinkage", pop.truth["lambda_global"])):
                y_s, f_s, f_u = target_arrays(rs, fixed["sigmoid"], "global")
                for h, tname in enumerate(pop.task_names):
                    m_h = rs.strata == h
                    nh = int(m_h.sum())
                    base = dict(design=d, groups=b, rep=r, method=f"task_slice:{tname}:{lam_name}", target=f"task:{tname}", label="primary",
                                score="sigmoid", lam=lam, family="slice", labels_used=6 * nh, serfling_covers=np.nan, serfling_width=np.nan)
                    if nh < 2 and nh != N_h[h]:
                        _record(rec, **base, unavailable=True, **{k: np.nan for k in ("estimate", "variance", "df", "lo_raw", "hi_raw", "lo_dom", "hi_dom",
                                                                                         "raw_width", "domain_width")},
                                empty_domain=False, zero_sample_variance=False, census=False, out_of_domain_estimate=False,
                                raw_endpoint_outside=False, covers=False, theta=task_theta[h])
                        continue
                    # SRS: domain estimate conditional on the realised n_h (descriptive); STRAT: exact within-stratum SRS
                    e = srs_difference(y_s[m_h], f_s[m_h], float(f_u[pop.strata == h].mean()), N_h[h], lam)
                    _record(rec, **base, unavailable=False, **_est_fields(e, task_theta[h]))
        if progress and r % 500 == 0:
            progress(f"{d} n={b} rep {r} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rec)
    meta = {"sample_id_sha256": {f"{d}_{b}": h.hexdigest() for (d, b), h in sample_hashes.items()}, "labels_revealed_total": gw.labels_revealed_total,
            "reveal_calls": gw.reveal_calls, "seconds": round(time.time() - t0, 1), "design_codes": DESIGN_CODES, "N_h": N_h}
    return df, meta


def registered_methods(lam_global: float, lam_pair: float, sens: dict, have_isotonic: bool, have_hhem: bool, hhem_lams: dict | None = None) -> list[Method]:
    M = [Method("human_only", "global", "sigmoid", 0.0, family="primary", serfling=True),
         Method("basic_assisted", "global", "sigmoid", 1.0, family="primary", serfling=True),
         Method("fixed_shrinkage", "global", "sigmoid", lam_global, family="primary", serfling=True),
         Method("pair_human_only", "pair", "sigmoid", 0.0, family="pair", serfling=True),
         Method("pair_basic_assisted", "pair", "sigmoid", 1.0, family="pair", serfling=True),
         Method("pair_fixed_shrinkage", "pair", "sigmoid", lam_pair, family="pair", serfling=True),
         Method("constant_score_lambda1", "global", "constant", 1.0, family="sensitivity"),
         Method("inverted_score_lambda1", "global", "inverted", 1.0, family="sensitivity"),
         Method("nonimplicit_human_only", "global", "sigmoid", 0.0, label="nonimplicit", family="sensitivity"),
         Method("nonimplicit_basic_assisted", "global", "sigmoid", 1.0, label="nonimplicit", family="sensitivity"),
         Method("nonimplicit_fixed_shrinkage", "global", "sigmoid", lam_global, label="nonimplicit", family="sensitivity"),
         Method("weighted_good_human_only", "weighted_good", "sigmoid", 0.0, family="sensitivity"),
         Method("weighted_good_fixed_shrinkage", "weighted_good", "sigmoid", lam_global, family="sensitivity"),
         Method("raw_score_selected_lambda", "global", "raw", sens["raw_global"], family="sensitivity"),
         Method("ablation_no_generator_selected_lambda", "global", "ablation", sens["ablation_global"], family="sensitivity"),
         Method("pair_ablation_no_generator_selected_lambda", "pair", "ablation", sens["ablation_pair"], family="sensitivity"),
         Method("pair_raw_score_selected_lambda", "pair", "raw", sens["raw_pair"], family="sensitivity")]
    if have_isotonic:
        M += [Method("isotonic_selected_lambda", "global", "isotonic", sens["isotonic_global"], family="sensitivity"),
              Method("pair_isotonic_selected_lambda", "pair", "isotonic", sens["isotonic_pair"], family="sensitivity")]
    if have_hhem:
        M += [Method("hhem_challenger_selected_lambda", "global", "hhem", hhem_lams["global"], family="challenger"),
              Method("hhem_challenger_lambda1", "global", "hhem", 1.0, family="challenger"),
              Method("pair_hhem_challenger_selected_lambda", "pair", "hhem", hhem_lams["pair"], family="challenger")]
    for k in range(6):
        M += [Method(f"generator_slice:{k}:human_only", f"gen:{k}", "sigmoid", 0.0, family="slice"),
              Method(f"generator_slice:{k}:fixed_shrinkage", f"gen:{k}", "sigmoid", lam_global, family="slice")]
    return M
