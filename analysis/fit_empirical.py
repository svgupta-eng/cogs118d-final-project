"""Fit all candidate models (incl. the Confirmation + Perseveration extension)
to the Palminteri et al. (2017) open data, compare BIC, and run posterior
predictive checks.

Usage: python -m analysis.fit_empirical <data_dir> <out_dir>

Uses the same model definitions, bounds and BIC convention as src/recovery.py
(BIC = k ln(192) + 2 NLL; Q starts at 0 per cue pair; pi is added to the logit
of the previous choice within the same cue pair). A fast numpy likelihood is
used here and checked against src.recovery.compute_nll at start-up.
"""
import sys
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import minimize
from scipy import stats

from src.recovery import compute_nll, vector_to_params, get_bounds_and_init

DATA, OUT = sys.argv[1], sys.argv[2]
N_RESTARTS = 15


# ---------------------------------------------------------------- data
def load(fname, counterfactual):
    m = sio.loadmat(f"{DATA}/{fname}")
    subs = []
    for s in range(m["cho"].shape[1]):
        cho = m["cho"][0, s].ravel().astype(int)
        sta = m["sta"][0, s].ravel().astype(int)
        con = m["con"][0, s].ravel().astype(int)
        out = m["out"][0, s].ravel().astype(float)
        cou = m["cou"][0, s].ravel().astype(float) if counterfactual else np.full(len(cho), np.nan)
        tic = np.zeros(len(cho), dtype=int)
        for st in np.unique(sta):
            idx = np.where(sta == st)[0]
            tic[idx] = np.arange(1, len(idx) + 1)
        subs.append(pd.DataFrame({
            "participant_id": s + 1, "session": (sta - 1) // 4 + 1, "context_order": sta,
            "condition_code": con, "trial_in_context": tic, "choice": cho - 1,
            "r_chosen": out, "r_unchosen": cou,
        }))
    return subs


def to_arrays(df):
    return (df["context_order"].to_numpy(), df["choice"].to_numpy(),
            df["r_chosen"].to_numpy(), df["r_unchosen"].to_numpy())


# ---------------------------------------------------------------- likelihood
def nll_fast(theta, arrs, model, cf):
    p = vector_to_params(theta, model, cf)
    sta, cho, rc, ru = arrs
    Q = np.zeros((9, 2))
    prev = np.full(9, -1)
    ll = 0.0
    for t in range(len(cho)):
        s, c = sta[t], cho[t]
        u = 1 - c
        logit = p.beta * (Q[s, c] - Q[s, u])
        if prev[s] >= 0 and p.perseveration != 0.0:
            logit += p.perseveration * (1 if prev[s] == c else -1)
        ll -= np.logaddexp(0.0, -logit)
        pe = rc[t] - Q[s, c]
        Q[s, c] += (p.alpha_c_pos if pe >= 0 else p.alpha_c_neg) * pe
        if cf:
            peu = ru[t] - Q[s, u]
            Q[s, u] += (p.alpha_u_pos if peu >= 0 else p.alpha_u_neg) * peu
        prev[s] = c
    return -ll


def fit_one(args):
    df, model, cf, seed = args
    arrs = to_arrays(df)
    bounds, x0 = get_bounds_and_init(model, cf)
    rng = np.random.default_rng(seed)
    starts = [x0] + [np.array([rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo))
                               for lo, hi in bounds]) for _ in range(N_RESTARTS - 1)]
    best = None
    for x in starts:
        r = minimize(nll_fast, x, args=(arrs, model, cf), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    k = len(best.x)
    return {"pid": int(df["participant_id"].iloc[0]), "model": model, "nll": float(best.fun),
            "bic": float(k * np.log(len(df)) + 2 * best.fun), "k": k, "theta": best.x.tolist()}


# ---------------------------------------------------------------- simulation on the real design
def reward_prob(con, tic):
    """P(+1) for option index 0 and 1 (= cho 1, 2 in the raw data)."""
    if con == 1:
        return 0.5, 0.5
    if con in (2, 3):
        return 0.25, 0.75
    return (0.17, 0.83) if tic <= 12 else (0.83, 0.17)


def simulate_on_design(df, theta, model, cf, rng, return_outcomes=False):
    p = vector_to_params(np.asarray(theta), model, cf)
    sta, con, tic = df["context_order"].to_numpy(), df["condition_code"].to_numpy(), df["trial_in_context"].to_numpy()
    Q = np.zeros((9, 2)); prev = np.full(9, -1)
    cho = np.zeros(len(sta), dtype=int)
    rc = np.zeros(len(sta)); ru = np.zeros(len(sta))
    for t in range(len(sta)):
        s = sta[t]
        logits = p.beta * Q[s].copy()
        if prev[s] >= 0:
            logits[prev[s]] += p.perseveration
        p1 = 1 / (1 + np.exp(-(logits[1] - logits[0])))
        c = int(rng.random() < p1); u = 1 - c
        pr = reward_prob(con[t], tic[t])
        r = [1.0 if rng.random() < pr[0] else -1.0, 1.0 if rng.random() < pr[1] else -1.0]
        pe = r[c] - Q[s, c]
        Q[s, c] += (p.alpha_c_pos if pe >= 0 else p.alpha_c_neg) * pe
        if cf:
            peu = r[u] - Q[s, u]
            Q[s, u] += (p.alpha_u_pos if peu >= 0 else p.alpha_u_neg) * peu
        prev[s] = c
        cho[t] = c; rc[t] = r[c]; ru[t] = r[u]
    return (cho, rc, ru) if return_outcomes else cho


def measures(cho, df):
    """Same definitions as analysis/signature.py (cho here is 0/1)."""
    sta, con = df["context_order"].to_numpy(), df["condition_code"].to_numpy()
    pref, asym, rev1, rev2, curves = [], [], [], [], []
    for st in np.unique(sta):
        idx = np.where(sta == st)[0]
        ch = cho[idx]; c = con[idx[0]]
        if c == 1:
            p1 = np.mean(ch == 0); pref.append(max(p1, 1 - p1))
        elif c in (2, 3):
            asym.append(np.mean(ch == 1))
        else:
            correct = np.where(np.arange(len(ch)) < 12, ch == 1, ch == 0)
            rev1.append(correct[:12].mean()); rev2.append(correct[12:].mean()); curves.append(correct)
    return dict(pref=np.mean(pref), asym=np.mean(asym), rev1=np.mean(rev1), rev2=np.mean(rev2),
                curve=np.mean(curves, axis=0))


def ppc(subs, fits_by_pid, model, cf, n_sim=100, seed=7):
    rng = np.random.default_rng(seed)
    per_sub = []
    for df in subs:
        th = fits_by_pid[int(df["participant_id"].iloc[0])]
        ms = [measures(simulate_on_design(df, th, model, cf, rng), df) for _ in range(n_sim)]
        per_sub.append({k: np.mean([m[k] for m in ms], axis=0) for k in ms[0]})
    return per_sub


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    # Exp. 1 has no unchosen outcome: Full reduces to (beta, aC+, aC-) and the
    # Confirmation + Perseveration model reduces to (beta, aC+, aC-, pi).
    exps = {
        "exp1_partial": (load("P2017a.mat", False), False, ["one", "full", "perseveration"]),
        "exp2_complete": (load("P2017b.mat", True), True,
                          ["one", "information", "valence", "confirmation", "full", "perseveration"]),
    }

    # sanity check: fast NLL == repo NLL
    df0 = exps["exp2_complete"][0][0]
    for model, th in [("confirmation", [4.0, 0.4, 0.1]), ("perseveration", [4.0, 0.4, 0.1, 0.8]),
                      ("full", [3.0, 0.5, 0.2, 0.3, 0.6])]:
        a = nll_fast(np.array(th), to_arrays(df0), model, True)
        b = compute_nll(df0, vector_to_params(np.array(th), model, True), True)
        assert abs(a - b) < 1e-6, (model, a, b)
    print("likelihood check passed")

    results = {}
    with Pool() as pool:
        for name, (subs, cf, models) in exps.items():
            jobs = [(df, m, cf, 1000 + 37 * i + j) for j, m in enumerate(models) for i, df in enumerate(subs)]
            res = pool.map(fit_one, jobs)
            results[name] = res
            print(name, "done")
    json.dump(results, open(f"{OUT}/empirical_fits.json", "w"), indent=1)

    # PPC for Exp. 2 with Confirmation and Confirmation + Perseveration
    subs2 = exps["exp2_complete"][0]
    out = {}
    for m in ["confirmation", "perseveration"]:
        fits = {r["pid"]: r["theta"] for r in results["exp2_complete"] if r["model"] == m}
        out[m] = ppc(subs2, fits, m, True)
    data_meas = [measures(df["choice"].to_numpy(), df) for df in subs2]
    np.save(f"{OUT}/ppc_exp2.npy", {"data": data_meas, **out}, allow_pickle=True)
    print("ppc done")
