"""Summarize results/empirical_fits.json and results/ppc_exp2.npy into stats text."""
import json, sys
import numpy as np
from scipy import stats
OUT = sys.argv[1]
R = json.load(open(f"{OUT}/empirical_fits.json"))
sem = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))
L = []
names = {"one": ["beta","a"], "information": ["beta","aC","aU"], "valence": ["beta","a+","a-"],
         "confirmation": ["beta","aCON","aDIS"], "perseveration": ["beta","aCON","aDIS","pi"],
         "full": ["beta","aC+","aC-","aU+","aU-"]}
for exp, res in R.items():
    models = list(dict.fromkeys(r["model"] for r in res))
    B = {m: np.array([r["bic"] for r in sorted(res, key=lambda r: r["pid"]) if r["model"] == m]) for m in models}
    T = {m: np.array([r["theta"] for r in sorted(res, key=lambda r: r["pid"]) if r["model"] == m]) for m in models}
    L.append(f"## {exp}")
    allB = np.vstack([B[m] for m in models])
    wins = np.argmin(allB, axis=0)
    for i, m in enumerate(models):
        nm = names[m] if not (exp.startswith("exp1") and m == "full") else ["beta","aC+","aC-"]
        if exp.startswith("exp1") and m == "perseveration": nm = ["beta","aC+","aC-","pi"]
        L.append(f"{m:14s} k={T[m].shape[1]} sumBIC={B[m].sum():8.1f} meanBIC={B[m].mean():6.1f} best_in={np.sum(wins==i)}/20 | "
                 + ", ".join(f"{n}={T[m][:,j].mean():.3f}±{sem(T[m][:,j]):.3f}" for j, n in enumerate(nm)))
    ref = "confirmation" if "confirmation" in models else "full"
    for m in models:
        if m != ref:
            d = B[m] - B[ref]
            L.append(f"  dBIC {m}-{ref}: sum={d.sum():.1f}, mean={d.mean():.2f}±{sem(d):.2f}, {m} better in {np.sum(d<0)}/20")
    if exp.startswith("exp1"):
        F = T["full"]; t, p = stats.ttest_rel(F[:,1], F[:,2]); L.append(f"  aC+ vs aC-: t(19)={t:.2f}, p={p:.2g}")
    else:
        F = T["full"]
        t, p = stats.ttest_rel(F[:,1], F[:,2]); L.append(f"  Full aC+ vs aC-: t(19)={t:.2f}, p={p:.2g}")
        t, p = stats.ttest_rel(F[:,4], F[:,3]); L.append(f"  Full aU- vs aU+: t(19)={t:.2f}, p={p:.2g}")
        for m in ["confirmation", "perseveration"]:
            C = T[m]; t, p = stats.ttest_rel(C[:,1], C[:,2])
            gap = C[:,1]-C[:,2]
            L.append(f"  {m}: aCON-aDIS = {gap.mean():.3f}±{sem(gap):.3f}, t(19)={t:.2f}, p={p:.2g}; beta>14.9: {np.sum(C[:,0]>14.9)}")
        P = T["perseveration"][:,3]; t, p = stats.ttest_1samp(P, 0)
        L.append(f"  pi: mean={P.mean():.3f}±{sem(P):.3f}, median={np.median(P):.3f}, >0 in {np.sum(P>0)}/20, t(19)={t:.2f}, p={p:.2g}")
        g1 = T["confirmation"][:,1]-T["confirmation"][:,2]; g2 = T["perseveration"][:,1]-T["perseveration"][:,2]
        t, p = stats.ttest_rel(g1, g2); L.append(f"  gap shift conf vs persev: t(19)={t:.2f}, p={p:.2g}")
        r, p = stats.pearsonr(P, g1-g2); L.append(f"  corr(pi, gap reduction) r={r:.2f} p={p:.2g}")
D = np.load(f"{OUT}/ppc_exp2.npy", allow_pickle=True).item()
L.append("## PPC Exp2 (mean ± sem across 20 participants; models: 100 sims/participant)")
for src in ["data", "confirmation", "perseveration"]:
    L.append(f"{src:14s} " + ", ".join(f"{k}={np.mean([m[k] for m in D[src]]):.3f}±{sem([m[k] for m in D[src]]):.3f}" for k in ["pref","asym","rev1","rev2"]))
print("\n".join(L)); open(f"{OUT}/empirical_fit_stats.txt","w").write("\n".join(L)+"\n")
