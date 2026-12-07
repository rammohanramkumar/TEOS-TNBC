"""09_tdev_hyon.py — plasma tumour-derived EV proteome (Hyon et al. 2025, Supporting Information s001):
fill-in detection, TMT-set structure, set-stratified detection tests, set-adjusted intensity tests,
recurrence-labelled samples."""
import re, numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
F = "data/hyon/JEV2-14-e70089-s001.xlsx"; OUT = "results"
df = pd.read_excel(F, sheet_name=0); df.columns = [c.strip() for c in df.columns]
S = [c for c in df.columns if re.search(r"set\d+$", c)]
meta = pd.DataFrame({"col": S, "group": [re.match(r"([A-Za-z]+)_", c).group(1) for c in S],
                     "set": [int(re.search(r"set(\d+)$", c).group(1)) for c in S],
                     "R": ["_R" in c for c in S]}).set_index("col")
X = df[S].apply(pd.to_numeric, errors="coerce"); X.index = df["Gene.names"].astype(str).str.split(";").str[0]

def measured(thr):
    M = X.notna().copy()
    for i in range(len(X)):
        v = X.iloc[i]; vc = v.dropna().round(6).value_counts()
        fill = vc.index[vc > thr * len(S)]
        if len(fill): M.iloc[i] = v.notna() & ~v.round(6).isin(fill)
    return M
res = {}
for thr in [0.05, 0.10, 0.20]:
    res[thr] = measured(thr)
M = res[0.10]
print("proteins reported:", len(X), "| measured in >=50% of 130 samples:", int((M.mean(1) >= 0.5).sum()),
      "| of which unique gene names:", M[M.mean(1) >= 0.5].index.nunique())
# set-level structure: is detection all-or-none within a set?
setwise = []
for s in sorted(meta.set.unique()):
    cols = meta.index[meta.set == s]; f = M[cols].mean(1)
    setwise.append(((f == 0) | (f == 1)).mean())
print("fraction of protein x set cells that are all-or-none:", round(float(np.mean(setwise)), 3))

main = meta[(meta.set <= 10) & meta.group.isin(["TNBC", "Normal"])]
print(pd.crosstab(main.set, main.group))
genes = ["EPCAM", "CLDN3", "DSG2", "CXADR", "LAD1", "CDH3", "ECM1", "MBL2", "BTD", "RAB5C", "FN1", "ANXA2", "THBS2", "EDIL3", "GPC1"]
rng = np.random.default_rng(2026)
rows = []
for g in genes:
    for thr, Mt in res.items():
        if g not in Mt.index:
            if thr == 0.10: rows.append(dict(gene=g, present=False)); 
            continue
        m = Mt.loc[[g]].iloc[0][main.index].astype(int)
        t = int(m[main.group == "TNBC"].sum()); n = int(m[main.group == "Normal"].sum())
        sets_t = sorted(main.set[(main.group == "TNBC") & (m == 1)].unique()); sets_n = sorted(main.set[(main.group == "Normal") & (m == 1)].unique())
        # exact conditional (permutation within set) test of total TNBC detections
        obs = t; d = m.values; grp = (main.group == "TNBC").values; st = main.set.values
        null = np.zeros(100000)
        for s in np.unique(st):
            idx = np.where(st == s)[0]; k = d[idx].sum()
            if k == 0: continue
            # hypergeometric draw: detections among the 3 TNBC of 6 in set
            null += rng.hypergeometric(k, len(idx) - k, int(grp[idx].sum()), size=100000)
        exp = null.mean(); p = (np.abs(null - exp) >= abs(obs - exp) - 1e-9).mean()
        tabs = []
        for s in np.unique(st):
            idx = np.where(st == s)[0]; a = d[idx][grp[idx]]; b = d[idx][~grp[idx]]
            tabs.append(np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]))
        from scipy.stats import fisher_exact
        pf = fisher_exact([[t, 30 - t], [n, 30 - n]])[1]
        rows.append(dict(gene=g, threshold=thr, present=True, TNBC_detected=t, Normal_detected=n,
                         TNBC_sets=",".join(map(str, sets_t)), Normal_sets=",".join(map(str, sets_n)),
                         p_fisher_unstratified=pf, p_exact_set_stratified=p))
det = pd.DataFrame(rows); det.to_csv(f"{OUT}/09_detection.csv", index=False)
print(det[det.threshold.isin([0.10]) | det.present.eq(False)].to_string())
print(det[det.gene.isin(["EPCAM", "CLDN3"])][["gene", "threshold", "TNBC_detected", "Normal_detected", "p_exact_set_stratified"]].to_string())
# set-adjusted intensity comparison for well-measured proteins
well = M.index[(M[main.index[main.group == "TNBC"]].mean(1) >= 0.5).values & (M[main.index[main.group == "Normal"]].mean(1) >= 0.5).values]
ir = []
for g in pd.unique(well):
    v = X.loc[[g]].iloc[0][main.index].where(M.loc[[g]].iloc[0][main.index])
    d = pd.DataFrame({"y": v.values, "tnbc": (main.group == "TNBC").astype(int).values, "set": main.set.astype(str).values}).dropna()
    if d.tnbc.nunique() < 2 or len(d) < 10: continue
    f = smf.ols("y ~ tnbc + C(set)", d).fit()
    ir.append(dict(gene=g, lfc=f.params["tnbc"], p=f.pvalues["tnbc"], n=len(d)))
ir = pd.DataFrame(ir); ir["FDR"] = multipletests(ir.p, method="fdr_bh")[1]; ir.to_csv(f"{OUT}/09_intensity_set_adjusted.csv", index=False)
print("well-measured proteins:", len(ir), "| FDR<0.05:", int((ir.FDR < 0.05).sum()))
print(ir[ir.gene.isin(genes)].round(4).to_string())
cand = pd.read_csv(f"{OUT}/02_malignant_specific_replication.csv"); cand = cand[cand.replicated].gene
ci = ir[ir.gene.isin(cand)]; print("replicated malignant-specific genes well measured:", len(ci), "| FDR<0.05:", int((ci.FDR < 0.05).sum()))
# recurrence-labelled TNBC samples (sets 11-15) vs TNBC sets 1-10
tn = meta[meta.group == "TNBC"]
print("TNBC samples:", len(tn), "| R-labelled:", int(tn.R.sum()), "in sets", sorted(tn.set[tn.R].unique()))
print("All R-labelled samples by group:", meta[meta.R].group.value_counts().to_dict(), "| non-R breast cancer:", meta[~meta.R & (meta.group != 'Normal')].group.value_counts().to_dict())
for g in ["EPCAM", "CLDN3", "DSG2"]:
    m = M.loc[[g]].iloc[0]
    print(g, "TNBC non-R:", int(m[tn.index[~tn.R]].sum()), "/", int((~tn.R).sum()), "| TNBC R:", int(m[tn.index[tn.R]].sum()), "/", int(tn.R.sum()),
          "| detected sets among R:", sorted(meta.set[tn.index[tn.R]][m[tn.index[tn.R]].values].unique()) if m[tn.index[tn.R]].sum() else [])
