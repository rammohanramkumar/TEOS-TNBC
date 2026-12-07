"""06_bulk_eval.py — subtype discrimination (AUC) and prognosis (Cox, random-effects meta-analysis)
for a fixed gene panel. Usage: python3 06_bulk_eval.py GENE1,GENE2,..."""
import sys, pickle, numpy as np, pandas as pd, warnings
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
from scipy import stats
warnings.filterwarnings("ignore")
OUT = "results"
panel = sys.argv[1].split(",") if len(sys.argv) > 1 else ["EPCAM", "CXADR", "LAD1", "CLDN3", "CDH3", "DSG2"]
C = pickle.load(open(f"{OUT}/05_bulk.pkl", "rb"))

def score(expr, cols):
    g = [x for x in panel if x in expr.index]
    z = expr.loc[g, cols]; z = z.sub(z.mean(1), axis=0).div(z.std(1), axis=0)
    return z.mean(0), g

def auc_ci(y, s, B=2000, seed=1):
    rng = np.random.default_rng(seed); a = roc_auc_score(y, s); bs = []
    y = np.asarray(y); s = np.asarray(s)
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

auc_rows, cox_rows, roc_curves = [], [], {}
for name, d in C.items():
    cl, ex = d["clin"], d["expr"]
    if (cl.tnbc == False).sum() > 0:
        k = cl.tnbc.notna(); cols = cl.index[k]
        s, g = score(ex, cols); y = cl.tnbc[k].astype(int)
        a, lo, hi = auc_ci(y, s)
        auc_rows.append(dict(cohort=name, n_tnbc=int(y.sum()), n_other=int((1 - y).sum()), AUC=a, lo=lo, hi=hi, genes=len(g)))
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y, s); roc_curves[name] = (fpr, tpr, a)
    t = cl[(cl.tnbc == True) & cl.time.notna() & cl.event.notna() & (cl.time > 0)].copy()
    s, g = score(ex, t.index); t["score"] = (s - s.mean()) / s.std()
    df = t[["time", "event", "score"] + d["cov"]].dropna()
    cph = CoxPHFitter().fit(df, "time", "event")
    hr = cph.summary.loc["score"]
    cox_rows.append(dict(cohort=name, endpoint=d["endpoint"], n=len(df), events=int(df.event.sum()),
                         HR=hr["exp(coef)"], lo=hr["exp(coef) lower 95%"], hi=hr["exp(coef) upper 95%"], P=hr["p"],
                         cov="+".join(d["cov"])))
auc = pd.DataFrame(auc_rows); cox = pd.DataFrame(cox_rows)

def dl(sub):
    y = np.log(sub.HR.values); se = (np.log(sub.hi.values) - np.log(sub.lo.values)) / (2 * 1.959964)
    w = 1 / se ** 2; yf = (w * y).sum() / w.sum(); Q = (w * (y - yf) ** 2).sum(); df = len(y) - 1
    Cc = w.sum() - (w ** 2).sum() / w.sum(); t2 = max(0, (Q - df) / Cc); ws = 1 / (se ** 2 + t2)
    yr = (ws * y).sum() / ws.sum(); ser = np.sqrt(1 / ws.sum()); I2 = max(0, (Q - df) / Q) if Q > 0 else 0
    return dict(k=len(y), n=int(sub.n.sum()), events=int(sub.events.sum()), HR=np.exp(yr), lo=np.exp(yr - 1.96 * ser),
                hi=np.exp(yr + 1.96 * ser), P=2 * stats.norm.sf(abs(yr / ser)), I2=I2)
meta = {"All cohorts (primary)": dl(cox),
        "Excluding GSE25066 (neoadjuvant-treated)": dl(cox[cox.cohort != "GSE25066"]),
        "Excluding TCGA": dl(cox[cox.cohort != "TCGA"]),
        "Distant-metastasis endpoints (MFS, DRFS)": dl(cox[cox.endpoint.isin(["MFS", "DRFS"])]),
        "Recurrence endpoints (RFS, DFS, EFS)": dl(cox[cox.endpoint.isin(["RFS", "DFS", "EFS"])])}
for c in cox.cohort: meta[f"Leave out {c}"] = dl(cox[cox.cohort != c])
meta = pd.DataFrame(meta).T
pd.set_option("display.width", 200)
print("PANEL", panel); print(auc.round(3).to_string()); print(cox.round(3).to_string()); print(meta.round(3).to_string())
tag = "_".join(panel)
auc.to_csv(f"{OUT}/06_auc.csv", index=False); cox.to_csv(f"{OUT}/06_cox.csv", index=False); meta.to_csv(f"{OUT}/06_meta.csv")
pickle.dump(roc_curves, open(f"{OUT}/06_roc.pkl", "wb"))
