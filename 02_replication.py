"""02_replication.py — replication of malignant-cell enrichment in GSE161529 (Pal et al.) and
GSE118389 (Karaayvaz et al.); tumour vs normal epithelium (GSE161529)."""
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp, glob, gzip, os, re
from scipy import stats
from statsmodels.stats.multitest import multipletests
D = "data"; OUT = "results"

MARK = {"epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "KRT5", "KRT14", "CLDN4"],
        "immune": ["PTPRC", "CD3E", "CD2", "CD14", "LYZ", "CD68", "MS4A1", "CD79A"],
        "stromal": ["COL1A1", "COL1A2", "DCN", "LUM", "PECAM1", "VWF", "CDH5", "ACTA2"]}

def assign(logX, genes):
    """logX: genes x cells dense/sparse log-normalised. Return compartment per cell (None if margin<0.1)."""
    g = {x: i for i, x in enumerate(genes)}
    sc = []
    for k in MARK:
        idx = [g[x] for x in MARK[k] if x in g]
        sc.append(np.asarray(logX[idx].mean(axis=0)).ravel())
    sc = np.vstack(sc); o = np.sort(sc, 0)
    lab = np.array(list(MARK))[sc.argmax(0)].astype(object)
    lab[(o[-1] - o[-2]) < 0.1] = None
    return lab

def lognorm(X):
    cs = np.asarray(X.sum(axis=0)).ravel()
    Xn = X.multiply(1e4 / cs).tocsr() if sp.issparse(X) else X / cs * 1e4
    return Xn.log1p() if sp.issparse(Xn) else np.log1p(Xn)

def lcpm(v): return np.log2(v / v.sum() * 1e6 + 1)

# ---------- GSE161529 ----------
feat = pd.read_csv(f"{D}/GSE161529_features.tsv.gz", sep="\t", header=None)
pgenes = feat[1].values
pb = {}; info = []
for f in sorted(glob.glob(f"{D}/pal/*-matrix.mtx.gz")):
    name = os.path.basename(f).replace("-matrix.mtx.gz", "")
    grp = "TNBC" if "_TN-" in name else "Normal"
    X = scipy.io.mmread(f).tocsc()                       # genes x cells
    ng = np.asarray((X > 0).sum(0)).ravel()
    X = X[:, ng >= 200]
    lab = assign(lognorm(X), pgenes)
    for comp in ["epithelial", "immune", "stromal"]:
        m = lab == comp
        pb[(name, comp)] = np.asarray(X[:, np.where(m)[0]].sum(axis=1)).ravel()
    tme = (lab == "immune") | (lab == "stromal")
    pb[(name, "TME")] = np.asarray(X[:, np.where(tme)[0]].sum(axis=1)).ravel()
    info.append(dict(sample=name, group=grp, cells=X.shape[1], epi=int((lab == "epithelial").sum()),
                     tme=int(tme.sum()), unassigned=int(pd.isna(lab).sum())))
    print(info[-1], flush=True)
info = pd.DataFrame(info); info.to_csv(f"{OUT}/02_pal_samples.csv", index=False)
tn = info[(info.group == "TNBC") & (info.epi >= 20) & (info.tme >= 20)]["sample"].tolist()
nm = info[(info.group == "Normal") & (info.epi >= 20)]["sample"].tolist()
E = np.array([lcpm(pb[(s, "epithelial")]) for s in tn]); T = np.array([lcpm(pb[(s, "TME")]) for s in tn])
pal_fc = pd.Series((E - T).mean(0), index=pgenes)
NE = np.array([lcpm(pb[(s, "epithelial")]) for s in nm])
tvn_fc = E.mean(0) - NE.mean(0)
tvn_p = stats.ttest_ind(E, NE, axis=0, equal_var=False).pvalue
tvn = pd.DataFrame({"gene": pgenes, "tumour_vs_normal_epi_lfc": tvn_fc, "P": tvn_p})
tvn = tvn.groupby("gene", as_index=False).first()

# ---------- GSE118389 ----------
k = pd.read_csv(f"{D}/GSE118389_counts_rsem.txt.gz", sep="\t", index_col=0)
pt = k.columns.str.split("_").str[0]
kg = k.index.values; KX = k.values
ng = (KX > 0).sum(0); keep = ng >= 500
KX = KX[:, keep]; pt = pt[keep]
lab = assign(lognorm(KX.astype(float)), kg)
kinfo, KE, KT = [], [], []
for p in sorted(set(pt)):
    m = pt == p
    e = m & (lab == "epithelial"); t = m & ((lab == "immune") | (lab == "stromal"))
    kinfo.append(dict(patient=p, cells=int(m.sum()), epi=int(e.sum()), tme=int(t.sum())))
    if e.sum() >= 10 and t.sum() >= 10:   # Smart-seq2: fewer, deeper cells
        KE.append(lcpm(KX[:, e].sum(1))); KT.append(lcpm(KX[:, t].sum(1)))
kinfo = pd.DataFrame(kinfo); print(kinfo); kinfo.to_csv(f"{OUT}/02_karaayvaz_patients.csv", index=False)
kar_fc = pd.Series((np.array(KE) - np.array(KT)).mean(0), index=kg)

disc = pd.read_csv(f"{OUT}/01_discovery_all_genes.csv")
ms = disc[disc.malignant_specific].copy()
ms["pal_fc"] = pal_fc.groupby(level=0).first().reindex(ms.gene).values
ms["kar_fc"] = kar_fc.groupby(level=0).first().reindex(ms.gene).values
ms = ms.merge(tvn, on="gene", how="left")
ms["replicated"] = (ms.pal_fc > 0) & (ms.kar_fc > 0)
ms.to_csv(f"{OUT}/02_malignant_specific_replication.csv", index=False)
print("TNBC used (Pal):", len(tn), "normal:", len(nm), "| Karaayvaz patients used:", len(KE))
print("malignant-specific:", len(ms), "replicated:", int(ms.replicated.sum()),
      f"({100*ms.replicated.mean():.0f}%)")
