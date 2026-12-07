"""01_discovery.py — malignant-cell-specific genes in TNBC (GSE176078).
Patient-level pseudobulk; moderated paired test (limma-style empirical Bayes);
cell-of-origin share from raw UMI counts."""
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp, scipy.stats as st, pickle, os
from scipy.special import digamma, polygamma
from statsmodels.stats.multitest import multipletests

D = "data/wu/Wu_etal_2021_BRCA_scRNASeq"
OUT = "results"; os.makedirs(OUT, exist_ok=True)

meta = pd.read_csv(f"{D}/metadata.csv", index_col=0)
genes = pd.read_csv(f"{D}/count_matrix_genes.tsv", header=None)[0].values
X = scipy.io.mmread(f"{D}/count_matrix_sparse.mtx").tocsc()          # genes x cells
bc = pd.read_csv(f"{D}/count_matrix_barcodes.tsv", header=None)[0].values
meta = meta.loc[bc]

tn = meta[meta.subtype == "TNBC"]
mal_n = tn[tn.celltype_major == "Cancer Epithelial"].groupby("orig.ident").size()
tumours = sorted(mal_n[mal_n >= 50].index)
keep = meta["orig.ident"].isin(tumours).values & (meta.subtype == "TNBC").values
X = X[:, np.where(keep)[0]].tocsr(); meta = meta[keep]

COMP = {"Cancer Epithelial": "Malignant", "T-cells": "T", "B-cells": "B", "Plasmablasts": "Plasma",
        "Myeloid": "Myeloid", "CAFs": "Fibroblast", "PVL": "Perivascular", "Endothelial": "Endothelial",
        "Normal Epithelial": "NormalEpi"}
meta["comp"] = meta.celltype_major.map(COMP)
TME = ["T", "B", "Plasma", "Myeloid", "Fibroblast", "Perivascular", "Endothelial"]
print("tumours", tumours, "cells", keep.sum(), "malignant", (meta.comp == "Malignant").sum())

def colsum(mask):  # sum counts over cells -> genes vector
    return np.asarray(X[:, np.where(mask)[0]].sum(axis=1)).ravel()

pb, share_num, share_den, detect = {}, [], [], []
for t in tumours:
    mt = (meta["orig.ident"] == t).values
    tot = colsum(mt)
    for c in ["Malignant"] + TME:
        m = mt & (meta.comp == c).values
        if m.sum() >= 20: pb[(t, c)] = colsum(m)
    tme = mt & meta.comp.isin(TME).values
    pb[(t, "TME")] = colsum(tme)
    mal = mt & (meta.comp == "Malignant").values
    share_num.append(colsum(mal)); share_den.append(tot)
    Xm = X[:, np.where(mal)[0]]
    detect.append(np.asarray((Xm > 0).sum(axis=1)).ravel() / mal.sum())
    # per-compartment shares (for dominant source)
    for c in TME + ["NormalEpi"]:
        m = mt & (meta.comp == c).values
        pb[(t, "share_" + c)] = colsum(m)

num = np.array(share_num); den = np.array(share_den)
with np.errstate(invalid="ignore", divide="ignore"):
    sh = np.where(den > 0, num / den, np.nan)
share = np.nanmean(sh, axis=0)                      # undefined (NaN) if no counts in any tumour
comp_share = {}
for c in TME + ["NormalEpi"]:
    s = np.array([pb[(t, "share_" + c)] for t in tumours])
    with np.errstate(invalid="ignore", divide="ignore"):
        comp_share[c] = np.nanmean(np.where(den > 0, s / den, np.nan), axis=0)
det = np.array(detect)                               # tumours x genes
det_ok = ((det >= 0.20).sum(0) >= np.ceil(0.5 * len(tumours)))

def lcpm(v): return np.log2(v / v.sum() * 1e6 + 1)

# expressed-gene filter: mean CPM >= 1 in malignant or TME pseudobulk
M = np.array([lcpm(pb[(t, "Malignant")]) for t in tumours])
T_ = np.array([lcpm(pb[(t, "TME")]) for t in tumours])
expressed = ((2 ** M - 1).mean(0) >= 1) | ((2 ** T_ - 1).mean(0) >= 1)

def moderated_paired(A, B, mask):
    d = (A - B)[:, mask]; n = d.shape[0]; df = n - 1
    mean = d.mean(0); s2 = d.var(0, ddof=1)
    # Smyth (2004) moment estimation of d0, s0^2
    z = np.log(s2[s2 > 0]); e = z - digamma(df / 2) + np.log(df / 2)
    emean = e.mean(); evar = ((e - emean) ** 2).sum() / (len(e) - 1) - polygamma(1, df / 2)
    if evar > 0:
        # solve trigamma(d0/2) = evar
        lo, hi = 1e-6, 1e6
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if polygamma(1, mid) > evar: lo = mid
            else: hi = mid
        d0 = 2 * mid; s02 = np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0 = np.inf; s02 = np.exp(emean)
    s2post = (d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0) else np.full_like(s2, s02)
    t = mean / np.sqrt(s2post / n); dft = df + d0
    p = 2 * st.t.sf(np.abs(t), dft)
    return mean, t, p, d0

mfc, tstat, p, d0 = moderated_paired(M, T_, expressed)
res = pd.DataFrame({"gene": genes[expressed], "log2FC_vs_TME": mfc, "t": tstat, "P": p})
res["FDR"] = multipletests(res.P, method="fdr_bh")[1]
# fold change vs each individual compartment (mean over tumours where compartment has >=20 cells)
for c in TME:
    diffs = [lcpm(pb[(t, "Malignant")])[expressed] - lcpm(pb[(t, c)])[expressed] for t in tumours if (t, c) in pb]
    res["lfc_" + c] = np.mean(diffs, axis=0)
res["min_lfc_comp"] = res[["lfc_" + c for c in TME]].min(1)
gi = np.where(expressed)[0]
res["share"] = share[gi]
for c in TME + ["NormalEpi"]: res["share_" + c] = comp_share[c][gi]
res["detect_ok"] = det_ok[gi]
res["frac_mal_detect_median"] = np.median(det[:, gi], axis=0)
res["malignant_specific"] = (res.log2FC_vs_TME >= 1) & (res.FDR < 0.05) & (res.min_lfc_comp >= 0.5) & res.detect_ok
print("d0 =", round(d0, 2), "| expressed genes", expressed.sum(), "| malignant-specific", res.malignant_specific.sum())
ms = res[res.malignant_specific]
print("median share", ms.share.median().round(3), "range", ms.share.min().round(3), ms.share.max().round(3))
res.to_csv(f"{OUT}/01_discovery_all_genes.csv", index=False)
# full-gene shares (incl. non-expressed) for re-scoring
full = pd.DataFrame({"gene": genes, "share": share, **{"share_" + c: comp_share[c] for c in comp_share},
                     "total_counts": den.sum(0)})
full.to_csv(f"{OUT}/01_shares_all_genes.csv", index=False)
pickle.dump({"tumours": tumours, "ncells": int(keep.sum()), "nmal": int((meta.comp == 'Malignant').sum()), "d0": d0},
            open(f"{OUT}/01_meta.pkl", "wb"))
# save malignant cells of each tumour for coverage / NMF later (sparse)
mal = (meta.comp == "Malignant").values
sp.save_npz(f"{OUT}/01_malignant_counts.npz", X[:, np.where(mal)[0]].tocsc())
meta[mal][["orig.ident"]].to_csv(f"{OUT}/01_malignant_cells.csv")
pd.Series(genes).to_csv(f"{OUT}/01_genes.csv", index=False)
