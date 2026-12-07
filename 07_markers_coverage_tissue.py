"""07_markers_coverage_tissue.py — published-marker re-scoring (single-cell + CPTAC), panel coverage,
and expression in normal non-breast epithelial tissues (HPA consensus tissue RNA v21, from the
Bioconductor package hpar 1.40.0, data/rnaGeneTissue.rda)."""
import numpy as np, pandas as pd, scipy.sparse as sp, pyreadr
OUT = "results"; HPAR = "hpar/data/rnaGeneTissue.rda"
sh = pd.read_csv(f"{OUT}/01_shares_all_genes.csv"); disc = pd.read_csv(f"{OUT}/01_discovery_all_genes.csv")
cp = pd.read_csv(f"{OUT}/04_cptac_protein.csv")
comps = [c for c in sh.columns if c.startswith("share_")]
rows = []
for g in "ECM1 MBL2 BTD RAB5C THBS2 EDIL3 FN1 ANXA2 GPC1".split():
    s = sh[sh.gene == g].iloc[0]; d = disc[disc.gene == g]
    shares = {"Malignant": s.share, **{c[6:]: s[c] for c in comps}}
    top = max(shares, key=lambda k: -1 if np.isnan(shares[k]) else shares[k])
    rows.append(dict(marker=g, total_UMI=int(s.total_counts), malignant_share=s.share,
                     log2FC_vs_TME=d.log2FC_vs_TME.iloc[0] if len(d) else np.nan,
                     largest_source=top, largest_share=shares[top], majority=shares[top] > 0.5,
                     rho_purity=cp.set_index("gene").rho_purity.get(g, np.nan)))
pd.DataFrame(rows).to_csv(f"{OUT}/07_published_markers.csv", index=False)
X = sp.load_npz(f"{OUT}/01_malignant_counts.npz").tocsr()
cells = pd.read_csv(f"{OUT}/01_malignant_cells.csv", index_col=0)["orig.ident"].values
genes = pd.read_csv(f"{OUT}/01_genes.csv").iloc[:, 0].values; gi = {g: i for i, g in enumerate(genes)}
panel = ["EPCAM", "CXADR", "LAD1", "CLDN3", "CDH3", "DSG2"]; P = X[[gi[g] for g in panel]]
cov = {t: float(((P[:, cells == t] > 0).sum(0) > 0).mean()) for t in sorted(set(cells))}
pd.Series(cov, name="panel_coverage").to_csv(f"{OUT}/07_panel_coverage.csv")
t = pyreadr.read_r(HPAR)["rnaGeneTissue"]
w = t.pivot_table(index="Gene.name", columns="Tissue", values="TPM", aggfunc="max"); pct = w.rank(pct=True)
epi = ["colon", "rectum", "small intestine", "duodenum", "stomach", "esophagus", "lung", "kidney", "pancreas",
       "liver", "urinary bladder", "skin", "salivary gland", "gallbladder"]
G = panel + "PFN2 SERPINB5 CALML5 PHGDH SLC2A1 PGRMC1 MBOAT2 HDGF CHPT1 C1QBP".split()
pd.DataFrame({"breast_TPM": w.loc[G, "breast"], "max_TPM": w.loc[G, epi].max(1), "max_TPM_tissue": w.loc[G, epi].idxmax(1),
              "max_pct": pct.loc[G, epi].max(1), "max_pct_tissue": pct.loc[G, epi].idxmax(1),
              "n_tissues_ge90": (pct.loc[G, epi] >= 0.9).sum(1)}).to_csv(f"{OUT}/07_nonbreast_epithelial.csv")
print(pd.DataFrame(rows).round(2).to_string()); print(cov)
