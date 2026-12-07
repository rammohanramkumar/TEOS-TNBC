"""04_cptac.py — CPTAC BRCA protein evidence (cBioPortal brca_cptac_2020): detection, TNBC vs non-TNBC,
mRNA-protein concordance, correlation with ESTIMATE tumour purity."""
import numpy as np, pandas as pd
from scipy import stats
D = "data/bulk"; C = "data/cbio"; OUT = "results"
prot = pd.read_csv(f"{D}/brca_cptac_2020_data_protein_quantification.txt", sep="\t", index_col=0)
prot.index = prot.index.astype(str).str.split("|").str[0]
prot = prot.apply(pd.to_numeric, errors="coerce"); prot = prot[~prot.index.duplicated()]
rna = pd.read_csv(f"{D}/brca_cptac_2020_data_mrna_seq_fpkm.txt", sep="\t", index_col=0)
rna = rna.drop(columns=[c for c in rna.columns if not c.startswith(("X", "CPT")) and rna[c].dtype == object], errors="ignore")
rna = rna.apply(pd.to_numeric, errors="coerce"); rna = rna[~rna.index.duplicated()]
if np.nanpercentile(rna.values, 99) > 50: rna = np.log2(rna + 1)
pt = pd.read_csv(f"{C}/brca_cptac_2020_data_clinical_patient.txt", sep="\t", comment="#")
sm = pd.read_csv(f"{C}/brca_cptac_2020_data_clinical_sample.txt", sep="\t", comment="#")
cl = sm.merge(pt, on="PATIENT_ID").set_index("SAMPLE_ID")
tn = cl.TNBC_UPDATED_CLINICAL_STATUS.str.lower().map({"positive": True, "negative": False})
pur = pd.to_numeric(cl.ESTIMATE_TUMORPURITY, errors="coerce")
samples = [s for s in prot.columns if s in cl.index]
print("CPTAC tumours with proteome:", len(samples), "| TNBC", int((tn[samples] == True).sum()), "non-TNBC", int((tn[samples] == False).sum()),
      "| missing status", int(tn[samples].isna().sum()))
rows = []
for g in prot.index:
    v = prot.loc[g, samples]; det = v.notna().mean()
    a = v[tn[samples] == True].dropna(); b = v[tn[samples] == False].dropna()
    fc = a.mean() - b.mean() if len(a) > 2 and len(b) > 2 else np.nan
    p = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 2 and len(b) > 2 else np.nan
    rp = np.nan
    if g in rna.index:
        r = rna.loc[g].reindex(samples); ok = v.notna() & r.notna()
        if ok.sum() > 10: rp = stats.spearmanr(v[ok], r[ok])[0]
    ok = v.notna() & pur.reindex(samples).notna()
    pp = stats.spearmanr(v[ok], pur.reindex(samples)[ok])[0] if ok.sum() > 10 else np.nan
    rows.append(dict(gene=g, detect_frac=det, prot_lfc_tnbc=fc, prot_p_tnbc=p, rho_mrna_protein=rp, rho_purity=pp))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/04_cptac_protein.csv", index=False)
pd.DataFrame({"tnbc": tn[samples], "purity": pur.reindex(samples)}).to_csv(f"{OUT}/04_cptac_samples.csv")
print("proteins", len(res), "detected>=50%", int((res.detect_frac >= 0.5).sum()))
