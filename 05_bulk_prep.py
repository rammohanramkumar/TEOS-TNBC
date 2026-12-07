"""05_bulk_prep.py — load bulk cohorts (expression + subtype + survival + covariates)."""
import numpy as np, pandas as pd, gzip, pickle
D = "data/bulk"; OUT = "results"
num = lambda x: pd.to_numeric(x, errors="coerce")

def annot(gpl):
    lines = gzip.open(f"{D}/{gpl}.annot.gz", "rt", errors="ignore").read().split("\n")
    s = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    rows = [l.split("\t") for l in lines[s:] if l and not l.startswith("!platform_table_end")]
    h = rows[0]; df = pd.DataFrame(rows[1:], columns=h)
    return df.set_index("ID")["Gene symbol"].str.split("///").str[0]

def series(g):
    ph, lines = {}, gzip.open(f"{D}/{g}.txt.gz", "rt", errors="ignore").read().split("\n")
    s = next(i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin"))
    for l in lines[:s]:
        if l.startswith("!Sample_characteristics_ch1") or l.startswith("!Sample_geo_accession"):
            f = [x.strip('"') for x in l.split("\t")]
            if f[0] == "!Sample_geo_accession": ids = f[1:]; continue
            for i, v in enumerate(f[1:]):
                if ": " in v:
                    k, val = v.split(": ", 1); ph.setdefault(k, [None] * len(f[1:]))[i] = val
    ph = pd.DataFrame(ph, index=ids)
    body = [l.split("\t") for l in lines[s + 1:] if l and not l.startswith("!series_matrix_table_end")]
    ex = pd.DataFrame([r[1:] for r in body[1:]], index=[r[0].strip('"') for r in body[1:]],
                      columns=[c.strip('"') for c in body[0][1:]]).apply(num)
    return ph, ex

def collapse(ex, sym):
    sym = sym.reindex(ex.index); ok = sym.notna() & (sym != "")
    ex = ex[ok]; sym = sym[ok]
    if np.nanpercentile(ex.values, 99) > 100: ex = np.log2(ex.clip(lower=1))
    o = ex.mean(1).sort_values(ascending=False).index
    ex = ex.loc[o]; ex.index = sym.loc[o]; return ex[~ex.index.duplicated()]

C = {}
# GSE31519 (all TNBC)
ph, ex = series("GSE31519"); e = collapse(ex, annot("GPL96"))
col = lambda pat: ph[[c for c in ph.columns if c.startswith(pat)][0]].str.extract(r":\s*(\d+)\)?\S*$")[0] if False else ph[[c for c in ph.columns if c.startswith(pat)][0]]
ext = lambda pat: num(ph[[c for c in ph.columns if c.startswith(pat)][0]].str.extract(r"(\d+)$")[0])
cl = pd.DataFrame({"tnbc": True, "time": num(ph["event-free interval (months)"]), "event": ext("event (1"),
                   "node": ext("lymph node"), "grade": ext("grade").replace(12, 2), "size": ext("tumor size")}, index=ph.index)
C["GSE31519"] = dict(expr=e, clin=cl, endpoint="EFS", cov=["node", "grade", "size"])
# GSE58812 (all TNBC)
ph, ex = series("GSE58812"); e = collapse(ex, annot("GPL570"))
cl = pd.DataFrame({"tnbc": True, "time": num(ph["mfs (days)"]) / 30.44, "event": num(ph["meta"]), "age": num(ph["age at diag"])}, index=ph.index)
C["GSE58812"] = dict(expr=e, clin=cl, endpoint="MFS", cov=["age"])
# GSE25066
ph, ex = series("GSE25066"); e = collapse(ex, annot("GPL96"))
tn = (ph.er_status_ihc == "N") & (ph.pr_status_ihc == "N") & (ph.her2_status == "N")
known = ph.er_status_ihc.isin(["N", "P"]) & ph.pr_status_ihc.isin(["N", "P"]) & ph.her2_status.isin(["N", "P"])
cl = pd.DataFrame({"tnbc": tn.where(known), "time": num(ph.drfs_even_time_years) * 12, "event": num(ph.drfs_1_event_0_censored),
                   "age": num(ph.age_years), "node": (num(ph.clinical_nodal_status.str.extract(r"N(\d)")[0]) > 0).astype(float),
                   "pcr": ph.pathologic_response_pcr_rd}, index=ph.index)
C["GSE25066"] = dict(expr=e, clin=cl, endpoint="DRFS", cov=["age", "node"])
# GSE21653
ph, ex = series("GSE21653"); e = collapse(ex, annot("GPL570"))
er, pr, h2 = num(ph["er ihc"]), num(ph["pr ihc"]), num(ph["erbb2"])
known = er.notna() & pr.notna() & h2.notna()
cl = pd.DataFrame({"tnbc": ((er == 0) & (pr == 0) & (h2 == 0)).where(known), "time": num(ph["dfs time (months)"]),
                   "event": num(ph["dfs evt"]), "age": num(ph["age at diagnosis"]), "node": num(ph["pn"])}, index=ph.index)
C["GSE21653"] = dict(expr=e, clin=cl, endpoint="DFS", cov=["age", "node"])
# METABRIC
rd = lambda f: pd.read_csv(f, sep="\t", comment="#", low_memory=False)
p = rd(f"data/cbio/brca_metabric_data_clinical_patient.txt"); s = rd(f"data/cbio/brca_metabric_data_clinical_sample.txt")
m = p.merge(s, on="PATIENT_ID").set_index("SAMPLE_ID")
ex = pd.read_csv(f"{D}/brca_metabric_data_mrna_illumina_microarray.txt", sep="\t", index_col=0).drop(columns=["Entrez_Gene_Id"], errors="ignore")
ex = ex[~ex.index.duplicated()].apply(num)
known = m.ER_STATUS.notna() & m.PR_STATUS.notna() & m.HER2_STATUS.notna()
tn = (m.ER_STATUS == "Negative") & (m.PR_STATUS == "Negative") & (m.HER2_STATUS == "Negative")
cl = pd.DataFrame({"tnbc": tn.where(known), "time": m.RFS_MONTHS, "event": m.RFS_STATUS.astype(str).str.startswith("1").astype(float).where(m.RFS_STATUS.notna()),
                   "age": m.AGE_AT_DIAGNOSIS, "node": (m.LYMPH_NODES_EXAMINED_POSITIVE > 0).astype(float).where(m.LYMPH_NODES_EXAMINED_POSITIVE.notna()),
                   "size": m.TUMOR_SIZE, "grade": m.GRADE}, index=m.index)
cl = cl.loc[cl.index.intersection(ex.columns)]
C["METABRIC"] = dict(expr=ex[cl.index], clin=cl, endpoint="RFS", cov=["age", "node", "size", "grade"])
# TCGA (brca_tcga, IHC-based receptor status)
t = rd(f"data/cbio/brca_tcga_data_clinical_patient.txt").set_index("PATIENT_ID")
h2neg = (t.IHC_HER2 == "Negative") | ((t.IHC_HER2 == "Equivocal") & (t.HER2_FISH_STATUS == "Negative"))
h2pos = (t.IHC_HER2 == "Positive") | (t.HER2_FISH_STATUS == "Positive")
erk = t.ER_STATUS_BY_IHC.isin(["Positive", "Negative"]); prk = t.PR_STATUS_BY_IHC.isin(["Positive", "Negative"])
tn = (t.ER_STATUS_BY_IHC == "Negative") & (t.PR_STATUS_BY_IHC == "Negative") & h2neg
known = erk & prk & (h2neg | h2pos)
ex = pd.read_csv(f"{D}/brca_tcga_data_mrna_seq_v2_rsem.txt", sep="\t", index_col=0).drop(columns=["Entrez_Gene_Id"], errors="ignore")
ex = ex[ex.index.notna()]; ex = ex[~ex.index.duplicated()].apply(num)
ex = np.log2(ex.clip(lower=0) + 1)
ex = ex[[c for c in ex.columns if c[13:15] == "01"]]
ex.columns = [c[:12] for c in ex.columns]; ex = ex.loc[:, ~ex.columns.duplicated()]
pn = t.AJCC_NODES_PATHOLOGIC_PN.astype(str)
cl = pd.DataFrame({"tnbc": tn.where(known), "time": num(t.DFS_MONTHS), "event": t.DFS_STATUS.astype(str).str.startswith("1").astype(float).where(t.DFS_STATUS.notna()),
                   "age": num(t.AGE), "node": pn.str.match(r"^N[1-3]").astype(float).where(pn.str.match(r"^N[0-3]"))}, index=t.index)
cl = cl.loc[cl.index.intersection(ex.columns)]
C["TCGA"] = dict(expr=ex[cl.index], clin=cl, endpoint="DFS", cov=["age", "node"])
for k, v in C.items():
    c = v["clin"]; print(k, v["expr"].shape, "TNBC", int((c.tnbc == True).sum()), "nonTNBC", int((c.tnbc == False).sum()))
pickle.dump(C, open(f"{OUT}/05_bulk.pkl", "wb"))
