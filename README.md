# TEOS-TNBC: re-implemented analysis code

Code accompanying "Integrative Data Analysis of Single-Cell Transcriptomics, Extracellular Vesicle Proteomics, and
Tumour Proteogenomics to Prioritize Candidate Circulating Protein Biomarkers in Triple-Negative Breast Cancer".

The original analysis scripts were not retained. These scripts re-implement, from the Methods, the steps that could be
re-run from public data. Table S3 of the article compares their output with the original analysis.

| Script | Step (article section) | Main inputs |
|---|---|---|
| 01_discovery.py | Malignant-cell specificity, cell-of-origin share | GEO GSE176078 (Wu et al. 2021 processed matrix + metadata) |
| 02_replication.py | Single-cell replication; tumour vs normal epithelium | GEO GSE161529 (8 TNBC, 13 normal "Total" samples), GSE118389 |
| 03_metaprogrammes.py | Malignant meta-programmes (NMF) | output of 01 |
| 04_cptac.py | Protein-level evidence (detection, TNBC vs non-TNBC, mRNA–protein, purity) | cBioPortal datahub `brca_cptac_2020` |
| 05_bulk_prep.py | Bulk cohorts: expression, subtype, survival, covariates | GEO GSE31519, GSE58812, GSE25066, GSE21653 (+GPL96/GPL570 annotation); cBioPortal `brca_metabric`, `brca_tcga` |
| 06_bulk_eval.py | Subtype AUC, Cox per SD, random-effects meta-analysis and sensitivity analyses | output of 05; panel genes as argument |
| 07_markers_coverage_tissue.py | Published-marker re-scoring, panel coverage, non-breast epithelial expression | outputs of 01, 04; Bioconductor `hpar` 1.40.0 data |
| 09_tdev_hyon.py | Plasma tdEV proteome: fill-in detection, TMT-set layout, within-set exact tests, set-adjusted intensities, recurrence-labelled samples | Hyon et al. 2025 Supporting Information Table S1 (JEV2-14-e70089-s001.xlsx, PMC12183389) |
| 08_meta_sensitivity_from_reported_HRs.py | Meta-analysis sensitivity analyses from the per-cohort HRs in Fig. 5B | — |

Not re-implemented (data sources could not be re-accessed): TEOS ranking and panel selection (Vesiclepedia, HPA
single-cell atlas), the background percentiles in Fig. 7A, and proteotypic peptides (UniProt, PeptideAtlas).

Run order: 01 → 02 → 03 → 04 → 05 → 06 → 07 → 09. Python ≥3.11 with numpy, pandas, scipy, statsmodels, scikit-learn,
lifelines, pyreadr. Scripts expect inputs under `data/` and write to `results/`; edit the path constants at the top
of each script. Random seeds are fixed. Peak memory ≈6 GB (step 01).
