"""03_metaprogrammes.py — recurrent malignant meta-programmes (NMF, after Gavish et al. 2023)."""
import numpy as np, pandas as pd, scipy.sparse as sp, pickle, warnings
from sklearn.decomposition import NMF
from scipy.cluster.hierarchy import linkage, fcluster
warnings.filterwarnings("ignore")
OUT = "results"
X = sp.load_npz(f"{OUT}/01_malignant_counts.npz").tocsc()       # genes x malignant cells
cells = pd.read_csv(f"{OUT}/01_malignant_cells.csv", index_col=0)["orig.ident"].values
genes = pd.read_csv(f"{OUT}/01_genes.csv").iloc[:, 0].values

progs = []   # (tumour, k, idx, set(top50))
for t in sorted(set(cells)):
    m = np.where(cells == t)[0]
    if len(m) < 100: continue
    Xt = X[:, m].toarray().astype(float)
    Xt = np.log1p(Xt / Xt.sum(0) * 1e4)
    expr = (Xt > 0).mean(1) >= 0.02
    var = Xt.var(1); var[~expr] = -1
    top = np.argsort(var)[::-1][:3000]
    Y = Xt[top]; Y = Y - Y.mean(1, keepdims=True); Y[Y < 0] = 0
    for k in range(4, 9):
        W = NMF(n_components=k, init="nndsvda", random_state=1, max_iter=500).fit(Y.T).components_   # k x genes
        for j in range(k):
            progs.append((t, k, set(genes[top[np.argsort(W[j])[::-1][:50]]])))
    print(t, len(m), flush=True)

pickle.dump(progs, open(f"{OUT}/03_programmes_raw.pkl","wb"))
# robust programmes: recur (overlap >=35 of 50) at another k in the same tumour; drop within-tumour redundancy
rob = []
for i, (t, k, s) in enumerate(progs):
    if any(t2 == t and k2 != k and len(s & s2) >= 35 for (t2, k2, s2) in progs):
        if not any(t2 == t and len(s & s2) >= 20 for (t2, _, s2) in rob):
            rob.append((t, k, s))
n = len(rob); J = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        J[i, j] = len(rob[i][2] & rob[j][2]) / len(rob[i][2] | rob[j][2])
cl = fcluster(linkage(1 - J[np.triu_indices(n, 1)], "average"), t=0.85, criterion="distance")
mps = []
for c in sorted(set(cl)):
    mem = [rob[i] for i in range(n) if cl[i] == c]
    tums = {m[0] for m in mem}
    if len(tums) < 3: continue
    cnt = pd.Series([g for m in mem for g in m[2]]).value_counts()
    mps.append(dict(id=c, n_tumours=len(tums), genes=list(cnt.index[:50])))
for mp in mps: print(mp["n_tumours"], mp["genes"][:15])
pickle.dump(mps, open(f"{OUT}/03_metaprogrammes.pkl", "wb"))
