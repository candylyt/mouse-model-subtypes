"""
Step 08 - numbers behind the exploratory comparison: all 10,352 genes vs the 2,011 selected genes.
Measures: dataset separation before z-scoring, subtype separation (silhouette) after z-scoring, how much of
each dataset's variation the joint PCs capture, mouse spread vs human spread, and how strongly the
mouse-only PCs track chip vs model (eta^2, silhouette).
Output: results/exploratory/comparison_metrics_all_vs_selected.csv
Run: python scripts/08_compare_gene_sets.py   (~2 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def load(n):
    c = pd.read_csv(C.ALIGNED[n], nrows=0).columns
    return pd.read_csv(C.ALIGNED[n], index_col=0, dtype={x: "float32" for x in c[1:]})
D = {"TCGA": load("TCGA"), "METABRIC": load("METABRIC"), "Mouse": load("Mouse")}
lab = pd.concat([pd.read_csv(C.TCGA_LABELS, index_col=0)["pam50"], pd.read_csv(C.METABRIC_LABELS, index_col=0)["pam50"]])
info = pd.read_csv(C.MOUSE_SAMPLES, index_col=0).loc[D["Mouse"].index]
SETS = {"all 10,352": list(D["TCGA"].columns), "selected 2,011": pd.read_csv(C.SELECTED_GENES).gene.tolist()}

def z(d):
    sd = d.std(ddof=0); return ((d - d.mean()) / sd.where(sd > 0, 1)).fillna(0)

def eta2(score, groups):           # share of a PC's spread explained by a grouping (0 = none, 1 = all)
    s = pd.Series(score, index=groups.index)
    return float(s.groupby(groups).transform("mean").var(ddof=0) / s.var(ddof=0))

rows = []
for name, g in SETS.items():
    raw = pd.concat([D[n][g] for n in D]); Z = pd.concat([z(D[n][g]) for n in D])
    src = pd.Series(np.repeat(list(D), [len(D[n]) for n in D]), index=Z.index)
    r = {"gene set": name}
    # before z-scoring: how cleanly do the 3 datasets separate?
    pr = PCA(10, svd_solver="randomized", random_state=0).fit(raw.values); xr = pr.transform(raw.values)
    r["before z: PC1+PC2 variation (%)"] = round(100 * pr.explained_variance_ratio_[:2].sum(), 1)
    r["before z: dataset separation (silhouette, PC1-2)"] = round(silhouette_score(xr[:, :2], src), 2)
    # after z-scoring: joint PCA
    p = PCA(10, svd_solver="randomized", random_state=0).fit(Z.values); x = p.transform(Z.values)
    r["after z: PC1+PC2 variation (%)"] = round(100 * p.explained_variance_ratio_[:2].sum(), 1)
    hm = (src != "Mouse").values
    r["human subtype separation (silhouette, PC1-10)"] = round(silhouette_score(x[hm, :10], lab.reindex(Z.index)[hm]), 3)
    r["Basal vs rest on PC1 (eta2)"] = round(eta2(x[hm, 0], (lab.reindex(Z.index)[hm] == "Basal")), 2)
    # how much of each dataset's own variation lies along the joint top-10 axes?
    for n in D:
        m = (src == n).values
        r[f"{n} variation captured by joint PC1-10 (%)"] = round(100 * (x[m, :10] ** 2).sum() / (Z.values[m] ** 2).sum(), 1)
    md = np.median(np.linalg.norm(x[~hm, :2], axis=1)); hd = np.median(np.linalg.norm(x[hm, :2], axis=1))
    r["mouse spread / human spread (PC1-2)"] = round(md / hd, 2)
    # mouse only
    zm = z(D["Mouse"][g]); pm = PCA(10, random_state=0).fit(zm.values); xm = pm.transform(zm.values)
    r["mouse PCA: PC1 variation (%)"] = round(100 * pm.explained_variance_ratio_[0], 1)
    r["mouse PC1 explained by chip (eta2)"] = round(eta2(xm[:, 0], info["platform"]), 2)
    r["mouse PC1 explained by model (eta2)"] = round(eta2(xm[:, 0], info["model"]), 2)
    r["mouse PC2 explained by chip (eta2)"] = round(eta2(xm[:, 1], info["platform"]), 2)
    r["mouse PC2 explained by model (eta2)"] = round(eta2(xm[:, 1], info["model"]), 2)
    keep = info["model"].map(info["model"].value_counts()) >= 5
    r["mouse grouping by model (silhouette, PC1-10, models n>=5)"] = round(silhouette_score(xm[keep.values, :10], info["model"][keep]), 3)
    r["mouse grouping by chip (silhouette, PC1-10)"] = round(silhouette_score(xm[:, :10], info["platform"]), 3)
    rows.append(r); print(name, "done", flush=True)
out = pd.DataFrame(rows).set_index("gene set").T
out.to_csv(C.out_dir(C.RESULTS, "exploratory") / "comparison_metrics_all_vs_selected.csv"); print(out.to_string())
