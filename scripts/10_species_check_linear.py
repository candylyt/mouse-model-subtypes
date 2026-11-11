"""
Step 10 - species/platform check with a LINEAR classifier (professor's comment): after preprocessing, can a simple classifier still
tell which dataset a sample came from?  AUROC 0.5 = cannot (good), 1.0 = perfectly (gap remains).

Comparisons (no subtype labels are used anywhere):
  human vs mouse   : TCGA training tumours (803, tcga_split.csv) vs mouse tumours (102; 8 normals dropped)
  TCGA vs METABRIC : TCGA training tumours (803) vs all METABRIC (1,608)  -> same species, platform only
Inputs ("arms"):
  log   : the aligned log values as given (reference "before" row)
  zscore: arm A, each gene z-scored within each dataset using ALL its samples (as the pipeline does).
          CAUTION: in CV this leaks the held-out samples into the centring and pushes AUROC BELOW 0.5.
  zscore_in_fold: arm A done correctly for CV: mean/sd per dataset from that fold's training samples only
  rank  : arm B, Sally's rank-normalised matrices; run automatically once RANK_FILES exist
Gene sets: the 2,011 selected genes and all 10,352 shared genes.
Model: StandardScaler + LogisticRegression(C=1, class_weight="balanced"); fixed, no tuning.
CV: stratified 5-fold, repeated 5 times (25 held-out scores per setting), seed 0.
Result to remember: with per-dataset z-scoring a linear model scores AUROC 0.5 BY CONSTRUCTION (every gene's
average is equal in both groups), so this check is uninformative for z-scored data -> see step 11 (MLP).
Outputs: results/species_check/linear_summary.csv, linear_results_per_fold.csv (cache: results/species_check/parts/linear)
Run: python scripts/10_species_check_linear.py   (~2 min; optional filters as in step 11)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import os, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

RANK_FILES = {k: str(v) for k, v in C.RANKED.items()}
RES = C.out_dir(C.RESULTS, "species_check")

def load(path):
    c = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, index_col=0, dtype={x: "float32" for x in c[1:]})

def zscore(d):
    sd = d.std(ddof=0)
    return ((d - d.mean()) / sd.where(sd > 0, 1)).fillna(0).astype("float32")

log = {k: load(C.ALIGNED[k]) for k in ("TCGA", "METABRIC", "Mouse")}
arms = {"log": log, "zscore": {k: zscore(v) for k, v in log.items()},
        "zscore_in_fold": log}      # z-scored per dataset INSIDE each fold, from training samples only
if all(os.path.exists(f) for f in RANK_FILES.values()):
    arms["rank"] = {k: load(f) for k, f in RANK_FILES.items()}
print("arms:", list(arms), flush=True)

split = pd.read_csv(C.TCGA_SPLIT, index_col="sample_id")["split"]
tcga_train = split[split == "train"].index
info = pd.read_csv(C.MOUSE_SAMPLES, index_col=0)
mouse_tum = info[info.tumor_or_normal == "tumor"].index
genesets = {"selected 2,011": pd.read_csv(C.SELECTED_GENES).gene.tolist(),
            "all 10,352": list(log["TCGA"].columns)}
groups = {"human vs mouse": ("TCGA", tcga_train, "Mouse", mouse_tum),
          "TCGA vs METABRIC": ("TCGA", tcga_train, "METABRIC", log["METABRIC"].index)}

import sys
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
PARTS = C.out_dir(RES, "parts", "linear")
ONLY = sys.argv[1:]          # optional filter, e.g.  python species_check.py "TCGA vs METABRIC" zscore
rows = []
for comp, (a, ia, b, ib) in groups.items():
    for arm, D in arms.items():
        for gname, genes in genesets.items():
            part = PARTS / (f"{comp}__{arm}__{gname}".replace(" ", "_").replace(",", "") + ".csv")
            if os.path.exists(part):                       # finished earlier: reuse
                rows += pd.read_csv(part).to_dict("records"); continue
            if ONLY and not all(o in (comp, arm, gname) for o in ONLY):
                continue
            t0 = time.time(); n0 = len(rows)
            X = np.vstack([D[a].loc[ia, genes].values, D[b].loc[ib, genes].values])
            y = np.r_[np.zeros(len(ia)), np.ones(len(ib))]
            def one_fold(k, tr, te):
                if arm == "zscore_in_fold":                 # per-dataset mean/sd from this fold's training rows
                    Xf = X.copy()
                    for c in (0, 1):
                        rows_c, tr_c = (y == c), (y == c) & np.isin(np.arange(len(y)), tr)
                        mu, sd = X[tr_c].mean(0), X[tr_c].std(0)
                        Xf[rows_c] = (X[rows_c] - mu) / np.where(sd > 0, sd, 1)
                else:
                    Xf = X
                X_ = Xf
                m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
                m.fit(X_[tr], y[tr])
                return {"comparison": comp, "input": arm, "genes": gname, "fold": k,
                        "n_class0": int((y == 0).sum()), "n_class1": int((y == 1).sum()),
                        "AUROC": roc_auc_score(y[te], m.predict_proba(X_[te])[:, 1]),
                        "balanced_accuracy": balanced_accuracy_score(y[te], m.predict(X_[te]))}
            rows += Parallel(n_jobs=3)(delayed(one_fold)(k, tr, te) for k, (tr, te) in enumerate(cv.split(X, y)))
            pd.DataFrame(rows[n0:]).to_csv(part, index=False)
            print(f"{comp:17s} {arm:7s} {gname:15s} done in {time.time() - t0:.0f}s", flush=True)
if ONLY: sys.exit(0)         # partial run: stop here; run without arguments to build the summary

res = pd.DataFrame(rows); res.to_csv(RES / "linear_results_per_fold.csv", index=False)
summ = res.groupby(["comparison", "genes", "input"], sort=False).agg(
    n_class0=("n_class0", "first"), n_class1=("n_class1", "first"),
    AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std"),
    bal_acc_mean=("balanced_accuracy", "mean"), bal_acc_sd=("balanced_accuracy", "std")).round(3).reset_index()
summ.to_csv(RES / "linear_summary.csv", index=False)

pd.set_option("display.width", 200); print(summ.to_string(index=False))
