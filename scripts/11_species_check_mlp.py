"""
Step 11 - species/platform check with a NONLINEAR classifier (small MLP).
Why: per-dataset z-scoring makes every gene's average identical in both groups, so a linear model
(logistic regression) scores AUROC 0.5 by construction (see ../species_check). An MLP can still pick up
differences in how genes vary together and in the shape of their distributions.

Comparisons (no subtype labels used):
  human vs mouse   : TCGA training tumours (803, tcga_split.csv) vs mouse tumours (102; normals dropped)
  TCGA vs METABRIC : TCGA training tumours (803) vs all METABRIC (1,608)   -> platform only, same species
  negative control : TCGA training tumours split at random into 102 vs 701 -> should score ~0.5
Inputs: log (aligned values as given, reference) | zscore_in_fold (arm A: per-group mean/sd from the fold's
        training samples only) | rank (arm B: Sally's rank files, used as given; she ranked each sample
        across all 10,352 genes with r = rank, value = norm.ppf((r - 0.5) / 10352)) |
        rank_then_zscore_in_fold (variant 3: rank values, then z-scored per dataset inside each fold)
Model (fixed, not tuned): StandardScaler + MLPClassifier(hidden=(64,), relu, alpha=1e-3, adam,
        early_stopping on 10% of the training fold, max_iter=300); the larger group is randomly
        UNDERSAMPLED to the smaller group's size within each training fold (oversampling duplicates leaked
        into early stopping and inflated the negative control to 0.62; see diagnose_control.py).
CV: stratified 5-fold x 5 repeats, seed 0; AUROC on held-out samples (+ balanced accuracy).
Outputs: results/species_check/mlp_summary.csv, mlp_results_per_fold.csv (cache: results/species_check/parts/mlp)
Run in pieces (each finished setting is cached):  python scripts/11_species_check_mlp.py ["comparison"] [input] [genes]
e.g.  python scripts/11_species_check_mlp.py "human vs mouse" rank "selected 2,011"
Run with no arguments to finish anything missing and write the summary (~5-10 min in total, 3 CPU cores).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import os, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

RANK_FILES = {k: str(v) for k, v in C.RANKED.items()}
RES = C.out_dir(C.RESULTS, "species_check")

def load(path):
    c = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, index_col=0, dtype={x: "float32" for x in c[1:]})

log = {k: load(C.ALIGNED[k]) for k in ("TCGA", "METABRIC", "Mouse")}
inputs = {"log": log, "zscore_in_fold": log}
if all(os.path.exists(f) for f in RANK_FILES.values()):
    inputs["rank"] = {k: load(f) for k, f in RANK_FILES.items()}
    inputs["rank_then_zscore_in_fold"] = inputs["rank"]
print("inputs:", list(inputs), flush=True)

split = pd.read_csv(C.TCGA_SPLIT, index_col="sample_id")["split"]
tcga_train = split[split == "train"].index
info = pd.read_csv(C.MOUSE_SAMPLES, index_col=0)
mouse_tum = info[info.tumor_or_normal == "tumor"].index
rng = np.random.default_rng(0)
ctrl_small = pd.Index(rng.choice(tcga_train, size=len(mouse_tum), replace=False))
ctrl_big = tcga_train.difference(ctrl_small)
genesets = {"selected 2,011": pd.read_csv(C.SELECTED_GENES).gene.tolist(),
            "all 10,352": list(log["TCGA"].columns)}
groups = {"human vs mouse": ("TCGA", tcga_train, "Mouse", mouse_tum),
          "TCGA vs METABRIC": ("TCGA", tcga_train, "METABRIC", log["METABRIC"].index),
          "negative control (TCGA vs TCGA)": ("TCGA", ctrl_big, "TCGA", ctrl_small)}

def prepare(X, y, tr, inp):
    """arm A and variant 3: per-group z-scoring from this fold's training rows. 'log' and arm B 'rank' are used as given
    (Sally's rank-based inverse-normal transform is per sample and needs no fitting)."""
    if inp in ("log", "rank"):
        return X
    Xf = X.copy(); is_tr = np.zeros(len(y), bool); is_tr[tr] = True
    for c in (0, 1):
        rows, trc = y == c, (y == c) & is_tr
        mu, sd = X[trc].mean(0), X[trc].std(0)
        Xf[rows] = (X[rows] - mu) / np.where(sd > 0, sd, 1)
    return Xf

def one_fold(k, tr, te, X, y, inp, meta):
    Xf = prepare(X, y, tr, inp)
    r = np.random.default_rng(k)
    a, b = tr[y[tr] == 0], tr[y[tr] == 1]                     # UNDERSAMPLE the bigger group to balance
    small, big = (a, b) if len(a) < len(b) else (b, a)          # (oversampling duplicates leak into the MLP's
    tr_bal = np.r_[small, r.choice(big, len(small), replace=False)]  #  early-stopping split; see diagnose_control.py)
    sc = StandardScaler().fit(Xf[tr_bal])
    m = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=k)
    m.fit(sc.transform(Xf[tr_bal]), y[tr_bal])
    p = m.predict_proba(sc.transform(Xf[te]))[:, 1]
    return {**meta, "fold": k, "AUROC": roc_auc_score(y[te], p),
            "balanced_accuracy": balanced_accuracy_score(y[te], (p >= .5).astype(int)), "epochs": m.n_iter_}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
PARTS = C.out_dir(RES, "parts", "mlp")
ONLY = sys.argv[1:]
rows = []
for comp, (a, ia, b, ib) in groups.items():
    for inp, D in inputs.items():
        for gname, genes in genesets.items():
            part = PARTS / (f"{comp}__{inp}__{gname}".replace(" ", "_").replace(",", "").replace("(", "").replace(")", "") + ".csv")
            if os.path.exists(part):
                rows += pd.read_csv(part).to_dict("records"); continue
            if ONLY and not all(o in (comp, inp, gname) for o in ONLY):
                continue
            t0 = time.time()
            X = np.vstack([D[a].loc[ia, genes].values, D[b].loc[ib, genes].values]).astype("float32")
            y = np.r_[np.zeros(len(ia), int), np.ones(len(ib), int)]
            meta = {"comparison": comp, "input": inp, "genes": gname, "n_class0": len(ia), "n_class1": len(ib)}
            res = Parallel(n_jobs=3)(delayed(one_fold)(k, tr, te, X, y, inp, meta) for k, (tr, te) in enumerate(cv.split(X, y)))
            pd.DataFrame(res).to_csv(part, index=False); rows += res
            print(f"{comp:32s} {inp:15s} {gname:15s} AUROC {np.mean([r['AUROC'] for r in res]):.3f}  ({time.time() - t0:.0f}s)", flush=True)
if ONLY:
    sys.exit(0)
res = pd.DataFrame(rows); res.to_csv(RES / "mlp_results_per_fold.csv", index=False)
summ = res.groupby(["comparison", "genes", "input"], sort=False).agg(
    n_class0=("n_class0", "first"), n_class1=("n_class1", "first"),
    AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std"),
    bal_acc_mean=("balanced_accuracy", "mean"), bal_acc_sd=("balanced_accuracy", "std"),
    median_epochs=("epochs", "median")).round(3).reset_index()
summ.to_csv(RES / "mlp_summary.csv", index=False)
pd.set_option("display.width", 220); print(summ.to_string(index=False))
