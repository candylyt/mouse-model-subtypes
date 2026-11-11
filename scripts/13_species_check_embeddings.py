"""
Step 13 - species check on LEARNED features: can a classifier tell human from mouse using Sally's embeddings?
  results/models/embedding_dann_mouse.csv : DANN encoder output (64 units), TCGA (945) + mouse (110)
  results/models/embedding_mlp.csv : same network trained WITHOUT the adversarial loss (control)
Comparisons: human vs mouse = TCGA training tumours (803, tcga_split.csv) vs mouse tumours (102);
             negative control = TCGA training tumours split at random into 701 vs 102 (should be ~0.5).
Classifiers (fixed, as in step 11): MLP(64 ReLU, alpha=1e-3, adam, early stopping,
  max_iter=300) and, alongside, logistic regression (C=1). Embeddings used as given + StandardScaler fitted
  on the training fold. Larger group undersampled to the smaller one in each training fold.
CV: stratified 5-fold x 5 repeats, seed 0; AUROC on held-out samples (+ balanced accuracy).
Note: the embeddings come from networks trained on these same TCGA training tumours (and, for DANN, on the
mouse samples without labels), so this measures how separable the learned features are, as DANN intends.
Outputs: results/species_check/embeddings_summary.csv, embeddings_results_per_fold.csv
Run: python scripts/13_species_check_embeddings.py   (~1 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

FILES = C.EMBEDDINGS
RES = C.out_dir(C.RESULTS, "species_check")
split = pd.read_csv(C.TCGA_SPLIT, index_col="sample_id")["split"]
tcga_train = split[split == "train"].index
info = pd.read_csv(C.MOUSE_SAMPLES, index_col=0)
mouse_tum = info[info.tumor_or_normal == "tumor"].index
small = pd.Index(np.random.default_rng(0).choice(tcga_train, size=len(mouse_tum), replace=False))
groups = {"human vs mouse": (tcga_train, mouse_tum),
          "negative control (TCGA vs TCGA)": (tcga_train.difference(small), small)}

def model(kind, k):
    if kind == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=k)
    return LogisticRegression(C=1.0, max_iter=5000)

def one_fold(k, tr, te, X, y, kind, meta):
    r = np.random.default_rng(k)
    a, b = tr[y[tr] == 0], tr[y[tr] == 1]
    sm, bg = (a, b) if len(a) < len(b) else (b, a)
    trb = np.r_[sm, r.choice(bg, len(sm), replace=False)]
    sc = StandardScaler().fit(X[trb]); m = model(kind, k).fit(sc.transform(X[trb]), y[trb])
    p = m.predict_proba(sc.transform(X[te]))[:, 1]
    return {**meta, "fold": k, "AUROC": roc_auc_score(y[te], p), "balanced_accuracy": balanced_accuracy_score(y[te], (p >= .5).astype(int))}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
rows = []
for emb, f in FILES.items():
    E = pd.read_csv(f, index_col=0).drop(columns="species")
    for comp, (ia, ib) in groups.items():
        X = np.vstack([E.loc[ia].values, E.loc[ib].values]).astype("float32")
        y = np.r_[np.zeros(len(ia), int), np.ones(len(ib), int)]
        for kind in ["MLP", "LogReg"]:
            meta = {"features": emb, "comparison": comp, "classifier": kind, "n_class0": len(ia), "n_class1": len(ib)}
            rows += Parallel(n_jobs=3)(delayed(one_fold)(k, tr, te, X, y, kind, meta) for k, (tr, te) in enumerate(cv.split(X, y)))
res = pd.DataFrame(rows); res.to_csv(RES / "embeddings_results_per_fold.csv", index=False)
summ = res.groupby(["comparison", "classifier", "features"], sort=False).agg(
    n_class0=("n_class0", "first"), n_class1=("n_class1", "first"),
    AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std"),
    bal_acc_mean=("balanced_accuracy", "mean"), bal_acc_sd=("balanced_accuracy", "std")).round(3).reset_index()
summ.to_csv(RES / "embeddings_summary.csv", index=False)
# paired difference DANN - MLP on the same folds
for kind in ["MLP", "LogReg"]:
    a = res[(res.comparison == "human vs mouse") & (res.classifier == kind)]
    d = a[a.features == "DANN embedding"].AUROC.values - a[a.features.str.startswith("MLP")].AUROC.values
    print(f"{kind}: DANN minus MLP-embedding AUROC on same folds: mean {d.mean():+.3f}, sd {d.std(ddof=1):.3f}, DANN lower on {(d < 0).sum()}/25")
pd.set_option("display.width", 220); print(summ.to_string(index=False))
