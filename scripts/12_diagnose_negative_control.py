"""Step 12 - why balancing by OVERSAMPLING was dropped: why does the TCGA-vs-TCGA negative control score ~0.62 instead of 0.5? (selected 2,011 genes, z-score in fold)
 A: as in the main run (102 vs 701, oversample the small group)
 B: equal-sized random halves (402 vs 401) -> tests group-size effect
 C: 102 vs 701 but UNDERSAMPLE the big group (no duplicated samples) -> tests oversampling + early stopping
Result: A 0.62 (biased), B 0.50, C 0.50 -> oversampled duplicates leak into the MLP's early-stopping split;
step 11 therefore undersamples. Prints only.
Run: python scripts/12_diagnose_negative_control.py   (~1 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
g = pd.read_csv(C.SELECTED_GENES).gene.tolist()
T = pd.read_csv(C.ALIGNED["TCGA"], index_col=0, usecols=lambda c: c in set(g) or c == "Unnamed: 0")[g]
s = pd.read_csv(C.TCGA_SPLIT, index_col="sample_id").split
tr_ids = s[s == "train"].index
def z_in_fold(X, y, tr):
    Xf = X.copy(); m = np.zeros(len(y), bool); m[tr] = True
    for c in (0, 1):
        mu, sd = X[(y == c) & m].mean(0), X[(y == c) & m].std(0); Xf[y == c] = (X[y == c] - mu) / np.where(sd > 0, sd, 1)
    return Xf
def fold(k, tr, te, X, y, mode):
    Xf = z_in_fold(X, y, tr); r = np.random.default_rng(k)
    a, b = tr[y[tr] == 0], tr[y[tr] == 1]; small, big = (a, b) if len(a) < len(b) else (b, a)
    if mode == "over": trb = np.r_[big, small, r.choice(small, len(big) - len(small), replace=True)]
    elif mode == "under": trb = np.r_[small, r.choice(big, len(small), replace=False)]
    else: trb = tr
    sc = StandardScaler().fit(Xf[trb])
    m = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=k).fit(sc.transform(Xf[trb]), y[trb])
    return roc_auc_score(y[te], m.predict_proba(sc.transform(Xf[te]))[:, 1])
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
rng = np.random.default_rng(0)
for name, small_n, mode in [("A 102 vs 701, oversample", 102, "over"), ("B 402 vs 401 (equal)", 401, "none"),
                            ("C 102 vs 701, undersample", 102, "under")]:
    sm = pd.Index(np.random.default_rng(0).choice(tr_ids, size=small_n, replace=False)); bg = tr_ids.difference(sm)
    X = np.vstack([T.loc[bg].values, T.loc[sm].values]).astype("float32"); y = np.r_[np.zeros(len(bg), int), np.ones(len(sm), int)]
    au = Parallel(n_jobs=3)(delayed(fold)(k, tr, te, X, y, mode) for k, (tr, te) in enumerate(cv.split(X, y)))
    print(f"{name:28s} AUROC {np.mean(au):.3f} ± {np.std(au, ddof=1):.3f}", flush=True)
