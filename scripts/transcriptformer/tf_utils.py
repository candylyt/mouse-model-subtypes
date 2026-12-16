"""
Helpers for running TranscriptFormer on bulk breast tumour data (TCGA, METABRIC, GSE42640 mouse).

Used by the three notebooks in this folder:
  01_prepare_inputs.ipynb   (CPU)  expression tables -> pseudo-count AnnData files
  02_run_inference.ipynb    (GPU)  pilot, small tuning grid on TCGA train, full embedding runs
  03_evaluate.ipynb         (CPU)  subtype classifier, mouse predictions, species / platform checks

Plain-English summary of the main idea
--------------------------------------
TranscriptFormer was trained on single cells, where the input is "which genes were seen, and how many
copies (counts)". Our data are bulk tumours measured three different ways:
  * TCGA      RNA-seq RSEM values (counts-like, but ~19 million per sample instead of ~10 thousand)
  * METABRIC  log2 microarray intensities (not counts at all)
  * mouse     log2 RATIOS to a reference RNA on 4 different Agilent chips (not counts, and
              each chip measures a different set of genes)
To give all three the same "single-cell-like" shape we
  1. rank the genes inside each sample (highest expressed first),
  2. give the gene at each rank the typical TCGA value for that rank ("quantile mapping"),
  3. scale every sample to the same small total (like one cell's library size) and round to integers.
After this, the three datasets differ only in WHICH genes are high or low, which is the biology we want
the model to read, and not in the measurement scale.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SUBTYPES = ["LumA", "LumB", "Basal", "Her2"]     # same column order as the other methods' outputs
MARKERS = {"basal": ["KRT5", "KRT14", "KRT17"], "luminal": ["ESR1", "FOXA1", "GATA3"], "her2": ["ERBB2", "GRB7"]}

# --------------------------------------------------------------------------------------------- paths
@dataclass
class Paths:
    data_dir: str            # the project "code" folder (contains tcga_expr.csv etc.)
    tf_dir: str = None       # this folder (code/TranscriptFormer)

    def __post_init__(self):
        if self.tf_dir is None:
            self.tf_dir = os.path.join(self.data_dir, "TranscriptFormer")
        for sub in ["inputs", "embeddings", "results", "figures", "cache", "logs"]:
            os.makedirs(os.path.join(self.tf_dir, sub), exist_ok=True)

    def d(self, name):      return os.path.join(self.data_dir, name)
    def t(self, *parts):    return os.path.join(self.tf_dir, *parts)


def log(paths: Paths, msg: str, fname="progress_log.txt"):
    """Print and append a timestamped line to logs/<fname> so every run leaves a record."""
    from datetime import datetime
    line = f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(line)
    with open(paths.t("logs", fname), "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------- loading tables
def load_expression(paths: Paths, dataset: str) -> pd.DataFrame:
    """samples x gene-symbol table, float32. Mouse symbols are upper-case; NaN = gene not on that chip."""
    f = {"tcga": "tcga_expr.csv", "metabric": "metabric_expr.csv", "mouse": "mouse_expr.csv"}[dataset]
    df = pd.read_csv(paths.d(f), index_col=0)
    df = df.astype("float32")
    df.columns = df.columns.astype(str)
    return df


def load_sample_info(paths: Paths) -> dict[str, pd.DataFrame]:
    """obs tables (one row per sample) with the columns we want carried into the AnnData / results."""
    split = pd.read_csv(paths.d("tcga_split.csv"), index_col="sample_id")
    tcga = split.rename(columns={"pam50": "pam50"})[["split", "pam50"]].copy()
    tcga["dataset"], tcga["species"] = "TCGA", "human"
    mb = pd.read_csv(paths.d("metabric_labels.csv"), index_col=0)
    mb["split"], mb["dataset"], mb["species"] = "external", "METABRIC", "human"
    ms = pd.read_csv(paths.d("mouse_samples.csv"), index_col="sample_id")
    ms = ms[["model", "tumor_or_normal", "paper_expr_class", "platform", "strain", "lab"]].copy()
    ms["dataset"], ms["species"], ms["split"], ms["pam50"] = "GSE42640", "mouse", "mouse", "unknown"
    for t in (tcga, mb, ms):
        t.index = t.index.astype(str)
        t.index.name = "sample_id"
    return {"tcga": tcga, "metabric": mb, "mouse": ms}


# ------------------------------------------------------------------------------- gene ID mapping
def shared_gene_map(paths: Paths) -> dict[str, pd.Series]:
    """For the 10,352 shared one-to-one orthologs: dataset column name -> Ensembl ID (already in shared_genes.csv)."""
    s = pd.read_csv(paths.d("shared_genes.csv"))
    return {"tcga": pd.Series(s.human_ensembl.values, index=s.tcga_col.astype(str)),
            "metabric": pd.Series(s.human_ensembl.values, index=s.metabric_col.astype(str)),
            "mouse": pd.Series(s.mouse_ensembl.values, index=s.mouse_col.astype(str))}


def _ortholog_name_maps(paths: Paths):
    """Offline first pass for 'all genes': gene names in the Ensembl BioMart ortholog table you downloaded.
    Returns {UPPER symbol -> ENSG} and {UPPER symbol -> ENSMUSG}; names pointing to >1 ID are dropped."""
    o = pd.read_csv(paths.d("human_mouse_orthologs.tsv"), sep="\t")
    out = {}
    for name_col, id_col, key in [("Gene name", "Gene stable ID", "human"),
                                  ("Mouse gene name", "Mouse gene stable ID", "mouse")]:
        t = o[[name_col, id_col]].dropna().drop_duplicates()
        t[name_col] = t[name_col].astype(str).str.upper()
        n_ids = t.groupby(name_col)[id_col].nunique()
        t = t[t[name_col].isin(n_ids[n_ids == 1].index)]
        out[key] = dict(zip(t[name_col], t[id_col]))
    return out["human"], out["mouse"]


def _mygene_lookup(symbols, species: str, scope: str) -> dict[str, str]:
    """Query mygene.info (needs internet, works on Colab). Keeps only symbols with exactly ONE Ensembl gene ID
    of the right species, so ambiguous names are dropped instead of guessed."""
    import mygene
    prefix = "ENSG0" if species == "human" else "ENSMUSG0"
    mg = mygene.MyGeneInfo()
    res = mg.querymany(list(symbols), scopes=scope, fields="ensembl.gene", species=species,
                       returnall=True, verbose=False)
    hits: dict[str, set] = {}
    for r in res["out"]:
        if r.get("notfound"):
            continue
        ens = r.get("ensembl")
        ens = ens if isinstance(ens, list) else [ens] if ens else []
        ids = {e["gene"] for e in ens if isinstance(e, dict) and str(e.get("gene", "")).startswith(prefix)}
        hits.setdefault(r["query"], set()).update(ids)
    return {q: next(iter(ids)) for q, ids in hits.items() if len(ids) == 1}


def all_gene_map(paths: Paths, dataset: str, symbols, use_mygene=True) -> pd.Series:
    """Symbol -> Ensembl ID for EVERY symbol a dataset has (the 'all genes' sensitivity run).
    Order of trust: (1) shared_genes.csv, (2) BioMart ortholog table names, (3) mygene exact symbol,
    (4) mygene alias / previous symbol (TCGA uses some 2010-era names like A2BP1 = RBFOX1).
    Result is cached in cache/ so mygene is only queried once."""
    cache = paths.t("cache", f"symbol2ensembl_{dataset}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0)["ensembl_id"]
    species = "mouse" if dataset == "mouse" else "human"
    symbols = pd.Index(symbols).astype(str)
    shared = shared_gene_map(paths)[dataset]
    h, m = _ortholog_name_maps(paths)
    names = m if species == "mouse" else h
    rows = []
    for s in symbols:
        if s in shared.index:
            rows.append((s, shared[s], "shared_genes"))
        elif s.upper() in names:
            rows.append((s, names[s.upper()], "biomart_name"))
        else:
            rows.append((s, None, None))
    t = pd.DataFrame(rows, columns=["symbol", "ensembl_id", "source"]).set_index("symbol")
    if use_mygene:
        for scope in ["symbol", "alias"]:
            todo = t.index[t.ensembl_id.isna()]
            if len(todo) == 0:
                break
            try:
                found = _mygene_lookup(todo, species, scope)
            except Exception as e:                       # no internet / API down: keep what we have
                print(f"mygene {scope} lookup failed ({e!r}); continuing without it")
                break
            idx = [q for q in todo if q in found]
            t.loc[idx, "ensembl_id"] = [found[q] for q in idx]
            t.loc[idx, "source"] = f"mygene_{scope}"
    t.to_csv(cache)
    return t["ensembl_id"]


def collapse_to_ensembl(df: pd.DataFrame, col2ens: pd.Series) -> pd.DataFrame:
    """Rename columns to Ensembl IDs; if two symbols hit the same ID, average them (NaN-aware).
    Columns with no ID are dropped."""
    col2ens = col2ens.dropna()
    keep = [c for c in df.columns if c in col2ens.index]
    sub = df[keep]
    ids = col2ens.loc[keep].values
    if pd.Index(ids).is_unique:
        sub.columns = ids
        return sub
    return sub.T.groupby(ids).mean().T          # mean skips NaN


# ------------------------------------------------------------------------- bulk -> pseudo-counts
def tcga_reference_profile(tcga_linear: pd.DataFrame, n_grid: int = 20000) -> np.ndarray:
    """The 'typical' TCGA expression value at each rank.
    Each TCGA sample is scaled to 1e6 total (CPM), sorted high -> low, and the sorted curves are averaged.
    Returned on a fixed grid of n_grid quantiles so it can be applied to gene sets of any size."""
    X = tcga_linear.values.astype("float64")
    X = X / X.sum(1, keepdims=True) * 1e6
    S = -np.sort(-X, axis=1)                                     # descending
    q_src = (np.arange(S.shape[1]) + 0.5) / S.shape[1]
    q_grid = (np.arange(n_grid) + 0.5) / n_grid
    return np.interp(q_grid, q_src, S.mean(0))


def quantile_map(values: pd.DataFrame, ref: np.ndarray) -> pd.DataFrame:
    """Rank genes within each sample (ties averaged; NaN = not measured -> 0) and replace each value by the
    reference value at the same quantile. Output has the TCGA-like 'shape' for every sample, whatever the
    original scale (counts, log intensity, log ratio)."""
    X = values.values.astype("float64")
    out = np.zeros_like(X)
    q_grid = (np.arange(len(ref)) + 0.5) / len(ref)
    for i in range(X.shape[0]):
        ok = ~np.isnan(X[i])
        m = ok.sum()
        r = rankdata(-X[i, ok], method="average")               # 1 = highest
        out[i, ok] = np.interp((r - 0.5) / m, q_grid, ref)
    return pd.DataFrame(out.astype("float32"), index=values.index, columns=values.columns)


def to_cell_counts(X: np.ndarray, library_size: float) -> np.ndarray:
    """Scale each sample to `library_size` total and round to integers, i.e. make it look like one cell with
    that many RNA molecules. Low genes round to 0 and drop out, as they would in a real cell."""
    X = np.asarray(X, dtype="float64")
    X = X / X.sum(1, keepdims=True) * library_size
    return np.rint(X).astype("int32")


def count_profile(counts: np.ndarray, max_len: int = 2047, clip: int = 30) -> dict:
    """What the model will actually see: expressed genes per sample, and among the top-`max_len` genes the
    share that hit the clip value (too many = the model can't tell high from very high) and that equal 1."""
    nz = (counts > 0).sum(1)
    top = -np.sort(-counts, axis=1)[:, :max_len]
    top_nz = top[top > 0]
    return {"median_expressed_genes": float(np.median(nz)),
            "frac_samples_filling_context": float((nz >= max_len).mean()),
            "frac_top_genes_clipped": float((top_nz >= clip).mean()),
            "frac_top_genes_equal_1": float((top_nz == 1).mean()),
            "median_total_in_top": float(np.median(np.minimum(top, clip).sum(1)))}


# -------------------------------------------------------------------------------------- AnnData I/O
def make_anndata(counts: np.ndarray, obs: pd.DataFrame, ensembl_ids, symbols=None, assay="unknown",
                 aux_col="assay"):
    """AnnData in the shape TranscriptFormer expects: raw integer counts in X, var['ensembl_id'],
    any metadata in obs (passed through to the output). `assay` fills the model's technology token, stored in
    obs[aux_col]; the right column name is read from the checkpoint's config.json in notebook 02."""
    import anndata as ad
    from scipy import sparse
    var = pd.DataFrame(index=pd.Index(list(ensembl_ids), name="ensembl_id_index").astype(str))
    var["ensembl_id"] = var.index.values
    if symbols is not None:
        var["symbol"] = list(symbols)
    obs = obs.copy()
    obs["sample_id"] = obs.index.astype(str)     # explicit copy, so IDs survive even if the output re-indexes rows
    if aux_col:
        obs[aux_col] = assay
    for c in obs.columns:                       # h5ad wants plain strings, not mixed objects
        if obs[c].dtype == object:
            obs[c] = obs[c].astype(str)
    a = ad.AnnData(X=sparse.csr_matrix(counts.astype("float32")), obs=obs, var=var)
    return a


def write_counts_h5ad(cpm: pd.DataFrame, obs: pd.DataFrame, library_size: float, path: str,
                      assay="unknown", aux_col="assay", symbols=None):
    """pseudo-CPM table -> integer 'single-cell-like' counts at `library_size` -> .h5ad ready for the CLI."""
    counts = to_cell_counts(cpm.values, library_size)
    a = make_anndata(counts, obs.loc[cpm.index], cpm.columns, symbols=symbols, assay=assay, aux_col=aux_col)
    a.write_h5ad(path)
    return a


def save_pseudocpm(cpm: pd.DataFrame, obs: pd.DataFrame, symbols, path: str):
    """Store the quantile-mapped (not yet rounded) matrix; notebook 02 turns it into counts at any library size."""
    import anndata as ad
    var = pd.DataFrame({"ensembl_id": cpm.columns.astype(str), "symbol": list(symbols)},
                       index=cpm.columns.astype(str))
    o = obs.loc[cpm.index].copy()
    for c in o.columns:
        if o[c].dtype == object:
            o[c] = o[c].astype(str)
    ad.AnnData(X=cpm.values.astype("float32"), obs=o, var=var).write_h5ad(path, compression="gzip")


def load_pseudocpm(path: str):
    """-> (pseudo-CPM DataFrame samples x Ensembl IDs, obs DataFrame, symbols Series indexed by Ensembl ID)."""
    import anndata as ad
    a = ad.read_h5ad(path)
    X = a.X if isinstance(a.X, np.ndarray) else a.X.toarray()
    df = pd.DataFrame(X, index=a.obs_names.astype(str), columns=a.var_names.astype(str))
    return df, a.obs.copy(), a.var["symbol"]


# ----------------------------------------------------------------------------------- evaluation
def load_embeddings(path: str) -> pd.DataFrame:
    """TranscriptFormer output .h5ad -> samples x dims DataFrame (index = sample IDs from obs)."""
    import anndata as ad
    a = ad.read_h5ad(path)
    E = np.asarray(a.obsm["embeddings"], dtype="float32")
    ids = a.obs["sample_id"].astype(str).values if "sample_id" in a.obs else a.obs_names.astype(str)
    return pd.DataFrame(E, index=pd.Index(ids, name="sample_id"), columns=[f"tf{i}" for i in range(E.shape[1])])


def subtype_metrics(y_true, proba: np.ndarray, classes=SUBTYPES) -> dict:
    """macro-F1 plus one-vs-rest area under the precision-recall curve for each subtype (same as baselines)."""
    from sklearn.metrics import f1_score, average_precision_score
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[proba.argmax(1)]
    out = {"macro_F1": f1_score(y_true, pred, labels=classes, average="macro")}
    for j, c in enumerate(classes):
        out[f"auPR_{c}"] = average_precision_score(y_true == c, proba[:, j])
    return out


def fit_logreg(X_train, y_train, Cs=(0.001, 0.01, 0.1, 1.0, 10.0), seed=0):
    """Standardise -> multinomial logistic regression; C picked by 5-fold CV macro-F1 on the TRAINING set only.
    class_weight='balanced' because HER2 is only ~8% of TCGA."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    gs = GridSearchCV(pipe, {"logisticregression__C": list(Cs)}, scoring="f1_macro",
                      cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs


def proba_in_order(model, X, classes=SUBTYPES) -> np.ndarray:
    p = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in classes]
    return p[:, order]


def cv_macro_f1(X, y, seed=0, n_splits=5) -> tuple[float, float]:
    """Quick score used to compare pilot settings: 5-fold CV macro-F1 of a fixed logistic regression."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
    s = cross_val_score(pipe, X, y, cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed), scoring="f1_macro")
    return float(s.mean()), float(s.std())


def species_check(E_a: np.ndarray, E_b: np.ndarray, seed=0, n_splits=5, n_repeats=5) -> pd.DataFrame:
    """Same protocol as ../species_check_embeddings: can a classifier tell group A from group B?
    Logistic regression (C=1) and a small MLP, stratified 5-fold x 5 repeats, larger group undersampled in each
    training fold, AUROC on held-out samples. 0.5 = indistinguishable (well mixed), 1.0 = fully separated."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    X = np.vstack([E_a, E_b]).astype("float32")
    y = np.r_[np.zeros(len(E_a), int), np.ones(len(E_b), int)]
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        r = np.random.default_rng(k)
        a, b = tr[y[tr] == 0], tr[y[tr] == 1]
        sm, bg = (a, b) if len(a) < len(b) else (b, a)
        trb = np.r_[sm, r.choice(bg, len(sm), replace=False)]
        sc = StandardScaler().fit(X[trb])
        for kind in ["LogReg", "MLP"]:
            mdl = (LogisticRegression(C=1.0, max_iter=5000) if kind == "LogReg" else
                   MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=k))
            mdl.fit(sc.transform(X[trb]), y[trb])
            p = mdl.predict_proba(sc.transform(X[te]))[:, 1]
            rows.append({"classifier": kind, "fold": k, "AUROC": roc_auc_score(y[te], p),
                         "balanced_accuracy": balanced_accuracy_score(y[te], (p >= .5).astype(int))})
    return pd.DataFrame(rows)


def knn_subtype_vote(E_query: np.ndarray, E_ref: np.ndarray, y_ref, k=15, classes=SUBTYPES) -> np.ndarray:
    """Alignment-free second opinion: cosine k-nearest human neighbours, share of each subtype among them."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(E_ref)
    _, idx = nn.kneighbors(E_query)
    y_ref = np.asarray(y_ref)
    return np.stack([(y_ref[idx] == c).mean(1) for c in classes], axis=1)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
