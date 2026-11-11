"""
Step 06 - supporting check: does keeping only the top-N most variable genes lose anything vs all 10,352?
Protocol (proposal: all decisions on human training data only)
  * uses the 803 TCGA training tumours (data/processed/tcga_split.csv); the 142 test tumours are never read
  * 5-fold cross-validation inside them; gene ranking, z-scoring and model fitting on the training fold only
  * METABRIC labels never used; METABRIC and mouse used unlabelled, only as a descriptive coverage check
  * two rankings: plain variance, and variance after removing barely-expressed genes (mean log2 < 3)
Outputs: results/gene_selection/{retention.csv, cv_results_per_fold.csv, cv_summary.csv, report.json}
         figures/gene_selection/fig_cv_by_gene_count.png
Run: python scripts/06_check_gene_count.py   (~3 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score
from sklearn.preprocessing import label_binarize
from scipy.stats import f_oneway

SEED, SIZES = C.SEED, [250, 500, 1000, 2000, 5000]
RES = C.out_dir(C.RESULTS, "gene_selection"); FIG = C.out_dir(C.FIGURES, "gene_selection")
CLASSES = ["LumA", "LumB", "Her2", "Basal"]
PAM50 = """ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2
ESR1 EXO1 FGFR4 FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11
MYBL2 MYC NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T""".split()
MARKERS = ["KRT14", "ESR1", "FOXA1"]          # KRT5 is not in the shared list
LOW = 3.0                                      # "barely expressed": mean log2(RSEM+1) < 3 (~7 reads)

def load(n):
    c = pd.read_csv(C.ALIGNED[n], nrows=0).columns
    return pd.read_csv(C.ALIGNED[n], index_col=0, dtype={x: "float32" for x in c[1:]})
T, MB, MO = load("TCGA"), load("METABRIC"), load("Mouse")
y_all = pd.read_csv(C.TCGA_LABELS, index_col=0)["pam50"].loc[T.index]
genes = T.columns
pam_in = [g for g in PAM50 if g in genes]

# ---- fixed TCGA test hold-out (never used below)
split = pd.read_csv(C.TCGA_SPLIT, index_col="sample_id")["split"].reindex(T.index)
# same call as step 04, so the training tumours come in the same (shuffled) order -> same CV folds
dev_idx, test_idx = train_test_split(T.index, test_size=.15, stratify=y_all, random_state=SEED)
assert set(dev_idx) == set(T.index[split == "train"]), "split differs from data/processed/tcga_split.csv"
X, y = T.loc[dev_idx], y_all.loc[dev_idx]

def rankings(Xtr):
    """gene orderings computed on training data only"""
    var = Xtr.var().sort_values(ascending=False)
    mean = Xtr.mean()
    filt = var[mean[var.index] >= LOW]          # same, but barely-expressed genes removed first
    return {"variance": list(var.index), "variance, low-expressed removed": list(filt.index)}

# ---- 1. what the ranking keeps (on the whole dev set)
R = rankings(X)
mean_dev = X.mean()
Fstat = pd.Series(f_oneway(*[X[y == c].values for c in CLASSES]).statistic, index=genes).fillna(0)
top_F = set(Fstat.sort_values(ascending=False).index[:500])     # 500 most subtype-separating genes
report = {"n_dev": len(dev_idx), "n_test_held_out": len(test_idx), "pam50_in_shared_list": len(pam_in),
          "pam50_missing_from_shared_list": [g for g in PAM50 if g not in genes]}
rows = []
for name, order in R.items():
    for n in SIZES + [len(order)]:
        keep = set(order[:n])
        rows.append({"ranking": name, "n_genes": n,
                     "PAM50 kept (of %d)" % len(pam_in): sum(g in keep for g in pam_in),
                     "markers kept": ",".join(g for g in MARKERS if g in keep),
                     "top-500 subtype genes kept (%)": round(100 * len(keep & top_F) / 500, 1),
                     "barely expressed genes": int((mean_dev[list(keep)] < LOW).sum())})
retention = pd.DataFrame(rows); retention.to_csv(RES / "retention.csv", index=False)
v_top2000 = R["variance"][:2000]
report["pam50_dropped_at_2000"] = [g for g in pam_in if g not in set(v_top2000)]
report["top30_variance_genes"] = R["variance"][:30]
report["barely_expressed_in_top2000_examples"] = [g for g in v_top2000 if mean_dev[g] < LOW][:25]

# ---- 2. cross-validated classification on TCGA dev set
def zfit(Xtr, Xva):
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    return (Xtr - mu) / sd, (Xva - mu) / sd
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
res, sel_sets = [], {n: [] for n in SIZES}
for k, (tr, va) in enumerate(cv.split(X, y)):
    Xtr, Xva, ytr, yva = X.iloc[tr], X.iloc[va], y.iloc[tr], y.iloc[va]
    Rk = rankings(Xtr)
    for n in SIZES: sel_sets[n].append(set(Rk["variance"][:n]))
    for name, order in Rk.items():
        for n in SIZES + ["all"]:
            g = genes if n == "all" else order[:n]
            if name != "variance" and n == "all": continue
            a, b = zfit(Xtr[g], Xva[g])
            clf = LogisticRegression(C=0.05, max_iter=3000).fit(a.values, ytr)
            p = clf.predict(b.values); pr = clf.predict_proba(b.values)
            Y = label_binarize(yva, classes=clf.classes_)
            res.append({"fold": k, "ranking": "all genes" if n == "all" else name,
                        "n_genes": len(g), "macro_F1": f1_score(yva, p, average="macro"),
                        "macro_auPR": average_precision_score(Y, pr, average="macro"),
                        "F1_Her2": f1_score(yva, p, labels=["Her2"], average="macro"),
                        "F1_LumB": f1_score(yva, p, labels=["LumB"], average="macro")})
    print("fold", k, "done", flush=True)
cvres = pd.DataFrame(res); cvres.to_csv(RES / "cv_results_per_fold.csv", index=False)
summary = cvres.groupby(["ranking", "n_genes"]).agg(["mean", "std"]).drop(columns="fold").round(3)
summary.to_csv(RES / "cv_summary.csv")

# selection stability: how similar is the top-N list across the 5 training folds?
jac = {n: np.mean([len(a & b) / len(a | b) for i, a in enumerate(s) for b in s[i + 1:]]) for n, s in sel_sets.items()}
report["selection_stability_jaccard"] = {str(k): round(v, 3) for k, v in jac.items()}

# ---- 3. descriptive (unlabelled) check: do the top-2000 TCGA genes also vary in the other datasets?
def var_rank_pct(D, gl): return (D.var().rank(pct=True)[gl]).median()
report["median_variance_percentile_of_top2000_in"] = {
    "METABRIC": round(float(var_rank_pct(MB, v_top2000)), 3), "Mouse": round(float(var_rank_pct(MO, v_top2000)), 3)}
report["share_of_top2000_in_bottom_quarter_of_mouse_variance"] = round(float((MO.var().rank(pct=True)[v_top2000] < .25).mean()), 3)
json.dump(report, open(RES / "report.json", "w"), indent=1)

# ---- figure: macro-F1 vs number of genes
PAL = {"variance": "#2a78d6", "variance, low-expressed removed": "#eb6834"}
SURF, INK2 = "#fcfcfb", "#52514e"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "font.size": 10})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, metric, title in [(axs[0], "macro_F1", "Macro-F1 (all four subtypes)"), (axs[1], "F1_LumB", "F1 for LumB (hardest to tell apart from LumA)")]:
    for name, col in PAL.items():
        s = cvres[cvres.ranking == name].groupby("n_genes")[metric]
        m, sd = s.mean(), s.std()
        ax.plot(m.index, m.values, "-o", color=col, lw=2, ms=6, label=f"Top-N by {name}")
        ax.fill_between(m.index, m - sd, m + sd, color=col, alpha=.12, lw=0)
    a = cvres[cvres.ranking == "all genes"][metric]
    ax.errorbar([len(genes)], [a.mean()], yerr=[a.std()], fmt="s", color="#0b0b0b", ms=7, capsize=3, label="All 10,352 genes")
    ax.set_xscale("log"); ax.set_xticks(SIZES + [len(genes)], [str(n) for n in SIZES] + ["10,352"])
    ax.set_xlabel("number of genes kept (log scale)"); ax.set_title(title, loc="left", fontsize=11)
axs[0].set_ylabel("score on validation folds (mean ± 1 sd, 5 folds)")
axs[1].legend(loc="lower right", fontsize=8.5)
fig.suptitle("TCGA cross-validation: how many genes does a simple classifier need?", x=.01, ha="left", fontsize=12.5, weight="bold")
fig.tight_layout(); fig.savefig(FIG / "fig_cv_by_gene_count.png", dpi=200)
print("done")
