"""
Step 07 - exploratory figures (PCA + marker genes), for all 10,352 genes or the 2,011 selected genes.
  --genes all       -> figures/exploratory_all_genes/        results/exploratory/pca_coordinates_all_genes.csv
  --genes selected  -> figures/exploratory_selected_genes/   results/exploratory/pca_coordinates_selected_genes.csv
Figures
  fig1_pca_before_after_zscore  human + mouse PCA, before vs after z-scoring each gene within each dataset
  fig2_pca_by_subtype           same PCA (after z-scoring), human coloured by PAM50, mouse overlaid
  fig3_mouse_pca_technical      mouse-only PCA coloured by chip, strain, lab, tumour/normal
  fig4_mouse_pca_by_model       mouse-only PCA, one small panel per mouse model
  fig5_marker_heatmap           KRT5 / KRT14 / ESR1 / FOXA1 by human subtype and mouse model (same for both
                                gene sets; KRT5 is not a one-to-one ortholog, so it is read from the raw files)
Inputs: data/processed/{tcga,metabric,mouse}_aligned.csv (log values, same genes and order), labels,
        mouse_samples.csv, selected_genes.csv; tcga_expr / metabric_expr / mouse_expr for KRT5 only.
Note: z-scoring here uses all samples of each dataset (mouse: all 110), for visualisation.
Run: python scripts/07_exploratory_plots.py --genes all      (~3 min; then again with --genes selected)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA

import argparse
ARGS = argparse.ArgumentParser(); ARGS.add_argument("--genes", choices=["all", "selected"], default="all")
GENESET = ARGS.parse_args().genes
OUT = C.out_dir(C.FIGURES, f"exploratory_{GENESET}_genes"); RES = C.out_dir(C.RESULTS, "exploratory")
# ---- colours (validated categorical palette; fixed order, never cycled)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GRAY, INK, INK2, SURF = "#b9b8b2", "#0b0b0b", "#52514e", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#2a78d6", "#f0efec", "#e34948"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False})

# ---- load
def load(name):
    cols = pd.read_csv(C.ALIGNED[name], nrows=0).columns
    return pd.read_csv(C.ALIGNED[name], index_col=0, dtype={c: "float32" for c in cols[1:]})
data = {"TCGA": load("TCGA"), "METABRIC": load("METABRIC"), "Mouse": load("Mouse")}
genes = list(data["TCGA"].columns)
assert all(list(d.columns) == genes for d in data.values()), "gene order differs between datasets"
if GENESET == "selected":
    genes = pd.read_csv(C.SELECTED_GENES)["gene"].tolist()          # 2,011 selected genes
    data = {n: d[genes] for n, d in data.items()}
print("genes used:", len(genes))

labels = pd.concat([pd.read_csv(C.TCGA_LABELS, index_col=0)["pam50"],
                    pd.read_csv(C.METABRIC_LABELS, index_col=0)["pam50"]])
mouse_info = pd.read_csv(C.MOUSE_SAMPLES, index_col=0).loc[data["Mouse"].index]

def zscore(df):
    sd = df.std(ddof=0)
    flat = sd == 0
    z = (df - df.mean()) / sd.where(~flat, 1)
    z.loc[:, flat] = 0.0                       # genes with no variation in this dataset -> 0
    return z, int(flat.sum())

raw = pd.concat(data.values())
zs = {}
for n, d in data.items():
    zs[n], nflat = zscore(d)
    print(f"{n}: {d.shape[0]} samples; genes with zero variance (set to 0): {nflat}")
Z = pd.concat(zs.values())
source = pd.Series(np.concatenate([[n] * len(d) for n, d in data.items()]), index=Z.index)

def pca(X, k=10):
    p = PCA(n_components=k, svd_solver="randomized", random_state=0)
    return p.fit_transform(X.values), p.explained_variance_ratio_

def axes_labels(ax, var):
    ax.set_xlabel(f"PC1 ({var[0]:.0%} of variation)"); ax.set_ylabel(f"PC2 ({var[1]:.0%} of variation)")

def dot(ax, xy, mask, color, label, size=10, z=2, ring=False):
    ax.scatter(xy[mask, 0], xy[mask, 1], s=size, c=color, label=label, alpha=.75 if not ring else 1,
               linewidths=.8 if ring else 0, edgecolors=SURF if ring else "none", zorder=z)

# ---- Figure 1: before vs after z-scoring, coloured by dataset
xy_raw, var_raw = pca(raw)
xy, var = pca(Z)
pd.DataFrame(xy, index=Z.index, columns=[f"PC{i+1}" for i in range(xy.shape[1])]).assign(dataset=source.values)\
  .to_csv(RES / f"pca_coordinates_{GENESET}_genes.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (pts, v, title) in zip(axs, [(xy_raw, var_raw, "Before z-scoring (log values as given)"),
                                    (xy, var, "After z-scoring each gene within each dataset")]):
    for (n, col, sz, ring) in [("TCGA", PAL[0], 8, False), ("METABRIC", PAL[1], 8, False), ("Mouse", PAL[2], 26, True)]:
        dot(ax, pts, (source == n).values, col, f"{n} (n={(source == n).sum()})", sz, 3 if ring else 2, ring)
    axes_labels(ax, v); ax.set_title(title, loc="left", fontsize=11)
axs[1].legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=1.6)
fig.suptitle("Human and mouse samples in one PCA: each dot is one tumour sample", x=.01, ha="left", fontsize=12.5, weight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_pca_before_after_zscore.png", dpi=200); plt.close(fig)

# ---- Figure 2: after z-scoring, humans by PAM50 subtype, mouse in gray-outlined black
SUB = [("LumA", PAL[0]), ("LumB", PAL[1]), ("Her2", PAL[2]), ("Basal", PAL[3])]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
for ax, ds in zip(axs, ["TCGA", "METABRIC"]):
    others = (source != ds).values & (source != "Mouse").values
    ax.scatter(xy[others, 0], xy[others, 1], s=6, c="#e4e3de", linewidths=0, zorder=1)
    for s, col in SUB:
        m = (source == ds).values & (labels.reindex(Z.index) == s).values
        dot(ax, xy, m, col, s, 9)
    m = (source == "Mouse").values
    ax.scatter(xy[m, 0], xy[m, 1], s=22, facecolors="none", edgecolors=INK, linewidths=.9, label="Mouse", zorder=4)
    counts = ", ".join(f"{s} {((source == ds) & (labels.reindex(Z.index) == s)).sum()}" for s, _ in SUB)
    axes_labels(ax, var); ax.set_title(f"{ds} coloured by subtype\n({counts})", loc="left", fontsize=10.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, markerscale=1.8, bbox_to_anchor=(.5, 0))
fig.suptitle("Do human subtypes separate, and where do mouse tumours fall?", x=.01, ha="left", fontsize=12.5, weight="bold")
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(f"{OUT}/fig2_pca_by_subtype.png", dpi=200); plt.close(fig)

# ---- Figure 3: mouse-only PCA, technical factors
mxy, mvar = pca(zs["Mouse"])
lab = mouse_info["lab"].replace({"Churchhill": "Churchill"})
top = lab.value_counts().index[:3]
factors = [("Chip type", mouse_info["platform"]),
           ("Mouse strain", mouse_info["strain"]),
           ("Lab (top 3)", lab.where(lab.isin(top), "Other labs")),
           ("Tumour or normal", mouse_info["tumor_or_normal"])]
fig, axs = plt.subplots(2, 2, figsize=(10, 8.4), sharex=True, sharey=True)
for ax, (title, f) in zip(axs.flat, factors):
    order = [v for v in f.value_counts().index if v != "Other labs"] + (["Other labs"] if "Other labs" in set(f) else [])
    for i, v in enumerate(order):
        col = GRAY if v == "Other labs" else PAL[i]
        dot(ax, mxy, (f == v).values, col, f"{v} (n={(f == v).sum()})", 26, ring=True)
    axes_labels(ax, mvar); ax.set_title(title, loc="left", fontsize=11); ax.legend(fontsize=8.5, loc="best")
fig.suptitle("Mouse samples only: do dots group by how they were measured?", x=.01, ha="left", fontsize=12.5, weight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_mouse_pca_technical.png", dpi=200); plt.close(fig)

# ---- Figure 4: mouse-only PCA, one panel per model (highlight vs the rest)
models = mouse_info["model"].value_counts()
nc = 5; nr = int(np.ceil(len(models) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(13, 2.7 * nr), sharex=True, sharey=True)
for ax, (mname, n) in zip(axs.flat, models.items()):
    m = (mouse_info["model"] == mname).values
    ax.scatter(mxy[~m, 0], mxy[~m, 1], s=8, c="#e4e3de", linewidths=0)
    ax.scatter(mxy[m, 0], mxy[m, 1], s=30, c=PAL[0], edgecolors=SURF, linewidths=.8, zorder=3)
    ax.set_title(f"{mname} (n={n})", loc="left", fontsize=9.5); ax.tick_params(labelsize=7)
for ax in list(axs.flat)[len(models):]: ax.axis("off")
fig.supxlabel(f"PC1 ({mvar[0]:.0%})", color=INK2); fig.supylabel(f"PC2 ({mvar[1]:.0%})", color=INK2)
fig.suptitle("Mouse samples only: where each mouse model sits (blue) among all mouse samples (gray)",
             x=.01, ha="left", fontsize=12.5, weight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_mouse_pca_by_model.png", dpi=200); plt.close(fig)

# ---- Figure 5: marker genes. KRT5 is not in the shared list, so fetch it from the full files.
def z1(s): return (s - s.mean()) / s.std(ddof=0)
def one_gene(path, gene):
    first = pd.read_csv(path, nrows=0).columns[0]
    return pd.read_csv(path, index_col=0, usecols=[first, gene])[gene]
krt5 = pd.concat([
    z1(np.log2(one_gene(C.TCGA_EXPR, "KRT5") + 1)),   # TCGA raw counts -> log2(x+1), as Sally did
    z1(one_gene(C.METABRIC_EXPR, "KRT5")),             # already log scale
    z1(one_gene(C.MOUSE_EXPR, "KRT5")),                # already log2 ratio
]).reindex(Z.index)
M = pd.DataFrame({"KRT5": krt5, "KRT14": Z["KRT14"], "ESR1": Z["ESR1"], "FOXA1": Z["FOXA1"]})
assert M.notna().all().all(), "missing marker values"

hum = M[source != "Mouse"].assign(g=(source[source != "Mouse"] + " " + labels.reindex(Z.index)[source != "Mouse"]))
hrows = [f"{d} {s}" for d in ["TCGA", "METABRIC"] for s in ["Basal", "Her2", "LumB", "LumA"]]
H = hum.groupby("g")[M.columns].mean().loc[hrows]
mm = M[source == "Mouse"].assign(g=mouse_info["model"])
MM = mm.groupby("g")[M.columns].mean()
normals = [m for m in MM.index if "Normal" in m]
score = (MM[["KRT5", "KRT14"]].mean(1) - MM[["ESR1", "FOXA1"]].mean(1)).drop(normals)
MM = MM.loc[list(score.sort_values(ascending=False).index) + normals]   # basal-like first, normals last
counts = mouse_info["model"].value_counts()

lim = 1.5
fig, axs = plt.subplots(1, 2, figsize=(12, 7.4), gridspec_kw={"wspace": .75})
for ax, T, rowlab, title in [(axs[0], H, [f"{r} (n={(hum.g == r).sum()})" for r in H.index], "Human tumours by subtype"),
                             (axs[1], MM, [f"{r} (n={counts[r]})" for r in MM.index], "Mouse samples by model (normal tissue last)")]:
    im = ax.imshow(T.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(T.shape[1]), T.columns); ax.xaxis.tick_top()
    ax.set_yticks(range(T.shape[0]), rowlab, fontsize=8.5)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            ax.text(j, i, f"{T.values[i, j]:+.1f}", ha="center", va="center", fontsize=7.5, color="white" if abs(T.values[i, j]) > 1.0 else INK)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.set_title(title, loc="left", fontsize=11, pad=22)
cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=.035, pad=.04, shrink=.5)
cb.set_label("average z-score (red = higher than that dataset's average, blue = lower)", color=INK2); cb.outline.set_visible(False)
fig.suptitle("Marker genes: KRT5/KRT14 mark basal-like tumours, ESR1/FOXA1 mark luminal tumours",
             x=.01, ha="left", fontsize=12.5, weight="bold")
fig.savefig(f"{OUT}/fig5_marker_heatmap.png", dpi=200, bbox_inches="tight"); plt.close(fig)
pd.concat([H, MM]).round(3).to_csv(RES / "marker_means.csv")

print(f"joint PCA after z-scoring: PC1 {var[0]:.1%}, PC2 {var[1]:.1%} | before: PC1 {var_raw[0]:.1%}, PC2 {var_raw[1]:.1%}")
print(f"mouse-only PCA: PC1 {mvar[0]:.1%}, PC2 {mvar[1]:.1%}")
print(f"wrote {OUT} and {RES}")
