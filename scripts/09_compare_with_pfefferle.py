"""
Step 09 - predicted human subtype per mouse model (baseline models) vs Pfefferle et al. 2013.
Inputs : results/models/mouse_predictions_baselines.csv (Sally's Centroid + LogReg predictions on all 110
         mouse samples), data/processed/mouse_samples.csv
         --predictions <file> compares another prediction file with the same columns (e.g. DANN).
Outputs: results/pfefferle_comparison/{table_per_model, table_normals, table_by_chip,
         table_vs_pfefferle_class}.csv and figures/pfefferle_comparison/fig_predicted_subtypes_per_model.png
Pfefferle look-ups below are checked against the paper's Table 2 (class -> human counterpart, GSA,
P<0.05 & FDR<0.1) and Table 1B (intramodel variation); screenshots in references/pfefferle2013_table2.png / pfefferle2013_table1.png.
Run: python scripts/09_compare_with_pfefferle.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SUB = ["Basal", "Her2", "LumB", "LumA"]
COL = {"LumA": "#2a78d6", "LumB": "#eb6834", "Her2": "#1baf7a", "Basal": "#eda100"}   # same as Step 3
# Pfefferle Table 2: murine class -> predicted human counterpart ("Basal-like and Luminal B" for Myc)
CLASS_TO_HUMAN = {"Erbb2-likeEx": "Her2", "MycEx": "Basal or LumB", "NeuEx": "LumA", "C3TagEx": "Basal",
                  "Normal-likeEx": "Normal-like", "Class14Ex": "Normal-like", "Claudin-lowEx": "Claudin-low"}
# Pfefferle Table 1B: intramodel variation (names mapped to ours; p53+/-, IR = "Trp53+/-, irradiated")
HOMOGENEITY = {"C3 Tag": "homogeneous", "MMTV Neu": "homogeneous", "MMTV Myc": "homogeneous",
               "STAT1-/-": "homogeneous", "Wap Myc": "homogeneous", "MMTV PyMT": "homogeneous",
               "MMTV Wnt1": "semi-homogeneous", "PIK3CA": "semi-homogeneous", "MMTV FGF3": "semi-homogeneous",
               "MMTV HRAS": "semi-homogeneous", "p53-/-": "heterogeneous", "Rb": "heterogeneous",
               "p18-/-": "heterogeneous", "MMTV Aib1": "heterogeneous", "p53+/-, IR": "heterogeneous"}

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--predictions", default=str(C.PRED_BASELINES))
RES = C.out_dir(C.RESULTS, "pfefferle_comparison"); FIG = C.out_dir(C.FIGURES, "pfefferle_comparison")
P = pd.read_csv(ap.parse_args().predictions, index_col=0)
S = pd.read_csv(C.MOUSE_SAMPLES, index_col=0)
P["platform"] = S.loc[P.index, "platform"].values
T, N = P[P.tumor_or_normal == "tumor"], P[P.tumor_or_normal == "normal"]

# ---- 1. per-model table
rows = []
for model, g in T.groupby("model"):
    r = {"model": model, "n": g.index.nunique(), "Pfefferle homogeneity": HOMOGENEITY.get(model, "?"),
         "chips": ", ".join(sorted(S.loc[g.index.unique(), "platform"].unique()))}
    for meth in ["Centroid", "LogReg"]:
        x = g[g.method == meth]; vc = x.pred.value_counts()
        r[f"{meth}: counts"] = " / ".join(f"{s} {vc.get(s, 0)}" for s in SUB if vc.get(s, 0))
        r[f"{meth}: majority"] = vc.index[0] if (vc == vc.iloc[0]).sum() == 1 else "tie"
        r[f"{meth}: % in majority"] = round(100 * vc.iloc[0] / len(x))
        r[f"{meth}: mean confidence"] = round(x.confidence.mean(), 2)
    c, l = g[g.method == "Centroid"].pred, g[g.method == "LogReg"].pred.reindex(g[g.method == "Centroid"].index)
    r["methods agree (%)"] = round(100 * (c == l).mean())
    pc = g[g.method == "Centroid"].paper_expr_class.map(CLASS_TO_HUMAN).fillna("no counterpart").value_counts()
    r["Pfefferle (via each tumour's class)"] = " / ".join(f"{k} {v}" for k, v in pc.items())
    rows.append(r)
per_model = pd.DataFrame(rows).sort_values("n", ascending=False)
per_model.to_csv(RES / "table_per_model.csv", index=False)

# ---- 2. normals (negative control) and chip
nt = N.pivot_table(index=N.index, columns="method", values=["pred", "confidence"], aggfunc="first")
nt.columns = [f"{m} {v}" for v, m in nt.columns]
nt.join(S[["model", "platform"]]).to_csv(RES / "table_normals.csv")
pd.concat({m: pd.crosstab(T[T.method == m].platform, T[T.method == m].pred).reindex(columns=SUB, fill_value=0)
           for m in ["Centroid", "LogReg"]}, axis=1).to_csv(RES / "table_by_chip.csv")

# ---- 3. sample-level agreement with Pfefferle's class -> human counterpart
T2 = T.copy(); T2["Pfefferle counterpart"] = T2.paper_expr_class.map(CLASS_TO_HUMAN).fillna("none")
def agrees(row):
    c = row["Pfefferle counterpart"]
    if c in ("none", "Normal-like", "Claudin-low"): return np.nan     # not one of our 4 subtypes
    return row.pred in c.split(" or ")
T2["agrees"] = T2.apply(agrees, axis=1)
vs = T2.groupby(["paper_expr_class", "Pfefferle counterpart", "method"]).agg(
    n=("pred", "size"), predicted=("pred", lambda s: " / ".join(f"{k} {v}" for k, v in s.value_counts().items())),
    agree_pct=("agrees", lambda s: round(100 * s.mean()) if s.notna().any() else np.nan)).reset_index()
vs.to_csv(RES / "table_vs_pfefferle_class.csv", index=False)

# ---- figure: share of each predicted subtype per model, both methods
order = per_model.model.tolist()[::-1]
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 10,
                     "axes.edgecolor": "#b9b8b2", "xtick.color": "#52514e", "ytick.color": "#0b0b0b"})
fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.6), sharey=True)
for ax, meth in zip(axs, ["Centroid", "LogReg"]):
    x = T[T.method == meth]; ct = pd.crosstab(x.model, x.pred).reindex(index=order, columns=SUB, fill_value=0)
    share = ct.div(ct.sum(1), axis=0); left = np.zeros(len(order))
    for s in SUB:
        ax.barh(order, share[s], left=left, color=COL[s], edgecolor="#fcfcfb", linewidth=2, height=.72, label=s)
        for i, (v, n) in enumerate(zip(share[s], ct[s])):
            if n: ax.text(left[i] + v / 2, i, str(n), ha="center", va="center", fontsize=8,
                          color="#0b0b0b" if s in ("Her2", "Basal") else "white")
        left += share[s].values
    ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"])
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{meth}: {x.pred.value_counts().get('LumA', 0)} of {len(x)} tumours called LumA", loc="left", fontsize=11)
axs[0].set_yticks(range(len(order)), [f"{m} (n={per_model.set_index('model').n[m]}, {HOMOGENEITY[m]})" for m in order], fontsize=9)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.6, 0))
fig.suptitle("Baseline predictions per mouse model (tumours only; numbers = tumours; bracket = Pfefferle homogeneity)",
             x=.01, ha="left", fontsize=12, weight="bold")
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(FIG / "fig_predicted_subtypes_per_model.png", dpi=200)

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
print(per_model.to_string(index=False)); print(); print(vs.to_string(index=False))
for m in ["Centroid", "LogReg"]:
    a = T2[T2.method == m].agrees.dropna(); print(f"\n{m}: agrees with Pfefferle counterpart in {int(a.sum())}/{len(a)} comparable tumours")
