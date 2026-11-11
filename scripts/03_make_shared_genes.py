"""
Step 03 - genes shared by TCGA, METABRIC and mouse via strict one-to-one human-mouse orthologs.
Inputs: data/raw/tcga_expr.csv, data/raw/metabric_expr.csv (column names only), data/processed/mouse_expr.csv,
        data/raw/human_mouse_orthologs.tsv (Ensembl BioMart: human genes with mouse orthologs; columns
        Gene stable ID, Mouse gene stable ID, Mouse gene name, Mouse homology type, %id, Gene name)
Rules : keep ortholog_one2one pairs with both names; drop names that appear twice; mouse gene must be
        measured in all 110 mouse samples; names matched case-insensitively.
Output: data/processed/shared_genes.csv (10,352 genes) with the exact column name in each dataset
        (tcga_col, metabric_col, mouse_col) and both Ensembl IDs.
Run: python scripts/03_make_shared_genes.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import pandas as pd

cols = lambda f: list(pd.read_csv(f, nrows=0).columns[1:])
tcga, meta = cols(C.TCGA_EXPR), cols(C.METABRIC_EXPR)

mouse = pd.read_csv(C.MOUSE_EXPR, index_col=0)
mouse_cols = list(mouse.columns[mouse.notna().all()])      # genes measured on all 110 mouse samples

def by_upper(names):                                       # upper-case name -> original column name
    d = {}
    for n in names:
        d.setdefault(n.upper(), n)
    return d
T, M, X = by_upper(tcga), by_upper(meta), by_upper(mouse_cols)

o = pd.read_csv(C.ORTHOLOGS, sep="\t")
o.columns = ["human_id", "mouse_id", "mouse_name", "homology", "pct_id", "human_name"]
one = o[o.homology == "ortholog_one2one"].dropna(subset=["mouse_name", "human_name"]).copy()
one["h"], one["m"] = one.human_name.str.upper(), one.mouse_name.str.upper()
n0 = len(one)
one = one[~one.h.duplicated(keep=False) & ~one.m.duplicated(keep=False)]   # drop ambiguous names
n1 = len(one)

one = one[one.m.isin(X) & one.h.isin(T) & one.h.isin(M)]
out = pd.DataFrame({
    "gene": one.h.values,
    "tcga_col": one.h.map(T).values,
    "metabric_col": one.h.map(M).values,
    "mouse_col": one.m.map(X).values,
    "human_ensembl": one.human_id.values,
    "mouse_ensembl": one.mouse_id.values,
}).sort_values("gene")
out.to_csv(C.SHARED_GENES, index=False)

print(f"one-to-one pairs with names: {n0}; after dropping ambiguous names: {n1}")
print(f"shared by TCGA + METABRIC + mouse: {len(out)}  -> shared_genes.csv")
