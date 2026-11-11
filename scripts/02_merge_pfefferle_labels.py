"""
Step 02 - attach the paper's own labels to the mouse sample table.
Input : data/processed/mouse_samples.csv (step 01), references/pfefferle2013_tableS1.xlsx (Table S1)
Output: data/processed/mouse_samples.csv overwritten with: sample_id, title, platform, tumor_or_normal,
        model_from_title, model, paper_expr_class (Pfefferle's murine class; used only for comparison,
        never for training), strain, lab. All 110 samples match Table S1 by GEO accession.
Run: python scripts/02_merge_pfefferle_labels.py   (needs openpyxl)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import pandas as pd

S = pd.read_csv(C.MOUSE_SAMPLES)
if "model" in S.columns:                       # already merged once -> start from the base columns
    S = S[["sample_id", "title", "platform", "tumor_or_normal", "model_from_title"]]
else:
    S = S.rename(columns={"model_draft": "model_from_title"})

T = pd.read_excel(C.PFEFFERLE_S1)
T.columns = [c.strip() for c in T.columns]
T = T.rename(columns={
    "GEO Number": "sample_id",
    "Model": "model",
    "Expression Class Name": "paper_expr_class",   # paper's published class: sanity check only, never for tuning
    "Strain": "strain",
    "Investigator": "lab",
})[["sample_id", "model", "paper_expr_class", "strain", "lab"]]
T["model"] = T["model"].str.strip()

M = S.merge(T, on="sample_id", how="left", validate="one_to_one")
assert M["model"].notna().all(), "some samples not found in Table S1"
M["paper_expr_class"] = M["paper_expr_class"].fillna("unassigned")
M.to_csv(C.MOUSE_SAMPLES, index=False)
print(M.groupby(["model", "tumor_or_normal"]).size().to_string())
