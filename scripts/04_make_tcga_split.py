"""
Step 04 - the fixed TCGA train/test split used by every later step (agreed with Sally).
Stratified by PAM50, 15% test, seed 0, on the sample order of data/processed/tcga_aligned.csv.
Output: data/processed/tcga_split.csv  (sample_id, split = train/test, pam50) -> 803 train / 142 test
Needs : tcga_aligned.csv from Sally's preprocessing (only its sample IDs are read) and tcga_labels.csv.
Run: python scripts/04_make_tcga_split.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import pandas as pd
from sklearn.model_selection import train_test_split

ids = pd.read_csv(C.ALIGNED["TCGA"], usecols=[0]).iloc[:, 0]
y = pd.read_csv(C.TCGA_LABELS, index_col=0)["pam50"].loc[ids]
train, test = train_test_split(ids, test_size=0.15, stratify=y, random_state=C.SEED)
split = pd.Series("train", index=ids.values); split[list(test)] = "test"
out = pd.DataFrame({"sample_id": ids.values, "split": split.values, "pam50": y.values})
out.to_csv(C.TCGA_SPLIT, index=False)
print(pd.crosstab(out.split, out.pam50))
