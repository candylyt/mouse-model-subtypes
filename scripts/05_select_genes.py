"""
Step 05 - the 2,011 model genes (main setting agreed with Sally).
  1. use the TCGA TRAINING tumours only (data/processed/tcga_split.csv, 803 tumours)
  2. drop barely-expressed genes: mean log2(RSEM+1) < 3 on those tumours (~fewer than 7 reads)
  3. keep the 2,000 most variable of the rest
  4. add any PAM50 genes (present in the 10,352 shared list) not already in -> 11 added, 2,011 total
Output: data/processed/selected_genes.csv (same order as shared_genes.csv, so columns line up across
        datasets; columns record why each gene is in, its variance rank and mean expression)
Run: python scripts/05_select_genes.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import pandas as pd
LOW, TOP = 3.0, 2000
PAM50 = """ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2
ESR1 EXO1 FGFR4 FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11
MYBL2 MYC NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T""".split()

cols = pd.read_csv(C.ALIGNED["TCGA"], nrows=0).columns
T = pd.read_csv(C.ALIGNED["TCGA"], index_col=0, dtype={c: "float32" for c in cols[1:]})
split = pd.read_csv(C.TCGA_SPLIT, index_col="sample_id")["split"]
dev = T.loc[split[split == "train"].index]
mean, var = dev.mean(), dev.var()

expressed = var[mean >= LOW].sort_values(ascending=False)
top = list(expressed.index[:TOP])
pam = [g for g in PAM50 if g in T.columns]
forced = [g for g in pam if g not in set(top)]

shared = pd.read_csv(C.SHARED_GENES)
sel = shared[shared.gene.isin(set(top) | set(forced))].copy()          # keep shared_genes.csv order
sel["reason"] = sel.gene.map(lambda g: "top-variance" if g in set(top) else "forced PAM50")
sel["variance_rank"] = sel.gene.map(var.rank(ascending=False).astype(int))
sel["tcga_mean_log2"] = sel.gene.map(mean).round(2)
sel["tcga_variance"] = sel.gene.map(var).round(3)
sel["is_PAM50"] = sel.gene.isin(PAM50)
sel.to_csv(C.SELECTED_GENES, index=False)

print(f"genes removed as barely expressed: {(mean < LOW).sum()} of {len(mean)}")
print(f"top-variance genes: {len(top)} | PAM50 already in: {len(pam) - len(forced)} | forced in: {len(forced)} -> {forced}")
print(f"forced PAM50 that are barely expressed: {[g for g in forced if mean[g] < LOW]}")
print(f"total selected: {len(sel)}")
