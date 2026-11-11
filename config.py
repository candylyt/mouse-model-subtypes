"""
Central paths for the project. Every script imports this module, so moving the data only means
changing DATA_DIR (or setting the environment variable MMS_DATA_DIR) - no script needs editing.

Layout
  data/raw/          inputs downloaded from public sources (not in git; see data/README.md)
  data/processed/    files produced by the pipeline (not in git; mirrored on Google Drive)
  references/        Pfefferle et al. 2013 tables used for labels and comparison (in git)
  results/           small result tables (in git); results/models/ holds Sally's model outputs
  figures/           figures used in the report (in git)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MMS_DATA_DIR", ROOT / "data"))
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"
REFERENCES = ROOT / "references"
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
FIGURES = ROOT / "figures"

# ---- raw inputs
GEO_SOFT = RAW / "GSE42640_family.soft.gz"              # mouse arrays, GEO GSE42640 (Pfefferle et al. 2013)
ORTHOLOGS = RAW / "human_mouse_orthologs.tsv"           # Ensembl BioMart human-mouse orthologs
TCGA_EXPR = RAW / "tcga_expr.csv"                       # TCGA BRCA RSEM (Sally)        - only KRT5 is read
METABRIC_EXPR = RAW / "metabric_expr.csv"               # METABRIC log expression (Sally) - only KRT5 is read
TCGA_LABELS = RAW / "tcga_labels.csv"                   # PAM50 labels
METABRIC_LABELS = RAW / "metabric_labels.csv"
PFEFFERLE_S1 = REFERENCES / "pfefferle2013_tableS1.xlsx"

# ---- processed (made by the pipeline)
MOUSE_EXPR = PROCESSED / "mouse_expr.csv"               # 110 samples x mouse genes (log2 ratios)
MOUSE_SAMPLES = PROCESSED / "mouse_samples.csv"         # sample table with model / chip / labels
SHARED_GENES = PROCESSED / "shared_genes.csv"           # 10,352 one-to-one orthologs in all 3 datasets
TCGA_SPLIT = PROCESSED / "tcga_split.csv"               # 803 train / 142 test
SELECTED_GENES = PROCESSED / "selected_genes.csv"       # 2,011 model genes
ALIGNED = {d: PROCESSED / f"{d.lower()}_aligned.csv" for d in ("TCGA", "METABRIC", "Mouse")}  # log values (Sally)
RANKED = {d: PROCESSED / f"{d.lower()}_rank.csv" for d in ("TCGA", "METABRIC", "Mouse")}      # rank-normalised (Sally)

# ---- model outputs from Sally's scripts (small, kept in git)
PRED_BASELINES = MODELS / "mouse_predictions_baselines.csv"
EMBEDDINGS = {"MLP embedding (no adversary)": MODELS / "embedding_mlp.csv",
              "DANN embedding": MODELS / "embedding_dann_mouse.csv"}

SEED = 0


def out_dir(*parts):
    """results/... or figures/... folder, created if missing"""
    p = Path(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
