# Sally's scripts (to add)

Put the scripts that produce these files here, with the same style of header comment as `scripts/01_*.py`:

| Output | Goes to | Used by |
|---|---|---|
| `tcga_expr.csv`, `metabric_expr.csv`, `tcga_labels.csv`, `metabric_labels.csv` (download + PAM50 labels) | `data/raw/` | steps 03, 04, 07 |
| `tcga_aligned.csv`, `metabric_aligned.csv`, `mouse_aligned.csv` (10,352 shared genes, same order, log values; TCGA = log2(RSEM+1)) | `data/processed/` | steps 04-12 |
| `tcga_rank.csv`, `metabric_rank.csv`, `mouse_rank.csv` (per-sample rank across all 10,352 genes, then `norm.ppf((r - 0.5) / n_genes)`) | `data/processed/` | steps 10, 11 |
| Baselines (Centroid, LogReg), MLP, DANN: human scores, mouse predictions, embeddings | `results/models/` | steps 09, 13 |

Please note in each script: input arm (z-score / rank), gene set (2,011 selected or 10,352), how z-score statistics
were computed (mouse: from the 102 tumours, applied to all 110), the TCGA split (`data/processed/tcga_split.csv`),
model settings and seeds.
