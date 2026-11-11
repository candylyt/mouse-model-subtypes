# Matching mouse mammary tumour models to human breast cancer subtypes

COMS 4762 (Machine Learning for Functional Genomics), Fall 2026 - Yuting Liu & Sally.

Mouse models are used to study breast cancer, but it is often unclear which human subtype (PAM50: Luminal A,
Luminal B, HER2-enriched, Basal-like) a given mouse model resembles. We train classifiers on human tumours
(TCGA, METABRIC), apply them to 110 mouse samples from 15 genetically engineered models (GEO GSE42640,
Pfefferle et al. 2013), and test whether domain adaptation (DANN) can close the human-mouse gap. Results are
compared with the human counterparts reported by Pfefferle et al.

## Repository layout

```
config.py            all file paths in one place (data location can be changed with MMS_DATA_DIR)
requirements.txt     pinned Python packages
data/                NOT in git - download from Google Drive, see data/README.md
  raw/               public inputs (GEO SOFT file, BioMart orthologs, TCGA / METABRIC)
  processed/         files made by the pipeline (mouse tables, shared genes, split, gene list, aligned/ranked matrices)
references/          Pfefferle et al. 2013 Table 1, Table 2 (screenshots) and Table S1 (sample labels)
scripts/             numbered pipeline steps 01-13 (+ scripts/sally/ for the human preprocessing and models)
results/             small result tables (CSV/JSON); results/models/ = Sally's model outputs
figures/             report figures
```

## Setup

```bash
python3.10 -m venv mlfg && source mlfg/bin/activate
pip install -r requirements.txt
# download the Google Drive folder into data/  (see data/README.md)
```

All scripts are run from the repository root, e.g. `python scripts/05_select_genes.py`.
They use a fixed seed (0) and fixed model settings, so re-running reproduces the tables and figures exactly.
Run times are for a 4-core laptop.

## Pipeline (run order)

| Step | Script | What it does | Main outputs | Time |
|---|---|---|---|---|
| 01 | `01_load_mouse_data.py` | Parse the GEO SOFT file; probes -> genes per chip (handles "FOXA1\|LOC..." labels); average probes per gene | `data/processed/mouse_expr.csv`, `mouse_samples.csv` | 30 s |
| 02 | `02_merge_pfefferle_labels.py` | Add model, strain, lab and Pfefferle class from Table S1 | `mouse_samples.csv` (final) | 5 s |
| 03 | `03_make_shared_genes.py` | One-to-one human-mouse orthologs present in TCGA, METABRIC and all 110 mouse samples | `shared_genes.csv` (10,352 genes) | 20 s |
| S1 | `sally/` (to add) | Human data + PAM50 labels; aligned log matrices on the 10,352 genes; rank-normalised matrices | `*_aligned.csv`, `*_rank.csv` | - |
| 04 | `04_make_tcga_split.py` | Stratified 85/15 TCGA split, seed 0 | `tcga_split.csv` (803 / 142) | 5 s |
| 05 | `05_select_genes.py` | On TCGA training tumours: drop barely-expressed genes, top 2,000 by variance, force in PAM50 genes | `selected_genes.csv` (2,011 genes) | 15 s |
| S2 | `sally/` (to add) | Baselines (Centroid, LogReg), MLP, DANN on the split and genes above | `results/models/` | - |
| 06 | `06_check_gene_count.py` | CV check: top-N genes vs all 10,352 (supports step 05) | `results/gene_selection/`, `figures/gene_selection/` | 2 min |
| 07 | `07_exploratory_plots.py --genes all` / `--genes selected` | PCA (human + mouse, mouse only) and marker-gene heatmap | `figures/exploratory_*_genes/`, `results/exploratory/` | 30 s each |
| 08 | `08_compare_gene_sets.py` | Numbers behind the all-vs-selected PCA comparison | `results/exploratory/comparison_metrics_all_vs_selected.csv` | 1 min |
| 09 | `09_compare_with_pfefferle.py` | Baseline mouse predictions per model vs Pfefferle Table 2 / Table 1B (`--predictions` for another model) | `results/pfefferle_comparison/`, `figures/pfefferle_comparison/` | 5 s |
| 10 | `10_species_check_linear.py` | Can a linear classifier tell human from mouse after preprocessing? | `results/species_check/linear_*.csv` | 2 min |
| 11 | `11_species_check_mlp.py` | Same with a small MLP; inputs log / z-score / rank / rank then z-score; negative control | `results/species_check/mlp_*.csv` | 5 min |
| 12 | `12_diagnose_negative_control.py` | Why balancing uses undersampling (prints only) | - | 1 min |
| 13 | `13_species_check_embeddings.py` | Species check on DANN vs plain-MLP embeddings | `results/species_check/embeddings_*.csv` | 1 min |

Steps 10 and 11 cache each finished setting under `results/species_check/parts/` and can be run in pieces,
e.g. `python scripts/11_species_check_mlp.py "human vs mouse" rank "selected 2,011"`.

## Key design choices

- **No test leakage.** The TCGA test tumours (142) are never used to choose genes, preprocessing or settings.
  METABRIC labels and Pfefferle's matches are used only for final evaluation.
- **Gene set.** Models use the 2,011 selected genes; ranks (arm B) are computed across all 10,352 genes first.
- **Preprocessing arms.** A: z-score each gene within each dataset (mouse statistics from the 102 tumours).
  B: per-sample rank, inverse-normal transformed. Variant: rank, then z-score.
- **Species check.** Per-dataset z-scoring makes every gene's average equal in both groups, so a linear
  classifier scores AUROC 0.5 by construction (step 10); the informative check uses an MLP (step 11),
  z-scoring inside each CV fold, undersampling to balance groups, and a TCGA-vs-TCGA negative control.

## Main results so far

| Species check (MLP AUROC, 2,011 genes; 0.5 = cannot tell apart) | Log values | Z-score | Rank | Rank, then z-score |
|---|---|---|---|---|
| Human vs mouse (803 vs 102) | 1.00 | 0.98 | 1.00 | 0.99 |
| TCGA vs METABRIC | 1.00 | 1.00 | 1.00 | 1.00 |
| Negative control (TCGA vs TCGA) | 0.51 | 0.50 | 0.50 | 0.50 |

- No preprocessing removes the human-mouse (or platform) signature.
- On learned features, DANN lowers human-vs-mouse AUROC only slightly (MLP probe 0.97 -> 0.91), and its
  features stay linearly separable (logistic regression 0.99), so the current DANN aligns weakly.
- Baselines: LogReg calls 78 of 102 mouse tumours LumA; Centroid agrees with Pfefferle's human match for
  16 of 24 comparable tumours off chip GPL10732 but 2 of 13 on it. Mouse data carry a strong chip effect.

## References

Pfefferle AD et al. Transcriptomic classification of genetically engineered mouse models of breast cancer
identifies human subtype counterparts. *Genome Biology* 14, R125 (2013). https://doi.org/10.1186/gb-2013-14-11-r125
Tables 1, 2 and S1 in `references/` are reproduced from this open-access article.
