# Matching mouse mammary tumour models to human breast cancer subtypes

COMS 4762 (Machine Learning for Functional Genomics), Fall 2026 - Yuting Liu & Sally Go.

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
scripts/             numbered pipeline steps 01-13
  sally/             the human preprocessing and the DANN models (notebooks)
  transcriptformer/  the frozen-embedding arm and the tissue composition analysis (notebooks)
results/             small result tables (CSV/JSON); results/models/ = Sally's model outputs
  models/final/      the results used in the final report (one complete run)
  transcriptformer/  TranscriptFormer and tissue composition tables
figures/             report figures; figures/final/ = figures in the final report
  transcriptformer/  TranscriptFormer and tissue composition figures
```

## Setup

```bash
python3.10 -m venv mlfg && source mlfg/bin/activate
pip install -r requirements.txt
# download the Google Drive folder into data/  (see data/README.md)
```

All scripts are run from the repository root, e.g. `python scripts/05_select_genes.py`.
They use a fixed seed (0) and fixed model settings, so re-running reproduces the tables and figures exactly.
Run times are for a 4-core laptop. Sally's notebooks (S1, S2) run on Google Colab; their neural network results
change slightly between fresh runtimes, so the final report uses the saved run in `results/models/final/`
(see `scripts/sally/README.md`).

## Pipeline (run order)

| Step | Script | What it does | Main outputs | Time |
|---|---|---|---|---|
| 01 | `01_load_mouse_data.py` | Parse the GEO SOFT file; probes -> genes per chip (handles "FOXA1\|LOC..." labels); average probes per gene | `data/processed/mouse_expr.csv`, `mouse_samples.csv` | 30 s |
| 02 | `02_merge_pfefferle_labels.py` | Add model, strain, lab and Pfefferle class from Table S1 | `mouse_samples.csv` (final) | 5 s |
| 03 | `03_make_shared_genes.py` | One-to-one human-mouse orthologs present in TCGA, METABRIC and all 110 mouse samples | `shared_genes.csv` (10,352 genes) | 20 s |
| S1 | `sally/sally_datacleaning.ipynb` | Download TCGA and METABRIC from cBioPortal; keep tumours labelled LumA, LumB, Basal or Her2 | `tcga_expr.csv`, `metabric_expr.csv`, label files | - |
| 04 | `04_make_tcga_split.py` | Stratified 85/15 TCGA split, seed 0 | `tcga_split.csv` (803 / 142) | 5 s |
| 05 | `05_select_genes.py` | On TCGA training tumours: drop barely-expressed genes, top 2,000 by variance, force in PAM50 genes | `selected_genes.csv` (2,011 genes) | 15 s |
| S2 | `sally/sally_eda.ipynb` | Aligned and rank-normalised matrices; baselines (Centroid, LogReg), MLP, DANN; discriminator pretraining; label shift test (global DANN, class-aware DANN, IWDAN + BBSE); final mouse predictions; platform test | `results/models/`, `results/models/final/`, `figures/final/` | - |
| 06 | `06_check_gene_count.py` | CV check: top-N genes vs all 10,352 (supports step 05) | `results/gene_selection/`, `figures/gene_selection/` | 2 min |
| 07 | `07_exploratory_plots.py --genes all` / `--genes selected` | PCA (human + mouse, mouse only) and marker-gene heatmap | `figures/exploratory_*_genes/`, `results/exploratory/` | 30 s each |
| 08 | `08_compare_gene_sets.py` | Numbers behind the all-vs-selected PCA comparison | `results/exploratory/comparison_metrics_all_vs_selected.csv` | 1 min |
| 09 | `09_compare_with_pfefferle.py` | Baseline mouse predictions per model vs Pfefferle Table 2 / Table 1B (`--predictions` for another model) | `results/pfefferle_comparison/`, `figures/pfefferle_comparison/` | 5 s |
| 10 | `10_species_check_linear.py` | Can a linear classifier tell human from mouse after preprocessing? | `results/species_check/linear_*.csv` | 2 min |
| 11 | `11_species_check_mlp.py` | Same with a small MLP; inputs log / z-score / rank / rank then z-score; negative control | `results/species_check/mlp_*.csv` | 5 min |
| 12 | `12_diagnose_negative_control.py` | Why balancing uses undersampling (prints only) | - | 1 min |
| 13 | `13_species_check_embeddings.py` | Species check on DANN vs plain-MLP embeddings | `results/species_check/embeddings_*.csv` | 1 min |
| T1 | `transcriptformer/01_prepare_inputs.ipynb` | Gene IDs, quantile mapping, single-cell-like pseudo-counts | `TranscriptFormer/inputs/*.h5ad` (Drive) | 10 min |
| T2 | `transcriptformer/02_run_inference.ipynb` | Install TF-Exemplar, pilot, tuning grid on TCGA train, full embedding runs | `TranscriptFormer/embeddings/*.csv` (Drive) | 1-1.5 h, **GPU** |
| T3 | `transcriptformer/03_evaluate.ipynb` | Linear probe: human metrics, species mixing, mouse calls, all-genes sensitivity | `results/transcriptformer/03_*` | 15 min |
| T4 | `transcriptformer/cloud/04_confounders.ipynb` | Per-dataset standardisation; tissue composition; agreement with Pfefferle; species / platform check | `results/transcriptformer/04_*` | 25 min |

Steps 10 and 11 cache each finished setting under `results/species_check/parts/` and can be run in pieces,
e.g. `python scripts/11_species_check_mlp.py "human vs mouse" rank "selected 2,011"`.

## Key design choices

- **No test leakage.** The TCGA test tumours (142) are never used to choose genes, preprocessing or settings.
  METABRIC labels and Pfefferle's matches are used only for evaluation, except in upper-bound variants of the
  label shift test, which are trained with the true METABRIC labels or subtype mix on purpose.
- **Gene set.** Models use the 2,011 selected genes; ranks (arm B) are computed across all 10,352 genes first.
- **Preprocessing arms.** A: z-score each gene within each dataset (mouse statistics from the 102 tumours).
  B: per-sample rank, inverse-normal transformed. Variant: rank, then z-score.
- **Species check.** Per-dataset z-scoring makes every gene's average equal in both groups, so a linear
  classifier scores AUROC 0.5 by construction (step 10); the informative check uses an MLP (step 11),
  z-scoring inside each CV fold, undersampling to balance groups, and a TCGA-vs-TCGA negative control.
- **Frozen embeddings.** TranscriptFormer weights are never updated; only a logistic regression on top is
  fitted, on the 803 TCGA training tumours. Bulk profiles are quantile-mapped to single-cell-like counts
  because the model expects counts, which puts the input outside its training distribution - a control
  classifier on the converted counts themselves shows how much of any result is the conversion.
- **Tissue composition.** Four marker scores (immune, stromal, adipocyte, epithelial) per sample, then a
  cross-validated logistic regression that tries to predict each method's mouse calls from those four
  numbers alone. If it succeeds better than it predicts real human subtypes, the calls are reading the
  tissue mixture rather than the tumour cells.
- **Label shift test.** METABRIC is subsampled to four subtype mixes and used as the unlabelled DANN target,
  then every model is evaluated on all 1,608 METABRIC tumours, so HER2-enriched prevalence is the same for
  every target. Every setting uses seeds 0, 1 and 2.

## Main results

| Species check (MLP AUROC, 2,011 genes; 0.5 = cannot tell apart) | Log values | Z-score | Rank | Rank, then z-score |
|---|---|---|---|---|
| Human vs mouse (803 vs 102) | 1.00 | 0.98 | 1.00 | 0.99 |
| TCGA vs METABRIC | 1.00 | 1.00 | 1.00 | 1.00 |
| Negative control (TCGA vs TCGA) | 0.51 | 0.50 | 0.50 | 0.50 |

- No preprocessing removes the human-mouse (or platform) signature. TranscriptFormer embeddings do not either
  (human vs mouse 0.99, TCGA vs METABRIC 1.00 after per-dataset standardisation).
- Discriminator pretraining makes DANN alignment work. A new discriminator on the learned features drops from
  AUROC 0.94 to 0.89, while METABRIC macro-F1 stays about 0.80.
- Global DANN loses HER2-enriched tumours under label shift. HER2-enriched auPR on METABRIC is 0.76 to 0.78
  without alignment and falls to 0.67 when the target has no HER2-enriched tumours. Even weak alignment
  (lambda = 0.1) loses most of it.
- Class-aware DANN does not recover the loss with predicted labels, but reaches 0.76 to 0.90 with true labels,
  so pseudo-label quality is the bottleneck. IWDAN + BBSE gains about 0.01 over a matched global DANN.
- On mouse tumours, alignment makes calls less stable across seeds (82% of tumours without alignment vs
  68-69% with it). All methods agree on the majority call for 7 of 15 Pfefferle expression classes.
- Chip effect: among models measured on more than one chip, every GPL10732 tumour is called LumA
  (12 of 12 vs 14 of 50 on other chips, Fisher p = 4e-6). Agreement with Pfefferle's human match is
  2 of 13 on GPL10732 for every method.
- TranscriptFormer does not transfer. The conversion is fine (macro-F1 0.804 on held-out TCGA vs 0.820 for
  the same probe on the converted counts), but its apparent cross-dataset advantage on METABRIC
  (0.559 vs 0.427) disappears once each dataset is standardised (0.721 vs 0.752): the model was correcting
  a dataset offset, not adding biology. It agrees with Pfefferle on 16 of 37 tumours, the same as the best
  alignment method, and hits the same 2-of-13 wall on GPL10732 despite sharing none of the gene selection.
- Mouse calls track tissue composition. The four composition scores predict every method's mouse calls
  better than they predict real human subtypes (adipocyte eta-squared 0.23-0.54 vs 0.12 and 0.07), always
  in the same direction: fat- and stroma-rich samples are called LumA. Regressing composition out of the
  TranscriptFormer embeddings leaves held-out TCGA accuracy almost unchanged (0.804 -> 0.775) but drops
  agreement with Pfefferle from 43% to 16%, below chance.

## References

Pfefferle AD et al. Transcriptomic classification of genetically engineered mouse models of breast cancer
identifies human subtype counterparts. *Genome Biology* 14, R125 (2013). https://doi.org/10.1186/gb-2013-14-11-r125
Tables 1, 2 and S1 in `references/` are reproduced from this open-access article.

Pearce JD et al. TranscriptFormer: a generative cell atlas across 1.5 billion years of evolution.
*Science* (2026). https://doi.org/10.1126/science.aec8514

Becht E et al. Estimating the population abundance of tissue-infiltrating immune and stromal cell
populations using gene expression. *Genome Biology* 17, 218 (2016). https://doi.org/10.1186/s13059-016-1070-5

Petitprez F et al. The murine Microenvironment Cell Population counter method. *Genome Medicine* 12, 86
(2020). https://doi.org/10.1186/s13073-020-00783-w
