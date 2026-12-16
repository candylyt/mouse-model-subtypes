# TranscriptFormer arm (Yuting)

Frozen [TranscriptFormer](https://doi.org/10.1126/science.aec8514) embeddings plus a linear probe, as an
alternative to learning the human-mouse alignment from our own data (steps 01-13 and `scripts/sally/`).
Also contains the **tissue composition** analysis, which asks whether every method's mouse calls track
immune / stromal / fat content instead of the tumour cells' own expression programme.

`PROGRESS.md` is the running research log: decisions, dead ends and findings, in date order.

## Why this is notebooks and not numbered scripts

Step 02 needs a GPU with about 15 GB of free disk and installs TranscriptFormer into its own Python
environment, so it cannot run in the same process as the rest of the pipeline. The work was done on a
rented cloud GPU (vast.ai, RTX 5090) driven from Jupyter. The notebooks keep the install, the pilot and the
checks next to their output, which is what made the run auditable.

| notebook | what it does | where | time |
|---|---|---|---|
| `01_prepare_inputs.ipynb` | gene IDs -> quantile mapping -> single-cell-like pseudo-count `.h5ad` files, with coverage checks | CPU | ~10 min |
| `02_run_inference.ipynb` | installs TranscriptFormer, downloads TF-Exemplar, pilot on 12 tumours, tuning grid on 200 TCGA training tumours, full embedding runs | **GPU** | ~1-1.5 h |
| `03_evaluate.ipynb` | human metrics, species mixing, mouse calls, sanity checks, all-genes sensitivity | CPU | ~10-15 min |
| `cloud/04_confounders.ipynb` | per-dataset standardisation (A), tissue composition (B), agreement with Pfefferle (C), species / platform check (D) | CPU | ~20-30 min |
| `tf_utils.py` | shared helpers; every notebook imports it | | |

`cloud/` holds the versions actually used for the final run, plus the shell scripts that set up the rented
machine (`setup_remote.sh`, `upload.sh`, `run_pipeline.sh`, `download.sh`) and `README_cloud.md`. The
notebooks in this folder are the Google Colab equivalents of 01-03. **Notebook 04 exists only in `cloud/`.**

## Data this arm needs

The notebooks expect one flat folder holding the expression tables, which is how the project data was laid
out on Google Drive. In this repository the same files are split between `data/raw/` and `data/processed/`,
so build the flat folder once with symlinks (from the repository root):

```bash
mkdir -p tf_data
ln -sf "$PWD"/data/raw/{tcga_expr.csv,metabric_expr.csv,tcga_labels.csv,metabric_labels.csv,human_mouse_orthologs.tsv} tf_data/
ln -sf "$PWD"/data/processed/{mouse_expr.csv,mouse_samples.csv,shared_genes.csv,tcga_split.csv} tf_data/
mkdir -p tf_data/results && ln -sf "$PWD"/results/models/*.csv tf_data/results/
export TF_DATA_DIR="$PWD/tf_data"
export TF_DIR="$PWD/scripts/transcriptformer"
```

`TF_DATA_DIR` and `TF_DIR` are read by the first cell of each `cloud/` notebook. The Colab notebooks ask for
`DATA_DIR` in their first cell instead. `tf_data/` is gitignored.

The `results/` symlinks let the notebooks put TranscriptFormer side by side with the other methods:
notebook 03 reads `all_human_results.csv` for the human comparison, and notebook 04 reads
`mouse_predictions_baselines.csv`, `_mlp.csv`, `_dann.csv` and `_zscore_vs_rank.csv` for the mouse calls.
Without them the notebooks still run; they just skip those comparisons.

Notebook 02 additionally needs an NVIDIA GPU and about 15 GB of free disk. It picks the TranscriptFormer
version automatically from the GPU's compute capability: the released package for most cards, and the
development commit `2ce3b4a` (PyTorch 2.13 / CUDA 13) for Blackwell cards such as the RTX 50xx, whose
architecture the released build has no kernels for. **The final run used the development commit.**

## Files this arm writes

Large outputs are **not in git** (`inputs/`, `embeddings/`, `_tf_out/`, `cache/`); they are on the Google
Drive folder described in `data/README.md`. Small tables and figures are committed.

| output | where | size |
|---|---|---|
| quantile-mapped pseudo-count inputs, 6 `.h5ad` files | Drive, `TranscriptFormer/inputs/` | 247 MB |
| embeddings, 6 CSVs (samples x 2,048) | Drive, `TranscriptFormer/embeddings/` | 121 MB |
| per-run inference logs | Drive, `TranscriptFormer/logs/` | 570 KB |
| result tables | `results/transcriptformer/` | in git |
| figures | `figures/transcriptformer/` | in git |

`signatures/composition_signatures.csv` is an input rather than an output, and is in git. It holds the
marker genes for the four composition scores: immune and stromal from MCP-counter (human, Becht et al.
2016) and mMCP-counter (mouse, Petitprez et al. 2020), plus ten adipocyte and ten epithelial markers
curated for this project. Those twenty genes exist nowhere else, so the composition analysis cannot be
reproduced without this file.

## Which file backs which part of the report

| report item | file |
|---|---|
| Methods, setting selection (L = 3,000, random gene order) | `results/transcriptformer/02_tuning_grid.csv`, `02_chosen_settings.json` |
| Vocabulary coverage, pilot sanity checks | `02_vocab_coverage.csv`, `02_pilot_checks.json` |
| Results: 0.804 / 0.820 on TCGA, 0.559 / 0.427 raw and 0.721 / 0.752 standardised on METABRIC | `04_A_standardisation.csv` |
| Results: species AUROC 0.993 and 1.000, control 0.50 | `04_D_species_check_summary.csv` (arm `zscore_in_fold`) |
| Table 6, TranscriptFormer column (16/37, 14/24, 2/13) | `04_C1_pfefferle_agreement.csv` and the Table 6/7 cell at the end of notebook 04 |
| Table 8, composition scores in normals vs tumours | Part B1 of notebook 04, from `04_B_composition_scores.csv` |
| Table 9, adjusted balanced accuracy and effect sizes | `04_B_composition_skill.csv` |
| Table 9, rho with P(LumA) | `04_B_probability_vs_composition.csv` |
| Results: agreement falls to 16% once composition is regressed out | `04_B_composition_removed.csv`, `04_C1_pfefferle_agreement.csv` |
| Mouse calls used everywhere above | `mouse_predictions_transcriptformer_standardised.csv` |

Note the two prediction files. `mouse_predictions_transcriptformer.csv` is the **raw** probe from notebook
03; `mouse_predictions_transcriptformer_standardised.csv` is the per-dataset standardised probe from
notebook 04 Part A, and is the one the report uses throughout.

## Reproducibility notes

- All TranscriptFormer weights are frozen. There is no training step, which is why the seed-stability
  analysis in the report does not apply to this arm.
- Gene order inside a sample is randomised, so each sample's embedding is the mean of three orderings
  (`N_RANDOM_REPEATS = 3` in notebook 02). Run-to-run differences between repeats are logged.
- Nothing is fitted on the TCGA test tumours, on METABRIC or on the mouse data. The tuning grid uses 200
  TCGA *training* tumours only, and the probe's L2 strength is chosen by cross-validation on the 803
  training tumours.
- The composition analysis in notebook 04 Parts B and C reads the other methods' predictions from
  `results/models/`. The committed run used the interim baselines plus the final TranscriptFormer probe,
  which is why Table 9 in the report names a different method set from Table 6; re-running cells 1, 3, 14
  and 17 against the final prediction files regenerates it with the four report methods.
