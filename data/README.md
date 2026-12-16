# Data

The data files are too large for GitHub (several are over 100 MB), so they are shared on Google Drive:

**Google Drive folder: <https://drive.google.com/drive/folders/10gpgeW5lvDaPzoUbByvGB2e4y7rSWCzu>** (sharing: anyone with the link can view)

Download the folder and place `raw/` and `processed/` here, so the layout is `data/raw/...` and
`data/processed/...`. To keep the data somewhere else, set `MMS_DATA_DIR=/path/to/data` before running the
scripts. The Drive folder also has a `TranscriptFormer/` folder, which is only needed to re-run that arm
without a GPU (see the last table below and `scripts/transcriptformer/README.md`).

## data/raw/ - inputs from public sources

| File | Size | Source |
|---|---|---|
| `GSE42640_family.soft.gz` | 253 MB | GEO [GSE42640](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42640), "SOFT formatted family file" (Pfefferle et al. 2013; 110 mouse samples, 4 Agilent platforms) |
| `human_mouse_orthologs.tsv` | 2 MB | Ensembl BioMart: dataset Human genes; filter "Orthologous Mouse Genes: Only"; attributes Gene stable ID, Gene name, Mouse gene stable ID, Mouse gene name, Mouse homology type, %id. target Mouse gene identical to query gene |
| `tcga_expr.csv`, `tcga_labels.csv` | 141 MB, 20 KB | TCGA BRCA RSEM gene expression and PAM50 labels (Sally - see `scripts/sally/`) |
| `metabric_expr.csv`, `metabric_labels.csv` | 554 MB, 21 KB | METABRIC expression and PAM50 labels (Sally - see `scripts/sally/`) |

Pfefferle et al. Table S1 is small and lives in `references/` in the repo.

## data/processed/ - made by the pipeline

| File | Made by | Contents |
|---|---|---|
| `mouse_expr.csv` | `scripts/01_load_mouse_data.py` | 110 mouse samples x genes, log2 ratios vs reference RNA |
| `mouse_samples.csv` | `scripts/01` + `02_merge_pfefferle_labels.py` | model, chip, tumour/normal, Pfefferle class, strain, lab |
| `shared_genes.csv` | `scripts/03_make_shared_genes.py` | 10,352 one-to-one orthologs + column names per dataset |
| `tcga_aligned.csv`, `metabric_aligned.csv`, `mouse_aligned.csv` | Sally's preprocessing | the 10,352 genes, same order, log values |
| `tcga_rank.csv`, `metabric_rank.csv`, `mouse_rank.csv` | Sally's preprocessing | rank-normalised versions (arm B) |
| `tcga_split.csv` | `scripts/04_make_tcga_split.py` | 803 train / 142 test (stratified, seed 0) |
| `selected_genes.csv` | `scripts/05_select_genes.py` | the 2,011 model genes |

## TranscriptFormer/ - made by scripts/transcriptformer/

Too large for git. Download only if you want to re-run notebooks 03 or 04 without repeating the GPU step.

| File | Made by | Size | Contents |
|---|---|---|---|
| `inputs/{shared,all}_{tcga,metabric,mouse}_pseudocpm.h5ad` | notebook T1 | 247 MB | quantile-mapped pseudo-CPM profiles, the model's input before library-size rescaling |
| `inputs/reference_profile_{shared,all}.npy` | notebook T1 | small | the TCGA training rank-to-CPM profile used for the quantile mapping |
| `embeddings/{shared,all}_{tcga,metabric,mouse}.csv` | notebook T2 | 121 MB | samples x 2,048 frozen TF-Exemplar embeddings, mean of three gene orderings |
| `logs/*.log`, `logs/progress_log.txt` | notebooks T1-T4 | 570 KB | the exact command line, model commit and settings of every inference run |
| `cache/` | notebook T1 | 2 MB | cached BioMart / mygene symbol-to-Ensembl lookups |

The small result tables and figures from this arm are in git, under `results/transcriptformer/` and
`figures/transcriptformer/`. The marker-gene lists behind the tissue composition analysis are in git too,
at `scripts/transcriptformer/signatures/composition_signatures.csv`.

`shared` = the 10,352 one-to-one orthologs; `all` = every gene the model's vocabulary knows in each
dataset, used only as a sensitivity check.
