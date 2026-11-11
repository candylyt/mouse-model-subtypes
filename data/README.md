# Data

The data files are too large for GitHub (several are over 100 MB), so they are shared on Google Drive:

**Google Drive folder: [ADD LINK HERE]** (sharing: anyone with the link can view)

Download the folder and place its two sub-folders here, so the layout is `data/raw/...` and `data/processed/...`.
To keep the data somewhere else, set `MMS_DATA_DIR=/path/to/data` before running the scripts.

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
