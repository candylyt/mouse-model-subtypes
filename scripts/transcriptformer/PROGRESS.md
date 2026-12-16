# TranscriptFormer: progress log

## 11 Dec 2026: notebook 01 run on Colab (full data): preprocessing checks pass

- All samples loaded: TCGA 945, METABRIC **1,608** (full), mouse 110. Every sample has metadata.
- **Gene IDs.** `shared` = 10,352 in all three. `all`, with mygene reachable on Colab: TCGA 19,475 / METABRIC 19,176 / mouse 19,765 genes. That is more than the offline test (15–16k / 13.5k), because mygene filled old symbols. The mouse set includes 6,089 IDs found through **aliases** (old RIKEN/clone names). Only single-match aliases are kept, but this is the least certain part of the `all` set; another reason it stays a sensitivity check. Mouse `all` still has 11.5% missing values (genes absent from some chips); `shared` has 0%.
- **Mapping keeps biology:** median per-gene Spearman 0.98–0.998. The lowest 5th percentile (TCGA `all`, 0.63) comes from mostly-zero genes with tied ranks. Those rarely enter a sample's top 2,047 genes.
- **Library size:** identical profile in all datasets (as designed). At *L* = 10,000 every sample fills the window, 0.8% of top genes are capped, and 25% equal 1. The final *L* is chosen in notebook 02.
- **Human markers** behave as expected in TCGA and METABRIC: ESR1/FOXA1 ≈ 0 and GATA3 low in Basal; KRT14/KRT17 highest in Basal; ERBB2/GRB7 highest in HER2-enriched. **LumA vs. LumB look the same on these markers** (they differ mainly by proliferation), so expect LumB to be the hardest class, as for the baselines.
- **Mouse markers:** direction mostly sensible, but compressed. Luminal-type models (STAT1-/-, PyMT, Neu, PIK3CA, Aib1) are high for GATA3 and/or ESR1, with keratins near 0. Basal keratins are highest (still only ~0.5–0.9) in Wnt1, PIK3CA, C3 Tag and FGF3. Human basal tumours reach 2–4 for KRT17, so the mouse range is much narrower. This is consistent with the log-ratio-to-reference limitation. Single-tumour models (Rb, p53+/- IR) can't be read.
- Note: notebook 01's text says the mouse `all` set is "noticeably smaller"; with mygene enabled that's no longer true (only the 11.5% chip gaps remain). Text only; no effect on results.
- **Verdict:** inputs are fit for notebook 02.

## 11 Dec 2026: cloud-GPU version added (`cloud/`)

- Same analysis as the Colab notebooks (generated from the same cells), run on a rented Linux GPU over SSH: `upload.sh` (Mac) → `setup_remote.sh` → `run_pipeline.sh` → `download.sh` (Mac). The Colab files are unchanged.
- Differences from Colab: no Drive. Paths are found from the folder layout or environment variables. Notebook 02 reads the first GPU when the machine has several. Analysis and TranscriptFormer get separate Python 3.11 environments, both built by `setup_remote.sh`.
- Upload sends code and data only, never earlier outputs, so a cloud run can't silently reuse old embeddings.
- Tested end to end on a simulated machine with a stand-in model (same command-line interface, fake embeddings).
- **Jupyter-on-server route (vast.ai), added the same day:** the cloud notebooks are now self-contained. The first cell installs missing packages without upgrading the server's own numpy/torch. Notebook 02 builds TranscriptFormer's environment and stops if PyTorch can't see the GPU. Upload is one file (`tf_cloud_bundle.tar.gz`). Tested on a simulated bare server (Python 3.11 with only Jupyter + numpy): all three notebooks ran, and numpy stayed at its original version.
- Colab notebooks: the setup cell now pins Colab's pandas/numpy/scipy/sklearn/matplotlib while installing extras (fixes "cannot import name 'format_name'").

## 26 Nov 2026: pipeline built and tested (no GPU run yet)

### Decisions

| decision | choice | why |
|---|---|---|
| Model variant | **TF-Exemplar** | Smallest variant trained on both human and mouse cells. TF-Sapiens never saw mouse; TF-Metazoa adds 10 species we don't need. |
| Gene set | **shared 10,352 orthologs (primary)** + **all genes (sensitivity)** | Decided with Yuting. Shared = fair comparison with baselines/MLP/DANN, and chip gene coverage can't leak in. All genes = the proposal's "no ortholog matching" version. |
| Making bulk look like single cells | **Quantile mapping** onto the mean sorted TCGA-train CPM profile, then scale to library size *L* and round | One recipe for RNA-seq, microarray and log-ratio data. Keeps each sample's gene ranking exactly. Each gene's cross-sample ordering kept (median Spearman 0.98–0.998). |
| Which genes the model reads | **`sort_genes=true`** (top ~2,047), unless the grid says otherwise | Found in the code: with default settings the model keeps the *first* 2,047 expressed genes in **file column order**, i.e. alphabetical-ish and arbitrary for bulk data. `src/transcriptformer/data/dataloader.py` L102–118. |
| *L*, gene rule, assay token | Picked in notebook 02 on 200 **TCGA training** tumours (5-fold CV macro-F1) | Rule fixed in advance: keep the default (sorted, *L* = 10,000, `unknown`) unless another setting beats it by > 1 SD. |
| Classifier on embeddings | Standardised multinomial logistic regression, class-balanced, C by 5-fold CV on TCGA train | Same family as the LogReg baseline; HER2 is only 8% of TCGA. |
| Installation | Separate `uv` environment (Python 3.11) | TranscriptFormer pins its own torch/numpy; installing into Colab directly would break Colab's packages. |

### Findings so far (from real data)

1. **Count scale.** At *L* = 10,000 every sample fills the 2,047-gene window and < 1% of those genes hit the 30-count cap. At *L* = 3,000 samples have only ~1,340 expressed genes (fewer than the window). At *L* = 30,000, 5% hit the cap.
2. **Biology survives the mapping.** ESR1/FOXA1/GATA3 are low in Basal; ERBB2/GRB7 are high in HER2-enriched; KRT17 is high in Basal, in both TCGA and METABRIC (`figures/01_markers_human_after_mapping.png`).
3. **KRT5 is not in the shared gene set** (it is not a one-to-one ortholog), so in the primary run the model never sees KRT5. KRT14/KRT17 are used as basal markers instead.
4. **Mouse marker signal is weak after mapping** (keratins near zero in most models). This is likely the log-ratio-to-reference problem: genes the reference RNA expresses strongly look low in every mouse sample.
5. **Control, "genes, no model":** a TCGA-trained logistic regression on the quantile-mapped genes calls **all 110 mouse samples Basal at ~100% confidence** (normals included), and human vs. mouse is perfectly separable (AUROC 1.0). The species/platform shift dominates subtype signal, as in Step 4 (z-scored baselines called almost everything LumA). **TranscriptFormer has to beat this.**
6. Vocabulary coverage and the actual `seq_len`/assay token are read from the checkpoint in notebook 02 and saved to `results/02_*`.

### Testing done
* Notebook 01 run end to end on the real TCGA and mouse data, with a 240-sample METABRIC subset (the full file is too large to copy to the test machine).
* Notebooks 02 and 03 run end to end against a **mock** TranscriptFormer: a stand-in with the same command-line interface and output format but fake embeddings. Every line except the real model is exercised. No real TranscriptFormer numbers exist yet.

### Open questions / for discussion
* **For Sally:** the shared-gene control shows the species shift is far larger than the subtype signal. Worth stating in the interim report as motivation for alignment (DANN, class-aware DANN).
* Mouse data are log ratios to a reference RNA. If the TranscriptFormer mouse calls look implausible, the next thing to test is whether a different mouse input (e.g. per-chip centring before ranking) helps. That needs a decision then, not now.

### Next
1. Yuting: upload `code/` to Drive and run 01 → 02 → 03 on Colab.
2. Send back `results/03_summary.json`, `results/02_tuning_grid.csv` and the two `03_` figures.
3. Write the interim-report paragraph and the hand-off note for Sally.
