#!/usr/bin/env bash
# Run the notebooks headless ON THE RENTED GPU MACHINE, in order, stopping at the first error.
#     bash ~/project/code/TranscriptFormer/cloud/run_pipeline.sh          # all three: 01 02 03
#     bash ~/project/code/TranscriptFormer/cloud/run_pipeline.sh 02 03    # only some steps
# Each executed notebook (with all its tables and figures) is saved to cloud/runs/NN_executed.ipynb,
# and its log to cloud/runs/NN.log. Outputs land in TranscriptFormer/{inputs,embeddings,results,figures,logs}
# exactly as with the Colab version. Re-running is safe: notebook 02 skips datasets already embedded.
set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$CLOUD_DIR/env.sh" ]] || { echo "Run setup_remote.sh first (cloud/env.sh not found)."; exit 1; }
# shellcheck disable=SC1091
source "$CLOUD_DIR/env.sh"
JUPYTER="${ANALYSIS_ENV}/bin/jupyter"
[[ -x "$JUPYTER" ]] || { echo "jupyter not found in $ANALYSIS_ENV: re-run setup_remote.sh"; exit 1; }

STEPS=("$@"); [[ ${#STEPS[@]} -gt 0 ]] || STEPS=(01 02 03)
declare -A NB=([01]=01_prepare_inputs [02]=02_run_inference [03]=03_evaluate)
mkdir -p "$CLOUD_DIR/runs"

for s in "${STEPS[@]}"; do
  name="${NB[$s]:-}"; [[ -n "$name" ]] || { echo "unknown step '$s' (use 01, 02 or 03)"; exit 1; }
  log="$CLOUD_DIR/runs/$s.log"
  printf '\n\033[1m== %s  %s  (log: %s)\033[0m\n' "$(date '+%H:%M:%S')" "$name" "$log"
  t0=$(date +%s)
  if ! "$JUPYTER" nbconvert --to notebook --execute "$CLOUD_DIR/$name.ipynb" \
        --output-dir "$CLOUD_DIR/runs" --output "${s}_executed" \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 >"$log" 2>&1; then
    tail -n 40 "$log"
    echo
    echo "FAILED at $name. The partly executed notebook is NOT saved by nbconvert on failure; the full error is in $log."
    echo "Send that file to Claude. After fixing, resume with:  bash $0 $s"
    exit 1
  fi
  printf '   done in %d min\n' $(( ($(date +%s) - t0) / 60 ))
done

echo
echo "All requested steps finished. Key outputs:"
for f in results/02_chosen_settings.json results/03_summary.json figures/03_embedding_pca_umap.png figures/03_mouse_calls_per_model.png; do
  [[ -e "$TF_DIR/$f" ]] && echo "  $TF_DIR/$f"
done
echo "Bring them home with cloud/download.sh (run it on your Mac)."
