#!/usr/bin/env bash
# Run ON YOUR MAC. Packs only the files the pipeline needs (~1 GB of CSVs, compressed on the way) and sends them
# to the GPU machine over SSH, keeping the same folder layout (<remote_dir>/TranscriptFormer/...).
#
#   bash upload.sh USER@HOST [REMOTE_DIR]            REMOTE_DIR defaults to ~/project/code
#   SSH_OPTS="-p 22022 -i ~/.ssh/id_ed25519" bash upload.sh root@1.2.3.4     (custom port / key, e.g. RunPod, vast.ai)
#   bash upload.sh --bundle-only                     just make tf_cloud_bundle.tar.gz next to the code folder,
#                                                    for providers where you upload through a web page instead of SSH
set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$(dirname "$CLOUD_DIR")"
CODE_DIR="$(dirname "$TF_DIR")"
cd "$CODE_DIR"

REQUIRED=(tcga_expr.csv metabric_expr.csv mouse_expr.csv tcga_labels.csv metabric_labels.csv tcga_split.csv
          mouse_samples.csv shared_genes.csv human_mouse_orthologs.tsv)
OPTIONAL=(results/all_human_results.csv species_check_embeddings/summary.csv)   # used by notebook 03 for comparisons
FILES=()
for f in "${REQUIRED[@]}"; do [[ -f "$f" ]] || { echo "missing required file: $CODE_DIR/$f"; exit 1; }; FILES+=("$f"); done
for f in "${OPTIONAL[@]}"; do [[ -f "$f" ]] && FILES+=("$f"); done
for f in results/mouse_predictions_*.csv; do [[ -f "$f" ]] && FILES+=("$f"); done
FILES+=(TranscriptFormer)
EXCLUDES=(--exclude 'TranscriptFormer/_scratch' --exclude 'TranscriptFormer/_tf_out' --exclude '__pycache__'
          --exclude '.DS_Store' --exclude 'TranscriptFormer/cloud/runs' --exclude 'TranscriptFormer/cloud/env.sh'
          # earlier outputs stay home: the machine starts fresh, so old embeddings can't be silently reused
          --exclude 'TranscriptFormer/inputs' --exclude 'TranscriptFormer/embeddings' --exclude 'TranscriptFormer/results'
          --exclude 'TranscriptFormer/figures' --exclude 'TranscriptFormer/logs')

export COPYFILE_DISABLE=1            # no macOS "._" metadata files inside the archive
echo "Packing from: $CODE_DIR"
printf '  %s\n' "${FILES[@]}"

if [[ "${1:-}" == "--bundle-only" ]]; then
  out="$CODE_DIR/tf_cloud_bundle.tar.gz"
  tar "${EXCLUDES[@]}" -czf "$out" "${FILES[@]}"
  ls -lh "$out"
  echo "Upload it to the machine, then there run:  mkdir -p ~/project/code && tar -xzf tf_cloud_bundle.tar.gz -C ~/project/code"
  exit 0
fi

HOST="${1:?usage: bash upload.sh USER@HOST [REMOTE_DIR]   (or --bundle-only)}"
REMOTE_DIR="${2:-~/project/code}"
# shellcheck disable=SC2086
ssh ${SSH_OPTS:-} "$HOST" "echo connected to \$(hostname)"
echo "Sending (a few minutes for ~1 GB)..."
# shellcheck disable=SC2086
tar "${EXCLUDES[@]}" -czf - "${FILES[@]}" | ssh ${SSH_OPTS:-} "$HOST" \
  "mkdir -p $REMOTE_DIR && tar -xzf - -C $REMOTE_DIR && ls $REMOTE_DIR"
# (harmless 'Ignoring unknown extended header keyword' lines from Linux tar about macOS metadata can be ignored)
echo
echo "Uploaded to $HOST:$REMOTE_DIR"
echo "Next, on the machine:  bash $REMOTE_DIR/TranscriptFormer/cloud/setup_remote.sh"
