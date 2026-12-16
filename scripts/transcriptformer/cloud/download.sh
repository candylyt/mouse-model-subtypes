#!/usr/bin/env bash
# Run ON YOUR MAC after the pipeline finished. Copies the results back into this TranscriptFormer folder:
#   embeddings/ results/ figures/ logs/ cloud/runs/ (executed notebooks with all outputs)
# The large intermediate inputs/ folder is left on the machine unless you add --with-inputs.
#
#   bash download.sh USER@HOST [REMOTE_DIR] [--with-inputs]     REMOTE_DIR defaults to ~/project/code
#   SSH_OPTS="-p 22022 -i ~/.ssh/id_ed25519" bash download.sh root@1.2.3.4
set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$(dirname "$CLOUD_DIR")"
HOST="${1:?usage: bash download.sh USER@HOST [REMOTE_DIR] [--with-inputs]}"
# shellcheck disable=SC2088  # "~" is meant to expand on the remote machine
REMOTE_DIR="~/project/code"; WITH_INPUTS=0
for a in "${@:2}"; do
  if [[ "$a" == "--with-inputs" ]]; then WITH_INPUTS=1; else REMOTE_DIR="$a"; fi
done
DIRS="embeddings results figures logs cloud/runs"
[[ $WITH_INPUTS == 1 ]] && DIRS="$DIRS inputs"

echo "Fetching from $HOST:$REMOTE_DIR/TranscriptFormer ($DIRS) into $TF_DIR"
# shellcheck disable=SC2086
ssh ${SSH_OPTS:-} "$HOST" "cd $REMOTE_DIR/TranscriptFormer && tar -czf - \$(for d in $DIRS; do [ -e \$d ] && echo \$d; done)" \
  | tar -xzf - -C "$TF_DIR"
echo "Done. Main files:"
for f in results/03_summary.json results/mouse_predictions_transcriptformer.csv figures/03_embedding_pca_umap.png; do
  [[ -e "$TF_DIR/$f" ]] && echo "  $TF_DIR/$f"
done
echo "Remember to STOP or DELETE the rented machine so it stops billing."
