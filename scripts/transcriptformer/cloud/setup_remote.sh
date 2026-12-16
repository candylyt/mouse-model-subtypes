#!/usr/bin/env bash
# One-time setup ON THE RENTED GPU MACHINE. Run from anywhere:
#     bash ~/project/code/TranscriptFormer/cloud/setup_remote.sh
# Creates two Python environments (they need different package versions, so they are kept apart):
#   ~/tf-analysis : pandas / scikit-learn / anndata / jupyter, which run the three notebooks
#   ~/tfenv       : TranscriptFormer itself + its pinned PyTorch, called by notebook 02 as a command-line tool
# then downloads the TF-Exemplar weights and writes cloud/env.sh for run_pipeline.sh.
# Safe to re-run: finished parts are skipped.
set -euo pipefail

CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$(dirname "$CLOUD_DIR")"
DATA_DIR="$(dirname "$TF_DIR")"
ANALYSIS_ENV="${ANALYSIS_ENV:-$HOME/tf-analysis}"
TF_ENV="${TF_ENV:-$HOME/tfenv}"
TF_CKPT_ROOT="${TF_CKPT_ROOT:-$HOME/tf_checkpoints}"
MODEL="${MODEL:-tf-exemplar}"
TF_PACKAGE="${TF_PACKAGE:-transcriptformer}"     # e.g. TF_PACKAGE="transcriptformer==0.6.1" to pin a version

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "1/6 Checking the project files"
for f in tcga_expr.csv metabric_expr.csv mouse_expr.csv tcga_labels.csv metabric_labels.csv tcga_split.csv \
         mouse_samples.csv shared_genes.csv human_mouse_orthologs.tsv; do
  [[ -f "$DATA_DIR/$f" ]] || { echo "MISSING: $DATA_DIR/$f  (did upload.sh finish?)"; exit 1; }
done
[[ -f "$TF_DIR/tf_utils.py" ]] || { echo "MISSING: $TF_DIR/tf_utils.py"; exit 1; }
echo "project folder: $DATA_DIR"

say "2/6 Checking the GPU"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: this machine has no NVIDIA driver. Pick a GPU image with CUDA drivers installed."; exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$HOME" | tail -1 | awk '{print "free disk in home: " $4}'

say "3/6 Installing uv (Python environment manager)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

say "4/6 Analysis environment ($ANALYSIS_ENV)"
[[ -x "$ANALYSIS_ENV/bin/python" ]] || uv venv "$ANALYSIS_ENV" --python 3.11 -q
uv pip install --python "$ANALYSIS_ENV/bin/python" -q \
  pandas numpy scipy scikit-learn anndata h5py mygene umap-learn matplotlib \
  nbconvert nbformat ipykernel jupyterlab ipywidgets
"$ANALYSIS_ENV/bin/python" -c "import pandas, sklearn, anndata, umap, mygene; print('analysis env OK, pandas', pandas.__version__)"

say "5/6 TranscriptFormer environment ($TF_ENV)"
[[ -x "$TF_ENV/bin/python" ]] || uv venv "$TF_ENV" --python 3.11 -q
[[ -x "$TF_ENV/bin/transcriptformer" ]] || uv pip install --python "$TF_ENV/bin/python" -q "$TF_PACKAGE"
"$TF_ENV/bin/python" - <<'PY'
import importlib.metadata as m, torch, sys
print("transcriptformer", m.version("transcriptformer"), "| torch", torch.__version__, "| CUDA build", torch.version.cuda)
if not torch.cuda.is_available():
    print("\nPyTorch cannot see the GPU. Most often the machine's NVIDIA driver is older than this PyTorch needs."
          "\nFix: choose a machine image with a newer driver (CUDA 12.x), or ask Claude for a matching older install.")
    sys.exit(1)
print("GPU visible to PyTorch:", torch.cuda.get_device_name(0))
PY

say "6/6 Downloading $MODEL weights to $TF_CKPT_ROOT"
CKPT="$TF_CKPT_ROOT/${MODEL//-/_}"
if [[ ! -f "$CKPT/model_weights.pt" ]]; then
  "$TF_ENV/bin/transcriptformer" download "$MODEL" --checkpoint-dir "$TF_CKPT_ROOT"
fi
du -sh "$CKPT"

cat > "$CLOUD_DIR/env.sh" <<EOF
# written by setup_remote.sh on $(date); read by run_pipeline.sh
export TF_DATA_DIR="$DATA_DIR"
export TF_DIR="$TF_DIR"
export ANALYSIS_ENV="$ANALYSIS_ENV"
export TF_ENV="$TF_ENV"
export TF_CKPT_ROOT="$TF_CKPT_ROOT"
export MPLBACKEND=Agg
export PATH="\$HOME/.local/bin:\$PATH"
EOF

say "Setup finished"
echo "Next:  bash $CLOUD_DIR/run_pipeline.sh      (inside tmux, see README_cloud.md)"
