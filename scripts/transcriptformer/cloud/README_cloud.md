# Running on a rented cloud GPU

## Quick route: vast.ai (or any server with Jupyter in the browser)

No SSH or setup scripts needed. The notebooks in this folder install what they need themselves.

1. **Rent:** one NVIDIA GPU with **≥ 16 GB** (an RTX 4090/3090, L4, A10 or A100 all work), **≥ 50 GB disk**, a template with **Jupyter**. In vast.ai's search, set the **CUDA version filter to 12.8 or higher** so the machine's driver can run current PyTorch.
2. **Upload one file:** `tf_cloud_bundle.tar.gz`, found next to your `code` folder. It holds the data and code, ~200–300 MB compressed. Upload it with Jupyter's *Upload* button into the folder the file browser opens in. (To rebuild it after changing files: on your Mac, `bash upload.sh --bundle-only` in this folder.)
3. **Unpack it:** open a new notebook (or *New → Terminal*) in that same folder and run:
   ```
   !mkdir -p project/code && tar -xzf tf_cloud_bundle.tar.gz -C project/code
   ```
   (In a terminal, leave out the `!`.)
4. **Run** `project/code/TranscriptFormer/cloud/01_prepare_inputs.ipynb`, then `02_run_inference.ipynb`, then `03_evaluate.ipynb`, top to bottom (*Run → Run All Cells*). Open them **from the `cloud` folder**: the notebooks find the data from where they are.
   - 01's first cell installs any missing packages (pandas, scikit-learn, anndata, umap…) into the server's Python. It doesn't upgrade packages the server already has.
   - 02 builds TranscriptFormer's own environment and downloads the weights the first time (~10 min). It **stops with an explanation if PyTorch can't see the GPU**, instead of silently running for hours on the CPU.
5. **Bring results home:** in the file browser, download `TranscriptFormer/results/` and `TranscriptFormer/figures/` (right-click → Download; for whole folders, first run `!cd project/code && tar -czf tf_results.tar.gz TranscriptFormer/results TranscriptFormer/figures TranscriptFormer/embeddings TranscriptFormer/logs` and download that one file). Then **destroy the instance** so it stops billing.

---

## SSH route (any provider)

This folder is the cloud-GPU version of the pipeline. The three notebooks here run **the same analysis** as the Colab notebooks one folder up (they are generated from the same cells). Only the setup and paths differ: no Google Drive, no Colab runtime menu, and a script that runs everything unattended.

| file | runs on | what it does |
|---|---|---|
| `upload.sh` | your Mac | packs the needed files (~1 GB, compressed on the way) and sends them over SSH |
| `setup_remote.sh` | GPU machine | one time: checks the GPU, builds two Python environments, downloads the TF-Exemplar weights |
| `run_pipeline.sh` | GPU machine | runs notebooks 01 → 02 → 03 headless, stops at the first error |
| `download.sh` | your Mac | brings results, figures, logs and the executed notebooks back into `TranscriptFormer/` |
| `01/02/03_*.ipynb` | GPU machine | the notebooks (you can also open them interactively, see below) |

## 1 · Rent a machine

Any Linux machine with one NVIDIA GPU works. Suggested:
- **GPU:** at least 16 GB of GPU memory. An **L4 (24 GB)** or A10 is plenty; an A100 is faster but not needed. The whole job is roughly 1 hour of GPU time on a T4-class card, and less on these.
- **Image:** Ubuntu with **NVIDIA drivers and CUDA 12.x already installed** (often called a "Deep Learning", "PyTorch" or "CUDA" image).
- **Disk:** 50 GB or more.
- **Where:** your GCP account (Compute Engine VM with an L4), or Lambda, RunPod, vast.ai. All give you an SSH command like `ssh -p 22022 root@1.2.3.4`.

**Cost control:** stop or delete the machine as soon as `download.sh` has finished. Most providers bill while it's running, even when idle.

## 2 · Upload (on your Mac)

Open Terminal and go to this folder:

```bash
cd "/Users/candyliu/Desktop/Columbia/Fall 2026/COMS 4762 Machine Learning for Functional Genomics/Project/code/TranscriptFormer/cloud"
bash upload.sh USER@HOST
```

If the provider gives you a port and/or key, put them in `SSH_OPTS`:

```bash
SSH_OPTS="-p 22022 -i ~/.ssh/id_ed25519" bash upload.sh root@1.2.3.4
```

Files go to `~/project/code/` on the machine, with the same layout as on your Mac. Earlier outputs (`inputs/`, `embeddings/`, `results/`…) and `_scratch/` are **not** uploaded, so the cloud run starts fresh.

*If the provider only has a browser upload (no SSH):* run `bash upload.sh --bundle-only`. It creates `tf_cloud_bundle.tar.gz` next to the `code` folder. Upload that file, then in the machine's terminal run
`mkdir -p ~/project/code && tar -xzf tf_cloud_bundle.tar.gz -C ~/project/code`.

## 3 · Set up and run (on the GPU machine)

```bash
ssh USER@HOST                       # (with -p / -i if needed)
tmux new -s tf                      # keeps the run alive if your laptop sleeps or SSH drops
bash ~/project/code/TranscriptFormer/cloud/setup_remote.sh     # ~5–10 min, once
bash ~/project/code/TranscriptFormer/cloud/run_pipeline.sh     # ~1 h
```

- Detach from tmux with `Ctrl-b` then `d`. Come back later with `tmux attach -t tf`. If `tmux` is missing, `sudo apt-get install -y tmux`, or run with `nohup bash .../run_pipeline.sh > run.out 2>&1 &`.
- To run only some steps: `bash .../run_pipeline.sh 02 03`. Rerunning is safe, because notebook 02 skips datasets already embedded.
- Each step's full output is saved as `cloud/runs/NN_executed.ipynb` (every table and figure, viewable in Jupyter or VS Code) plus `cloud/runs/NN.log`.

## 4 · Download (on your Mac)

```bash
bash download.sh USER@HOST                     # add SSH_OPTS="..." as for upload
```

This puts `embeddings/`, `results/`, `figures/`, `logs/` and `cloud/runs/` into your local `TranscriptFormer/` folder. Add `--with-inputs` to also fetch the intermediate count files (not needed for the report). **Then stop the machine.**

## Optional: work interactively in Jupyter on the machine

```bash
# on the machine (inside tmux)
source ~/project/code/TranscriptFormer/cloud/env.sh
$ANALYSIS_ENV/bin/jupyter lab --no-browser --port 8888 --notebook-dir ~/project/code/TranscriptFormer/cloud
# on your Mac, in a second Terminal window
ssh -N -L 8888:localhost:8888 USER@HOST        # then open the http://localhost:8888/... link Jupyter printed
```

## If something goes wrong

| symptom | likely cause | what to do |
|---|---|---|
| `setup_remote.sh` says *PyTorch cannot see the GPU* | the machine's NVIDIA driver is older than the PyTorch that TranscriptFormer installs | pick an image with a newer driver (CUDA 12.x), or send Claude the output of `nvidia-smi` |
| step 02 fails in the **pilot** cell | the model's GPU-compiled attention doesn't work on this card/driver | send `cloud/runs/02.log` to Claude; the likely fix is the model's `--disable-compile-block-mask` option |
| `CUDA out of memory` | GPU smaller than 16 GB | rent a bigger GPU; batch size is already set automatically (4 below 40 GB, 16 above) |
| step 01 prints *mygene lookup failed* | the machine can't reach mygene.info | fine: only the `all`-gene sensitivity set loses a few old gene names |
| upload prints *Ignoring unknown extended header keyword* | macOS file metadata in the archive | harmless, ignore |

For any other failure: `run_pipeline.sh` prints where the log is. Send that log to Claude.

## Tested

The full cycle was tested on 11 Dec 2026 on a simulated machine: upload → setup → run → download, plus rerun/skip and failure handling. The real TranscriptFormer model was replaced by a stand-in that has the same command-line interface but produces fake embeddings, so everything except the model itself was exercised.
