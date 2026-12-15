# BrainSight AI

**Hybrid CNN-Transformer segmentation of brain MRI FLAIR abnormality, with quantification and grounded
reporting.** CS495 Deep Learning project (MedTech — Mediterranean Institute of Technology), group HC_1:
Asma Turki, Youssef Sassi, Nour Guidara, Emna Smaali.

> **Research prototype — not a medical device.** Not clinically validated; outputs are not diagnoses.

## Status

M0–M4 accepted; M5 final test evaluation done; M6–M8 (quantification, reporting, Streamlit app) are
implemented and runtime-verified; the M9 final notebook is done and awaiting review. The current state is always in [docs/INDEX.md](docs/INDEX.md).

## What it will do

Train five U-Net-family architectures from scratch on the LGG MRI Segmentation dataset (110 TCGA patients)
and compare them on a fixed patient-level split: Standard U-Net, Attention U-Net, U-Net + Transformer
bottleneck, Hybrid Transformer Attention U-Net, and a multi-task variant with slice classification.
The best model feeds mask-derived measurements (pixel units), a grounded report and a Streamlit app.
See [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).

## Setup

Requirements: Python 3.11–3.13 (3.12 reference), [uv](https://docs.astral.sh/uv/), and for GPU training
an NVIDIA driver supporting CUDA 13.0.

```powershell
git clone https://github.com/yousefsassy/Brainsight.git
cd Brainsight
uv sync                                   # installs the locked environment into .venv
uv run python scripts/check_env.py        # confirms PyTorch and CUDA
uv run pytest                             # smoke tests
```

Without uv: `python -m venv .venv`, activate it, then `pip install -r requirements.txt` followed by
`pip install -e . --no-deps`. (With `uv pip`, add `--index-strategy unsafe-best-match`, because the
file lists PyPI and the PyTorch CUDA index together.)

**Google Colab:** keep Colab's PyTorch and run `pip install -e .` from a clone; `pyproject.toml` uses loose
bounds so the preinstalled PyTorch is kept. On a T4, use fp16 with gradient scaling (no native bf16).

**Environment variables:** copy `.env.example` to `.env` and run commands with
`uv run --env-file .env ...`. Data, runs and checkpoints default to `./data`, `./runs`, `./checkpoints`
and are never committed.

## Streamlit dashboard

Run from the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and obtain the trusted M5 export from the team. The ZIP already includes its top-level `m5/`
folder. Skip extraction if the bundle is already installed.

```bash
export PATH="$HOME/.local/bin:$PATH"
unzip -n ~/Downloads/brainsight_m5_bundle.zip -d checkpoints
uv sync --group app
uv run python scripts/export_models.py verify checkpoints/m5
BRAINSIGHT_RUNS_DIR="$PWD/checkpoints/m5" uv run --group app streamlit run app/streamlit_app.py --server.port 8501
```

Open [localhost:8501](http://localhost:8501). On Windows, unpack the export under
`checkpoints\m5` and use `scripts\start_app.bat`. The analyzer verifies the manifest before
loading the selected network and runs on CPU. A2 Attention U-Net (seed 43) is the default.

**MRI Analyzer** accepts a single 256 × 256 unsigned 8-bit LGG TIFF or lossless PNG with
pre-contrast, FLAIR and post-contrast channels in that order. Confirm provenance from the
original export. Dimensions and colors alone cannot establish sequence identity. Never
use photographs, screenshots or converted grayscale scans. JPEG is lossy. PDFs can only
show a local first-page preview when Poppler’s `pdftoppm` is available. Uploads are limited
to 5 MB.

To enable demos, run `uv run python -c "from brainsight.data import download_dataset; download_dataset()"`.
Choose **Demo images**, then a **Validation patient** and an **MRI slice**. All 643 slices
from the 17 validation patients are available, including slices with empty annotations.
Patient numbers follow sorted dataset IDs. Expand **Dataset details** to see the original ID.
Each patient opens on a slice with the largest annotated area for demonstration purposes.

**Generate Report** uses local Ollama with `qwen3:8b` when installed (`ollama pull qwen3:8b`).
Only structured findings reach the local model. Failed validation or connection errors
produce a deterministic report. Downloads use Markdown. This academic prototype has no
clinical validation.

**Research Results** reads saved evaluation and parameter evidence from `docs/evidence/`.
All 15 runs contribute to the comparison. Epoch curves are limited to available logs
(one selected run per architecture in the supplied bundle). No evaluation runs on page load.

## Final notebook (M9)

[notebooks/BrainSight_AI_Final_Notebook.ipynb](notebooks/BrainSight_AI_Final_Notebook.ipynb) (rendered:
`notebooks/BrainSight_AI_Final_Notebook.html`) presents the problem, data, architectures A1–A5, methods and
results. It is built from `notebooks/source/` and reads only saved artifacts: no GPU, dataset, checkpoint or
Ollama is needed, and nothing is trained or re-evaluated.

```powershell
uv sync --group app --group notebook
uv run --group app --group notebook python scripts/build_notebook.py
```

The public build shows no patient images. `--private` writes a version with dataset images to the
git-ignored `data/notebook_private/` (needs the local dataset cache and evaluation outputs).

## Repository layout

```
configs/splits/   frozen patient partition (byte-identical to Deliverable 2, hash-tested)
docs/             project knowledge base (start at docs/INDEX.md)
references/       original Deliverable 2 notebook (unmodified); private materials are git-ignored
app/              Streamlit research workstation (M8)
notebooks/        final notebook (generated) and its Markdown sources
scripts/          command-line tools (environment, data preparation, model profiling)
src/brainsight/   Python package shared by scripts, notebook and app
tests/            pytest suite
data/, checkpoints/   local only (git-ignored)
```

Modules for data, models, training, evaluation, quantification, reporting and the app are added by
their milestones ([docs/ROADMAP.md](docs/ROADMAP.md)).

## Dataset

[LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
(Buda et al.), downloaded with KaggleHub; not redistributed here.
See [docs/DATASET_SPECIFICATION.md](docs/DATASET_SPECIFICATION.md).
