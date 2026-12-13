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

## Streamlit app (M8)

```powershell
uv sync --group app                                   # adds Streamlit to .venv (not while training)
uv run --group app streamlit run app/streamlit_app.py # opens http://localhost:8501
```

Five pages: **Overview** (dataset facts from `docs/evidence/`, architectures, pipeline, limitations),
**MRI Analysis** (validation slice or uploaded LGG TIFF → probability, mask, overlay, contour/box/centroid,
attention, pixel measurements, A5 classifier agreement, annotation comparison), **Architecture
Comparison** (several checkpoints on one validation slice), **Experimental Results** (curves and tables
read live from `runs/`), **Reporting** (structured findings, template report, optional local LLM,
exports). Checkpoints are discovered from finished runs in `runs/`; nothing can be uploaded except a TIFF
slice. The local LLM is optional: start Ollama yourself (`ollama serve`, model `qwen3:8b`); the app
never starts it and falls back to the template report. Test-set slices are never shown.

**For teammates (Windows, no training needed).** The default model is A2 (D-033); all five stay
selectable.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone this repository, and
   download the dataset once (`uv run python scripts/prepare_data.py`; needed for validation slices,
   not for uploads).
2. Get the model bundle from the team share (never from Git) and unpack it to `checkpoints\m5\`
   (it contains `MANIFEST.json`). It is produced with `uv run python scripts/export_models.py export`
   and checked with `uv run python scripts/export_models.py verify checkpoints/m5`.
3. Double-click `scripts\start_app.bat` (or run it from PowerShell). It verifies the bundle, installs
   the app group and opens http://localhost:8501. Without a local `runs\` it uses `checkpoints\m5\`;
   `BRAINSIGHT_RUNS_DIR` overrides both.

No GPU is required: inference runs on CPU (about 70–85 ms per slice here) and the GPU option appears
only when CUDA is available. The lock installs CUDA builds of PyTorch, which also run on CPU (a
lighter CPU-only PyTorch install is possible but has not been tested). Ollama is optional: without it
the deterministic template report is used and the reason is shown. Without checkpoints the app still
opens and says that no checkpoint is loadable.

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
