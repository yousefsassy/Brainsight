# BrainSight AI

**Hybrid CNN-Transformer segmentation of brain MRI FLAIR abnormality, with quantification and grounded
reporting.** CS495 Deep Learning project (MedTech — Mediterranean Institute of Technology), group HC_1:
Asma Turki, Youssef Sassi, Nour Guidara, Emna Smaali.

> **Research prototype — not a medical device.** Not clinically validated; outputs are not diagnoses.

## Status

Milestones M0–M1 accepted; **M2–M3 (A1–A5 models)** implemented and verified, awaiting review. No model
has been trained in this repository yet. The current state is always in [docs/INDEX.md](docs/INDEX.md).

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

## Repository layout

```
configs/splits/   frozen patient partition (byte-identical to Deliverable 2, hash-tested)
docs/             project knowledge base (start at docs/INDEX.md)
references/       original Deliverable 2 notebook (unmodified); private materials are git-ignored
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
