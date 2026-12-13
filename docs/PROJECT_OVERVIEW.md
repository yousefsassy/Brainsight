# Project overview

**BrainSight AI — Hybrid CNN-Transformer Architecture for Brain Tumor Segmentation, Quantification and
Intelligent Reporting in MRI Images** (proposed expanded title).
Original academic title: *Attention-Based Deep Learning for Brain Tumor Segmentation in MRI Images.*

| | |
|---|---|
| Course | CS495 Deep Learning, MedTech — Mediterranean Institute of Technology (SMU), Fall 2026 |
| Theme | Smart Healthcare & Biomedical AI (HC) |
| Group | HC_1 — Asma Turki, Youssef Sassi, Nour Guidara, Emna Smaali |
| Proposal status | Accepted with revisions (REQUIREMENTS.md §3) |
| Repository | https://github.com/yousefsassy/Brainsight (public) |

> **Research prototype.** BrainSight AI is an academic project. It is not a medical device, is not
> clinically validated, and must not be used for diagnosis or treatment decisions.

## Problem

Pixel-level segmentation of the **FLAIR abnormality** in 2D brain MRI slices of lower-grade glioma
patients (LGG MRI Segmentation dataset, TCGA/TCIA, 110 patients), followed by mask-derived measurements
and a grounded, plain-language findings report.

## Research contribution

A controlled comparison of attention gates and a Transformer bottleneck added to a U-Net, all trained
from scratch on the same patient-level split:

A1 Standard U-Net · A2 Attention U-Net · A3 U-Net + Transformer bottleneck · A4 Hybrid Transformer
Attention U-Net (the professor-requested advanced model) · A5 A4 + auxiliary slice classification.

Minimum scope: A1, A2, A4. Desired: A3, A5. Segmentation quality and experimental validity take priority
over application features.

## System components

1. Preprocessing (M1) 2. Segmentation networks (M2–M5) 3. Auxiliary slice classification (A5)
4. Mask quantification in pixel units (M6) 5. Prediction agreement and optional uncertainty (M6)
6. Grounded report generation with template fallback (M7) 7. Streamlit app (M8).
Pipeline and models: [ARCHITECTURE.md](ARCHITECTURE.md).

## Roles

| Who | Role |
|---|---|
| Team HC_1 | Owners: approve milestones and decisions, contact the professor, write the academic report |
| ChatGPT | Architect, research advisor, planner, independent reviewer |
| Claude (Claude Code) | Implementation, investigation, testing, documentation, debugging, reporting |

Claude follows architectural advice with independent judgment: disagreements are written up in
[DECISIONS.md](DECISIONS.md) before significant changes.

## Starting point (verified)

Deliverable 2 notebook: dataset cleaning (3,929 unique slices), frozen patient split (77/17/16),
preprocessing, and a 5-epoch A1 run (validation patient macro-Dice 0.5989; no test evaluation).
Audit: [NOTEBOOK_AUDIT.md](NOTEBOOK_AUDIT.md).
