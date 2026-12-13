# BrainSight AI — Comparative Analysis of Attention, Transformer and Multi-task Architectures for Brain MRI Segmentation

| | |
|---|---|
| Course | **CS495 Deep Learning** — MedTech, Mediterranean Institute of Technology (SMU), Fall 2026 |
| Theme | Smart Healthcare & Biomedical AI |
| Group | **HC_1** — Asma Turki, Youssef Sassi, Nour Guidara, Emna Smaali |
| Repository | <https://github.com/yousefsassy/Brainsight> |
| Document | Final notebook (milestone M9), December 2026 |

> **Research prototype.** BrainSight AI is an academic project. It is not a medical device, it is not
> clinically validated, and none of its outputs is a diagnosis.

**How this notebook works.** Every number shown is read from a saved, verified artifact in the repository
(`docs/evidence/*.json`, `configs/`) or computed in a cell from our own modules (`src/brainsight/`). The notebook
trains nothing, never loads a checkpoint for test inference and never re-evaluates the test set. It runs on a
CPU in under a minute (about 11 s on the development PC), without a GPU, the dataset, model checkpoints or Ollama (*artifact-only mode*).

Two optional local resources add content when present: the dataset cache `data/cache/lgg_v2_slices.npz`
(aggregate dataset statistics) and, in the **private submission export only**, patient-derived images
(MRI slices, predicted masks, application screenshots). The public notebook never displays those images.

Naming: milestones are M0–M9; architectures are **A1–A5**.

<!-- cell -->

## Contents

| Background | Methods | Results | System | Closing |
|---|---|---|---|---|
| 1. Abstract | 5. Preprocessing and augmentation | 9. Experimental results | 13. Intelligent reporting | 15. Discussion |
| 2. Problem definition and motivation | 6. Architecture design | 10. Ablation study and interpretation | 14. Deployment and Streamlit | 16. Limitations and future work |
| 3. Research objectives and hypotheses | 7. Training methodology | 11. Qualitative segmentation analysis | | 17. Conclusion |
| 4. Dataset and exploratory data analysis | 8. Evaluation methodology | 12. Classification and quantification | | 18. References and reproducibility |

```python
import hashlib
import platform

import brainsight_nb as nb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

nb.style()
torch.set_grad_enabled(False)  # the notebook only inspects models; it never trains
torch.manual_seed(0)

# Fingerprint every saved artifact this notebook reads; Section 18 checks that none changed.
ARTIFACTS = sorted(nb.EVIDENCE.glob("*.json")) + [nb.ROOT / "configs/eval/m5_test_protocol.json"]
HASHES_AT_START = {nb.rel(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ARTIFACTS}

status = pd.DataFrame(
    [
        ("Mode", "private submission export" if nb.PRIVATE else "public, artifact-only"),
        ("Python / PyTorch", f"{platform.python_version()} / {torch.__version__}"),
        ("Saved evidence files read", len(ARTIFACTS)),
        ("Dataset cache (optional)", "present" if nb.CACHE.exists() else "absent"),
        ("Private evaluation figures", "present" if nb.PRIVATE_EVAL.exists() else "absent"),
    ],
    columns=["Item", "Value"],
)
nb.show(status, "Notebook environment")
```

<!-- cell -->

## 1. Abstract

We segment the **FLAIR abnormality** in 2D brain MRI slices of the public LGG MRI Segmentation dataset
(110 lower-grade glioma patients, 3,929 unique slices of 256 × 256 pixels with pre-contrast, FLAIR and
post-contrast channels). Five architectures sharing one U-Net backbone were implemented and trained **from
random initialization**: A1 Standard U-Net, A2 Attention U-Net (additive attention gates on the skip
connections), A3 U-Net with a Transformer bottleneck, A4 Hybrid Transformer Attention U-Net (both components)
and A5, which adds an auxiliary slice-classification head to A4. A1–A4 form a 2 × 2 factorial design.

Each architecture was trained with three seeds under one frozen configuration (15 runs): per-slice z-score
normalization, 0.5 · BCE + 0.5 · soft Dice loss, AdamW, early stopping on the validation patient macro Dice of
17 patients. The 16 held-out test patients were evaluated **once**, under a protocol committed before test
inference.

On the test set, mean patient macro Dice (± sample SD over seeds) was **A1 0.865 ± 0.020, A2 0.859 ± 0.011,
A3 0.843 ± 0.008, A4 0.837 ± 0.013, A5 0.808 ± 0.031**. The validation ranking was different
(A3 ≈ A2 > A4 > A1 > A5). Of six planned paired contrasts, only **A5 − A4 = −0.029** (95 % bootstrap CI
[−0.050, −0.011], Holm-adjusted p = 0.010) survives correction for multiplicity: the auxiliary classification task
lowered segmentation quality on both subsets. We found **no evidence that attention gates or the Transformer
bottleneck improve patient Dice** under these conditions; the test set is too small to establish that they harm
it. A1, the simplest model, is the numerical test leader, but its margin over A2 lies within the seed spread.

The system adds deterministic mask measurements in pixel units, a structured findings report with an optional
narrative from a pretrained, locally run Qwen3 8B model (validated against the findings, with a template
fallback), and a Streamlit application whose default model (A2, seed 43) was fixed before testing.

<!-- cell -->

## 2. Problem definition and motivation

**Segmentation, not classification.** A classifier answers one question per image (*is there an abnormality?*).
A segmentation model answers it for every pixel: given an image $x \in \mathbb{R}^{3\times256\times256}$ it outputs
a probability map $\hat{p} \in [0,1]^{256\times256}$, and the binary mask
$\hat{y}_{ij} = \mathbb{1}[\hat{p}_{ij} > 0.5]$. Pixel-level output gives three things a slice label cannot:

* **Localization** — where the abnormality is (centroid, bounding box, contour) in image coordinates;
* **Quantification** — how large it is (area in pixels, share of the image, shape descriptors);
* **Verifiability** — an overlay a reader can check against the image, region by region.

**The image–mask unit.** Each training example is a pair: a 3-channel MRI slice and a binary mask of the same
size drawn by an annotator. The pair is the unit of learning, augmentation and evaluation; the two must always be
transformed together and never separated across data subsets.

**What the masks annotate.** The masks delineate the **FLAIR hyperintense abnormality** — the region that appears
bright on the FLAIR sequence (dataset README: "manual FLAIR abnormality segmentation masks"). This is not a
delineation of tumour sub-regions (enhancing tumour, necrosis, oedema) and may include non-tumoural or infiltrative
signal. Every patient in the dataset has a lower-grade glioma, so an empty mask means *no annotated abnormality on
this slice*, never a healthy subject. Throughout this notebook the target is called the **FLAIR abnormality**.

**Why it is hard.** Abnormalities occupy about 1 % of all pixels, two thirds of the slices contain none, sizes range
from 7 pixels to 12 % of the image, image brightness varies strongly between patients and scanners, and only 110
patients are available. Clinically, manual delineation is slow and variable, which motivates automated
segmentation as a research tool.

<!-- cell -->

## 3. Research objectives and hypotheses

The professor's revision asked us to keep the topic, add an advanced component (we chose a Transformer bottleneck)
and compare it against the Standard U-Net and the Attention U-Net. We framed this as a controlled comparison in
which the five models differ **only** in the added components (same backbone widths, data, split, loss, optimizer,
schedule, epoch budget, selection rule and seeds).

| Contrast (planned before training) | Question | Working hypothesis of the proposal |
|---|---|---|
| A2 − A1 | Do attention gates help? | H1: gates suppress irrelevant skip features and improve Dice |
| A3 − A1 | Does Transformer context help? | H2: global self-attention at the bottleneck improves Dice |
| A4 − A2 | Transformer, given attention | H2 holds with gates present |
| A4 − A3 | Attention, given the Transformer | H1 holds with the Transformer present |
| (A4 − A3) − (A2 − A1) | Are the two components complementary? | H3: positive interaction |
| A5 − A4 | Does auxiliary slice classification help segmentation? | H4: multi-task learning regularizes the shared encoder |

Secondary objectives: compare the A5 head with presence derived from the mask itself; measure small-abnormality
performance, measurement accuracy, cost and calibration; deliver real inference in an application.

**Hypotheses versus observations.** H1–H4 were the motivating expectations of the proposal. Before any training our
own architecture review already rated the benefit as uncertain (small data: 77 training patients; a CNN bottleneck
that already has a large receptive field) and stated that A5 must not be assumed better than A4. The protocol
therefore asks for effect sizes with intervals and honest null results. The outcome of each hypothesis is reported
in Sections 9–10 and summarized in Section 17; observations made *after* evaluation (for example the different
validation and test rankings, or the gradient probe of A5) are labelled as such and are not hypothesis tests.
