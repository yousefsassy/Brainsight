# Architecture

Status: **PROPOSED** for everything not yet implemented. Only the Deliverable 2 U-Net (A1) exists, in the
reference notebook. Numbers marked *measured* come from M0 scratch measurements; *estimated* numbers
must be re-measured when the models are implemented (M2–M3).

## 1. System pipeline

```
MRI slice (3 × 256 × 256, uint8 TIFF)
  → preprocessing (validate, /255, CHW)                                   [M1]
  → segmentation network A1…A5 (trained from scratch)                     [M2–M5]
      ├─ per-pixel logits → probability → binary mask (threshold)
      └─ A5 only: slice-level abnormality logit
  → quantification from the predicted mask (pixels, % of image)           [M6]
  → reliability: classification/segmentation agreement, optional MC dropout [M6]
  → structured findings (JSON) → template report (always) / LLM report (optional, validated) [M7]
  → Streamlit app (upload or pick a test slice, show overlay, measures, report) [M8]
```

The deep learning model is the core; quantification is deterministic geometry; the LLM only rephrases
structured findings.

## 2. Model identifiers

Milestones are **M0–M9**. To avoid a clash, architectures use **A1–A5** in all code, configs, results
and documents (decision D-004).

| ID | Name | Code name | Role |
|---|---|---|---|
| A1 | Standard U-Net | `unet` | Mandatory baseline (R-REV-3) |
| A2 | Attention U-Net | `attention_unet` | Mandatory baseline (R-REV-3) |
| A3 | U-Net + Transformer bottleneck | `transformer_unet` | Ablation (completes the 2 × 2 design) |
| A4 | Hybrid Transformer Attention U-Net | `hybrid_unet` | Mandatory advanced model (R-REV-2) |
| A5 | BrainSight Multi-task Hybrid | `multitask_hybrid_unet` | Research extension (A4 + slice classification) |

A3 is named "U-Net + Transformer bottleneck", not "TransUNet", because it is not the TransUNet of
Chen et al. (2021), which uses a ViT encoder over CNN features with pretrained weights.

A1–A4 form a 2 × 2 factorial design (attention gates × Transformer bottleneck); see
[EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) §2.

## 3. Shared CNN backbone (A1, verified from the notebook)

`DoubleConv(c_in, c_out)` = 2 × [3×3 conv (no bias) → BatchNorm → ReLU]. Max-pool 2×2 down,
`ConvTranspose2d(k=2, s=2)` up, concatenation skips, 1×1 output conv. All A2–A5 keep these widths so
differences come from the added components.

| Stage | Output (B = batch) |
|---|---|
| input | B × 3 × 256 × 256 |
| enc1 | B × 32 × 256 × 256 |
| enc2 | B × 64 × 128 × 128 |
| enc3 | B × 128 × 64 × 64 |
| enc4 | B × 256 × 32 × 32 |
| bottleneck | B × 512 × 16 × 16 |
| dec4 / dec3 / dec2 / dec1 | B × 256 × 32² / 128 × 64² / 64 × 128² / 32 × 256² |
| output | B × 1 × 256 × 256 logits |

A1 trainable parameters: **7,763,041** (*measured*, matches the notebook).
A1 training step on synthetic tensors, RTX 3060, bf16 autocast (*measured*): batch 8 → 64 ms
(≈125 img/s), peak 0.85–1.54 GiB; batch 32 → peak 3.1–4.3 GiB.

## 4. Added components

### 4.1 Attention gates (A2, A4, A5)

Additive attention gates (Oktay et al., 2018) on the four skip connections: skip feature `x` and gating
signal `g` from the decoder are projected by 1×1 convs to `F_int` channels, summed, ReLU, 1×1 conv to one
channel, sigmoid → coefficient map α ∈ [0,1] that multiplies `x` before concatenation.
Proposed `F_int = C_skip / 2` (128, 64, 32, 16). *Estimated* extra parameters ≈ 0.1 M.

Open choice (decide in M2): gating signal taken (a) from the coarser decoder level with `x`
down-sampled to match, as in Oktay et al., or (b) from the up-sampled decoder feature at the skip's
resolution (simpler, common). Default proposal: (a), following the original paper.

### 4.2 Transformer bottleneck (A3, A4, A5)

Information flow (preliminary specification from the brief, with two stabilizing details marked †):

```
c  = CNN bottleneck                         B × 512 × 16 × 16
t  = Conv1×1(512→256)(c)                    B × 256 × 16 × 16
t  = flatten → tokens                       B × 256 tokens × 256 dim
t  = t + P   (learnable, 1 × 256 × 256)     spatial position embedding
t  = 2 × TransformerEncoderLayer(d=256, heads=8 (head dim 32), MLP 512, dropout 0.1, GELU, pre-norm†)
t  = LayerNorm(t) → reshape                 B × 256 × 16 × 16
z  = c + γ · Conv1×1(256→512)(t)            residual fusion; γ learnable scalar, initialised to 0†
z  → decoder (unchanged)
```

| Item | Value |
|---|---|
| Extra parameters | ≈ **1.383 M** (*measured* for the two encoder layers, 1,054,208, plus projections, position embedding and final norm) |
| A3 total | ≈ 9.15 M (*estimated*) |
| A4 total | ≈ 9.25 M (*estimated*) |
| Extra compute | ≈ 0.4 GMAC per image vs ≈ 12 GMAC for the CNN (≈ +3 %, *estimated*) |
| Attention memory | 8 heads × 256 × 256 scores per image: negligible |

† **Pre-norm** layers train more stably than post-norm on small data. **γ = 0 at start** makes A3/A4
begin as their CNN counterparts (A1/A2) and lets training decide how much global context to add. Both
are implementation details of "residual feature fusion", not architecture changes; they are proposals
until approved (D-008).

### 4.3 Classification head (A5)

`z` (fused bottleneck, B × 512 × 16 × 16) → global average pool → Linear(512→128) → ReLU →
Dropout(0.1) → Linear(128→1) → slice logit. *Estimated* ≈ 66 K parameters. Target = 1 if the slice's
ground-truth mask has any foreground. Loss `L = L_seg + λ · BCE(cls)`, λ chosen on validation
(proposed grid {0.1, 0.3, 1.0}).

## 5. Independent assessment

1. **Correctness:** the specification is consistent: 16 × 16 = 256 tokens, 256 dim / 8 heads = 32 per
   head, residual fusion restores 512 channels for the unchanged decoder.
2. **Feasibility:** easily fits 12 GB. The Transformer adds ~3 % compute; the full-resolution CNN layers
   dominate time and memory.
3. **Expected benefit is uncertain.** After four poolings the CNN bottleneck already has a large receptive
   field, and the data are small (77 training patients, 922 positive training slices). The Transformer may
   bring little; A3 vs A1 and A4 vs A2 must be reported honestly, including null results.
4. **Overfitting:** +18 % parameters, concentrated in the bottleneck. Mitigations: dropout, weight decay,
   augmentation, γ = 0 start, early stopping on validation, multi-seed reporting.
5. **Position embeddings** fix the input at 256 × 256. All dataset slices are 256 × 256; the app must
   enforce this size rather than interpolate embeddings.
6. **A5 risk:** slice-level presence is easy to derive from the segmentation itself (predicted area > 0).
   The head only adds value if it beats that derived classifier or improves segmentation; both are
   evaluated (protocol §5). A5 must not be assumed better than A4.
7. **Parameter confound:** if A3/A4 beat A1/A2, part of the gain could be capacity. A parameter-matched
   wider U-Net is a possible extra control, but it is **not planned** (scope); the γ ablation and reported
   parameter counts are the minimum.
8. **Not proposed:** deep supervision, multi-scale attention modules, pretrained encoders, 3D models.
   Each adds scope without being required.

## 6. Code layout (target; directories are created when their milestone implements them)

```
src/brainsight/
├── reproducibility.py     seeds, worker seeding                      (M0, exists)
├── data/                  acquisition, pairing, dedup, splits, transforms, Dataset (M1)
├── models/                blocks, A1–A5, attention gate, transformer bottleneck  (M2–M3)
├── training/              losses, train loop, checkpoints, config loading        (M4)
├── evaluation/            metrics, distances, statistics                         (M5)
├── quantification/        mask geometry                                          (M6)
└── reporting/             findings schema, template and LLM reports              (M7)
scripts/   command-line entry points (check_env.py exists)
configs/   experiment configs (M4) and frozen splits (exists)
app/       Streamlit application (M8)
notebooks/ final notebook importing brainsight (M9)
results/   curated metrics tables and figures (M5+)
tests/     pytest suite
```

The notebook, training scripts and app import the same modules; no model or metric code is duplicated
in notebooks.
