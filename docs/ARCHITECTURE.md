# Architecture

Status: A1–A5 **IMPLEMENTED and verified** (M2–M3) in `src/brainsight/models/`; untrained. Numbers marked
*measured* come from the test suite (`tests/test_models.py`) or `docs/evidence/m3_model_profile.json`.
None of them is a training result.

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
  → Streamlit app (upload or pick a validation slice, show overlay, measures, report) [M8]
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

A1 trainable parameters: **7,763,041** (*measured*, test-enforced, identical to the notebook). Module
names (`enc1.layers.0`, `up4`, `output`, …) follow the notebook, and every A2–A5 state dict is A1's plus
only its added components (`gates.*`, `transformer.*`, `classifier.*`; test-enforced). Weights use PyTorch
default initialization, as in Deliverable 2. Input contract for all five: float (B, 3, 256, 256),
otherwise `ValueError`.

## 4. Added components

### 4.1 Attention gates (A2, A4, A5)

Additive attention gates (Oktay et al., 2018) on the four skip connections, gating signal from the
**coarser decoder level** (D-013), one implementation (`AttentionGate`) shared by A2, A4, A5:

```
x (skip, C × H × W), g (decoder, 2C × H/2 × W/2):   e4 ← bottleneck z, e3 ← d4, e2 ← d3, e1 ← d2
q = ReLU( Conv2×2,stride2(C→F_int, no bias)(x) + Conv1×1(2C→F_int)(g) )      F_int = C/2 (128,64,32,16)
α = bilinear_upsample( sigmoid( Conv1×1(F_int→1)(q) ), H × W )           α ∈ [0,1]
skip' = x · α  → concatenated with the up-sampled decoder feature, as in A1
```

Extra parameters: **261,604** (*measured*). The ≈ 0.1 M estimate assumed a 1×1 θ_x; the paper's 2×2
stride-2 θ_x (which sees every skip pixel instead of subsampling) holds 174,080 of them (D-018). No
output 1×1 conv + BN after gating (present in Oktay's code), so A2 − A1 is the gates only.
Verified (tests): α ∈ [0,1] at all levels; map sizes 256/128/64/32; a coarse gating spike and the
matching 2×2 skip block peak on the same pixels (no off-by-one in θ_x or the up-sampling); skip' = x · α.
`model(x, return_attention=True).attention` returns the four maps (finest first) for visualization;
otherwise none are kept beyond what autograd needs.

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
| Extra parameters | **1,383,169** (*measured*: encoder layers 1,054,208; projections 262,912; position embedding 65,536; final norm 512; γ 1) |
| A3 / A4 total | **9,146,210** / **9,407,814** (*measured*) |
| Step-time cost | A3 +6 % vs A1, A4 +6 % vs A2 (*measured*, §4.5) |

Implementation: `nn.TransformerEncoderLayer(batch_first=True, norm_first=True)` × 2 + final LayerNorm;
position embedding truncated N(0, 0.02²); γ a scalar parameter (`ModelConfig.gamma_init`, default 0).
No pretrained weights. † Pre-norm and γ₀ = 0 are APPROVED (D-008).

Verified (tests): tokens are the 256 spatial positions of one sample — perturbing one sample leaves the
others unchanged (train and eval), perturbing one token changes distant tokens of the same sample; with
γ = 0, A3/A4 reproduce A1/A2 bit-exactly given the same backbone weights.

**γ₀ = 0 gradient flow** (*measured* on real training batches, AdamW lr 1e-4, bf16, smoke loss, 200
steps ≈ 1.2 epochs; `gradient_flow` in the evidence file). Step 1: γ gets gradient, the branch gets
exactly zero — expected, since it is multiplied by γ. From step 2 the branch gets nonzero gradient. For
A3/A4 the onset is slow: branch gradient RMS is 1e-11–1e-8 in the first 100 steps, at or below AdamW's
ε = 1e-8, so its relative updates are 4–21 % of the CNN's at step 50 and 29–50 % at step 200
(|γ| ≈ 3e-3 and growing). A5 is faster (its classification gradient reaches the bottleneck directly).
Conclusion: delayed onset, not persistent starvation; keep γ₀ = 0. Documented alternative: γ₀ = 0.1 gives
the branch 20–60 % of the CNN's relative update from step 1 (same trace). Under bf16 autocast very small
γ · branch values round away in the forward sum, but gradients are unaffected.

### 4.3 Classification head (A5)

`z` (fused bottleneck, B × 512 × 16 × 16) → global average pool → Linear(512→128) → ReLU →
Dropout(0.1) → Linear(128→1) → raw slice logit (B × 1). **65,793** parameters; A5 total **9,473,607**
(*measured*). Verified (tests): changing the head's weights leaves the segmentation logits bit-identical
(no gating of the segmentation output); a classification loss alone reaches encoder and Transformer but
not the decoder. Target = 1 if the slice's
ground-truth mask has any foreground. Loss `L = L_seg + λ · BCE(cls)`, λ chosen on validation
(proposed grid {0.1, 0.3, 1.0}).

### 4.4 Model interface (`brainsight.models`)

```python
from brainsight.models import build_model

model = build_model("A4")  # "A1"…"A5" or code names; random init
model = build_model("A4", gamma_init=0.1)  # override a ModelConfig field
out = model(images)  # images: float (B, 3, 256, 256) -> ModelOutput
out.seg_logits  # (B, 1, 256, 256) raw logits; bf16 under autocast: .float() for the loss
out.cls_logits  # (B, 1) raw logit on A5, None otherwise
maps = model(images, return_attention=True).attention  # A2/A4/A5: four α maps, else None
ckpt = {"config": model.config.to_dict(), "state_dict": model.state_dict()}
model = build_model(ckpt["config"])
model.load_state_dict(ckpt["state_dict"])
```

No sigmoid is applied anywhere in the forward pass. `ModelConfig.from_dict` rejects unknown keys and
derived fields (`code_name`, component flags) that disagree with the ID.

### 4.5 Comparison (*measured*, reusable in the final notebook)

| ID | Architecture | Gates | Transformer | Cls head | Parameters | Δ vs A1 | Train step (ms) | img/s | Peak GiB |
|---|---|:-:|:-:|:-:|--:|--:|--:|--:|--:|
| A1 | Standard U-Net | – | – | – | 7,763,041 | – | 124.4 | 129 | 1.59 |
| A2 | Attention U-Net | ✓ | – | – | 8,024,645 | +3.4 % | 136.4 | 117 | 1.61 |
| A3 | U-Net + Transformer bottleneck | – | ✓ | – | 9,146,210 | +17.8 % | 132.4 | 121 | 1.71 |
| A4 | Hybrid Transformer Attention U-Net | ✓ | ✓ | – | 9,407,814 | +21.2 % | 144.7 | 111 | 1.73 |
| A5 | BrainSight Multi-task Hybrid | ✓ | ✓ | ✓ | 9,473,607 | +22.0 % | 145.2 | 110 | 1.73 |

RTX 3060 12 GB, torch 2.14.1+cu130, bf16 autocast, AdamW, deterministic cuDNN, batch 16; mean of 40 steps
after 10 warm-up steps, fed by the real M1 train loader (2 workers). Synthetic-tensor steps are within
1 % of these, so data loading is not a bottleneck. Peak = `max_memory_allocated` (reserved ≤ 2.06 GiB).
Eval forward, batch 16: 36–41 ms. Source: `docs/evidence/m3_model_profile.json`
(`uv run python scripts/profile_models.py --trace-gamma 0.0 0.1`).

## 5. Independent assessment

1. **Correctness:** the specification is consistent: 16 × 16 = 256 tokens, 256 dim / 8 heads = 32 per
   head, residual fusion restores 512 channels for the unchanged decoder.
2. **Feasibility (*measured*):** every model uses < 2.1 GiB at batch 16. Gates add ≈ 10 % step time,
   the Transformer ≈ 6 %; the full-resolution CNN layers dominate time and memory.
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
├── models/                blocks.py (DoubleConv, AttentionGate, TransformerBottleneck,
│                          ClassificationHead), network.py (ModelConfig, BrainSightUNet,
│                          build_model)                                    (M2–M3, exists)
├── training/              losses, train loop, checkpoints, config loading        (M4)
├── inference/             checkpoint loading, validated TIFF input, predict()     (M6, exists)
├── evaluation/            metrics, distances, statistics                         (M5)
├── quantification/        mask geometry, agreement, visualizations               (M6, exists)
└── reporting/             findings schema, template and LLM reports              (M7, exists)
scripts/   command-line entry points (check_env, prepare_data, inspect_pipeline, profile_models)
configs/   experiment configs (M4) and frozen splits (exists)
app/       Streamlit application (M8)
notebooks/ final notebook importing brainsight (M9)
results/   curated metrics tables and figures (M5+)
tests/     pytest suite
```

The notebook, training scripts and app import the same modules; no model or metric code is duplicated
in notebooks.
