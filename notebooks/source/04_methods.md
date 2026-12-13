## 7. Training methodology

### 7.1 One controlled configuration

All 15 runs used the frozen configuration `configs/train/m5_main.toml` (D-020); only the architecture and the seed
change between runs. Hyperparameters were inherited from Deliverable 2 or fixed by the validation-only pilots of
Section 5.3; none was tuned per architecture.

```python
import tomllib

cfg = tomllib.loads((nb.ROOT / "configs/train/m5_main.toml").read_text(encoding="utf-8"))
explain = {
    "normalization": "per-slice, per-channel z-score (Section 5.2)",
    "dice_mode": "soft Dice pooled over the whole batch",
    "dice_smooth": "Dice smoothing constant",
    "bce_weight": "weight of BCEWithLogits",
    "dice_weight": "weight of soft Dice",
    "cls_weight": "λ, weight of the A5 classification loss (fixed a priori)",
    "lr": "AdamW learning rate",
    "weight_decay": "AdamW decoupled weight decay",
    "batch_size": "slices per optimization step",
    "num_workers": "data-loader worker processes",
    "max_epochs": "epoch budget (same for every run)",
    "early_stopping_patience": "epochs without improvement",
    "scheduler_factor": "ReduceLROnPlateau factor",
    "scheduler_patience": "ReduceLROnPlateau patience",
    "threshold": "probability threshold for validation metrics",
    "precision": "bf16 autocast on the GPU",
    "deterministic": "deterministic cuDNN kernels",
    "variant": "experiment variant name",
}
nb.show(
    pd.DataFrame(
        [(k, v, explain.get(k, "")) for k, v in cfg.items()],
        columns=["Setting", "Value", "Meaning"],
    ),
    "Frozen training configuration (identical for A1–A5 and seeds 42, 43, 44)",
    "configs/train/m5_main.toml",
)
```

<!-- cell -->

### 7.2 Initialization and forward propagation

Convolution and linear weights use PyTorch's default (Kaiming-uniform) initialization, batch-norm scales start at 1
and shifts at 0, the position embedding is drawn from a truncated $\mathcal{N}(0, 0.02^2)$ and $\gamma = 0$. A
forward pass maps a batch of 16 normalized slices to logits $z \in \mathbb{R}^{16\times1\times256\times256}$ (and,
for A5, slice logits $s \in \mathbb{R}^{16\times1}$).

### 7.3 Loss functions

Let $k$ index every pixel of every slice in the batch, $y_k \in \{0,1\}$ the annotation, $z_k$ the logit and
$p_k = \sigma(z_k)$.

**Binary cross-entropy with logits** (computed from $z_k$ directly, which is numerically stable):

$$\mathcal{L}_{\mathrm{BCE}} = -\frac{1}{N}\sum_{k}\Big[y_k \log \sigma(z_k) + (1-y_k)\log\big(1-\sigma(z_k)\big)\Big].$$

**Soft Dice loss** [10], pooled over the batch (smoothing 1). It optimizes overlap directly and is insensitive to the
large number of easy background pixels:

$$\mathcal{L}_{\mathrm{Dice}} = 1 - \frac{2\sum_k p_k y_k + 1}{\sum_k p_k + \sum_k y_k + 1}.$$

**Segmentation loss:** $\;\mathcal{L}_{\mathrm{seg}} = 0.5\,\mathcal{L}_{\mathrm{BCE}} + 0.5\,\mathcal{L}_{\mathrm{Dice}}$.
BCE gives well-behaved per-pixel gradients ($\partial\mathcal{L}_{\mathrm{BCE}}/\partial z_k = (p_k - y_k)/N$); Dice
counteracts the 1 % foreground prevalence.

**A5 auxiliary loss:** with slice labels $c_b$ and slice logits $s_b$,
$\mathcal{L}_{\mathrm{cls}} = \mathrm{BCE}(s, c)$ and the total loss is
$\;\mathcal{L} = \mathcal{L}_{\mathrm{seg}} + \lambda\,\mathcal{L}_{\mathrm{cls}}$ with $\lambda = 0.3$, fixed before
training (no grid search, to keep the validation set for model selection only).

```python
from brainsight.training.losses import soft_dice_loss, training_loss

print(inspect.getsource(training_loss))
# Why batch-pooled Dice (D-011): a slice with no annotation and a faint prediction.
target = torch.zeros(2, 1, 256, 256)
target[0, 0, 100:140, 100:140] = 1  # slice 0: annotated square; slice 1: empty
logits = torch.full((2, 1, 256, 256), -8.0)
logits[0, 0, 100:140, 100:140] = 6.0
logits[1, 0, 10:14, 10:14] = 2.0  # 16 faint false-positive pixels on the empty slice
for mode in ("slice", "batch"):
    print(f"soft Dice loss, {mode:5s} mode: {soft_dice_loss(logits, target, mode).item():.3f}")
```

<!-- cell -->

With per-slice Dice the 16 faint pixels on the empty slice alone cost almost a full loss unit, because an empty slice
contributes $1 - 1/(\sum p + 1)$; the batch-pooled form weighs them against all annotated pixels in the batch. The
pilot comparison of the two forms was inconclusive (Section 5.3), so the pre-stated rule kept the batch form.

### 7.4 Backpropagation and optimization

Autograd applies the chain rule from $\mathcal{L}$ back through the decoder, gates, Transformer and encoder to every
parameter $\theta$. Parameters are updated with **AdamW** [9] (decoupled weight decay), learning rate
$\eta = 10^{-4}$, $\beta = (0.9, 0.999)$, $\epsilon = 10^{-8}$, weight decay $\lambda_{wd} = 0.01$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2,\quad
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda_{wd}\,\theta_{t-1}\right),$$

with bias-corrected moments $\hat m_t = m_t/(1-\beta_1^t)$, $\hat v_t = v_t/(1-\beta_2^t)$.

* **Learning-rate schedule:** `ReduceLROnPlateau` on the validation patient Dice: the rate halves after 5 epochs
  without improvement.
* **Early stopping:** training stops after 15 epochs without improvement of the validation patient Dice, at most 100
  epochs. Every run had the same budget; no run was shortened because of poor early scores.
* **Checkpoint selection:** `best.pt` holds the weights of the epoch with the highest validation patient macro Dice
  at threshold 0.5 (ties → earlier epoch; D-006). `last.pt` holds the full state for resumption.
* **Mixed precision:** forward and backward passes run under bfloat16 autocast on the RTX 3060; losses and metrics
  are computed in float32. Unlike float16, which needs loss scaling [20], bfloat16 keeps float32's exponent range.
* **Reproducibility:** one integer seed per run seeds Python, NumPy and PyTorch, the data-loader generator and every
  worker; cuDNN runs deterministically. Runs are reproducible on the same hardware and software, not bit-identical
  across GPUs or drivers.

```python
nb.flow_diagram(
    [
        [
            ("77 training patients\n2,714 slices", "data"),
            ("shuffle, batch 16", "data"),
            ("augment: shared flip +\nrotation (image & mask)", "data"),
            ("per-slice z-score", "data"),
            ("forward pass\n(bf16 autocast)", "conv"),
            ("logits (+ A5 slice logit)", "conv"),
        ],
        [
            ("loss: 0.5·BCE + 0.5·Dice\n(+ 0.3·BCE_cls for A5)", "loss"),
            ("backpropagation\n(autograd)", "loss"),
            ("AdamW step\nlr 1e-4, wd 0.01", "loss"),
            ("end of epoch:\nvalidation pass, 17 patients", "up"),
            ("patient macro Dice\nat threshold 0.5", "up"),
            ("LR plateau (5), early\nstop (15), best.pt\nwhen improved", "up"),
        ],
    ],
    "End-to-end training loop (one run = one architecture × one seed)",
    notes=[
        "Validation data are never augmented and never used for weight updates; the test set is not touched "
        "during training."
    ],
)
```

<!-- cell -->

### 7.5 Why three seeds under identical conditions

A single run mixes the effect of the architecture with the luck of its initialization and data order. With 17
validation patients, the validation patient Dice of one run moves by several hundredths between neighbouring
epochs. Training every architecture with the same three seeds (42, 43, 44) under identical conditions gives a seed
standard deviation for every metric: a difference between architectures smaller than this spread cannot be
attributed to the architecture. Five architectures × three seeds = **15 runs**, all completed (Section 9.1).

## 8. Evaluation methodology

### 8.1 Overlap metrics and empty-mask conventions

From the pixel counts $TP, FP, FN, TN$ of the binary prediction at threshold 0.5 (Dice [24]; metric choice follows
the recommendations of [15] for small, imbalanced structures):

$$\mathrm{Dice} = \frac{2\,TP}{2\,TP + FP + FN},\quad \mathrm{IoU} = \frac{TP}{TP+FP+FN},\quad
\mathrm{Precision} = \frac{TP}{TP+FP},\quad \mathrm{Recall} = \frac{TP}{TP+FN},\quad
\mathrm{Specificity} = \frac{TN}{TN+FP}.$$

| Metric | Aggregation | Role |
|---|---|---|
| **Patient macro Dice** (primary) | counts pooled over each patient's slices → Dice per patient → mean over patients: $\frac{1}{P}\sum_{p}\mathrm{Dice}\big(\sum_{s\in p} TP_s, \sum_{s\in p} FP_s, \sum_{s\in p} FN_s\big)$ | every patient weighs the same; the unit of statistical analysis |
| Global Dice, IoU, precision, recall, specificity | counts pooled over all slices of the subset | dominated by patients with large abnormalities |
| Positive-slice Dice | mean slice Dice over slices with annotation | delineation quality where there is something to find |
| Empty-slice FP rate | share of annotation-free slices with ≥ 1 predicted pixel | false alarms |

**Conventions** (shared by training and evaluation code): both masks empty → Dice = IoU = precision = recall = 1;
empty prediction on an annotated slice → all 0; any prediction on an empty slice → Dice = IoU = precision = 0,
recall = 1. Checked below with our own implementation on three synthetic slices:

```python
from brainsight.evaluation.metrics import surface_distances
from brainsight.training.metrics import segmentation_metrics

counts = np.array(
    [[0, 0, 0, 65536], [0, 0, 40, 65496], [0, 12, 0, 65524]]
)  # tp, fp, fn, tn per slice
cases = ["both empty", "annotation missed", "false positive on empty slice"]
rows = [
    {
        "Slice": c,
        **{
            k: segmentation_metrics(counts[[i]], ["p"])[k]
            for k in ("patient_dice", "precision", "recall")
        },
    }
    for i, c in enumerate(cases)
]
nb.show(
    pd.DataFrame(rows).round(3), "Empty-mask conventions (segmentation_metrics on synthetic counts)"
)

test_fg = audit["subsets"]["test"]["fg_percent"]
print(
    f"Pixel accuracy of a model that predicts no abnormality anywhere on the test set: {100 - test_fg:.2f} % "
    "(Dice 0, recall 0)."
)
```

<!-- cell -->

**Why pixel accuracy would mislead.** Because about 99 % of test pixels are background, the useless all-background
predictor above scores 98.9 % pixel accuracy. Accuracy and specificity are dominated by true negatives; Dice, IoU,
precision and recall ignore $TN$ and measure only what happens on and around the abnormality. Specificity is
reported for completeness but is uninformative here.

### 8.2 Boundary distances

On slices where both masks are non-empty, with $\partial A$, $\partial B$ the 4-neighbour boundary pixels of the
prediction and the annotation, and $d(a, \partial B)$ the Euclidean distance (pixels) to the nearest boundary pixel:

$$\mathrm{HD95} = \max\Big(P_{95}\{d(a,\partial B)\}_{a\in\partial A},\; P_{95}\{d(b,\partial A)\}_{b\in\partial B}\Big),\qquad
\mathrm{ASSD} = \frac{\sum_{a\in\partial A} d(a,\partial B) + \sum_{b\in\partial B} d(b,\partial A)}{|\partial A| + |\partial B|}.$$

Distances are **undefined** when either mask is empty. Such slices are never silently dropped: annotated slices
with an empty prediction are counted as **missed**, predictions on empty slices as **false positive on empty**, and
both counts are always reported. Aggregation: mean over a patient's defined slices, then mean over patients. All
distances are in pixels (no spacing is available) and 2D (slice thickness unknown). ASSD follows [14].

```python
pred = np.zeros((64, 64), bool)
truth = np.zeros((64, 64), bool)
truth[20:40, 20:40] = True
pred[22:42, 20:40] = True  # same square shifted down by 2 px
hd95, assd = surface_distances(pred, truth)
print(f"Synthetic square shifted by 2 px: HD95 = {hd95:.2f} px, ASSD = {assd:.2f} px")
```

<!-- cell -->

### 8.3 Classification, calibration and measurement metrics

* **Slice presence.** Label = the slice has any annotated pixel. Two scores are evaluated: the **A5 head**
  probability $\hat q$ and a **mask-derived** score, the maximum pixel probability $\max_{ij}\hat p_{ij}$
  (thresholding it at 0.5 is exactly "predicted area > 0", so every architecture gets a presence detector for free).
  Accuracy, precision, recall, specificity and F1 at 0.5; **AUROC** by ranks (Mann–Whitney,
  $\mathrm{AUROC} = \frac{R_+ - n_+(n_+ + 1)/2}{n_+ n_-}$ with $R_+$ the rank sum of positives); **AUPRC** as
  step-wise average precision $\sum_k (R_k - R_{k-1}) P_k$.
* **Calibration** (A5 head only; the max pixel probability is a ranking score, not a slice probability):
  Brier score $\frac{1}{n}\sum_b (\hat q_b - c_b)^2$ and expected calibration error over 15 equal-width bins
  $\mathrm{ECE} = \sum_{m} \frac{|B_m|}{n}\,\big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\big|$ [21].
* **Area and centroid errors.** Per slice, area error $\Delta = A_{\mathrm{pred}} - A_{\mathrm{true}}$ (px):
  mean absolute error, signed bias, relative error $\Delta / A_{\mathrm{true}}$ on annotated slices (undefined when
  $A_{\mathrm{true}} = 0$, counted separately), Pearson $r$, and Bland–Altman agreement [22]: bias ± 1.96 SD of $\Delta$
  on slices with annotated or predicted foreground. Centroid distance (px) when both masks are non-empty.

### 8.4 Size strata

Annotated slices are split into small / medium / large at the 33rd and 67th percentiles of **training**
positive-slice areas (≤ 893.8 px, ≤ 2,310.6 px, above), fixed before test evaluation. Per stratum: positive-slice
Dice and detection rate (slices with $TP > 0$).

### 8.5 The frozen test protocol

The test set was evaluated exactly once. Before any test prediction existed, the full protocol — checkpoints with
their SHA-256 hashes, thresholds, metrics, conventions, contrasts, statistics and the qualitative example rule —
was computed from validation and training data only and committed (D-036). The test command refused to run on a
dirty working tree, a checkpoint whose hash differed, or existing test output.

```python
prov = nb.evidence("m5_test_provenance.json")
p = protocol
rows = [
    ("Protocol frozen at", p["frozen_at"]),
    ("Code commit of the evaluation", nb.final()["provenance"]["evaluation_commit"][:10]),
    ("Working tree clean at test time", nb.final()["provenance"]["working_tree_clean"]),
    (
        "Test inference window",
        f"{nb.final()['provenance']['started']} → {nb.final()['provenance']['finished']}",
    ),
    (
        "Checkpoints hash-verified",
        f"{nb.final()['provenance']['checkpoints_verified']} / {len(p['runs'])}",
    ),
    ("Primary metric", f"{p['primary']['metric']} at {p['primary']['threshold']}"),
    ("Inference", p["inference"]["precision"]),
    ("Secondary threshold rule", p["secondary_threshold"]["rule"]),
    ("Statistics", p["statistics"]["effect"]),
]
nb.show(
    pd.DataFrame(rows, columns=["Item", "Value"]),
    "Frozen protocol and provenance (excerpt)",
    "configs/eval/m5_test_protocol.json, docs/evidence/m5_final_evaluation.json",
)
```

<!-- cell -->

### 8.6 Patient-level statistics

The unit of analysis is the **test patient** ($n = 16$). For each architecture, a patient's Dice is averaged over the
three seeds; each planned contrast compares these paired values ($d_i$ = difference for patient $i$).

* **Effect size:** mean paired difference $\bar d$ with a 95 % **percentile bootstrap** confidence interval [13]:
  resample the 16 patients with replacement 10,000 times (fixed seed) and take the 2.5th and 97.5th percentiles of
  the resampled means.
* **Test:** exact two-sided **Wilcoxon signed-rank** test [11] on $d_i$ (ranks of $|d_i|$, statistic $W^+$ = sum of
  ranks of positive differences; exact null distribution by enumeration).
* **Multiplicity:** **Holm** step-down adjustment [12] over the six planned contrasts: with ordered p-values
  $p_{(1)} \le \dots \le p_{(m)}$, $\;p^{\mathrm{Holm}}_{(i)} = \max_{j \le i} \min\big(1, (m - j + 1)\,p_{(j)}\big)$.
  Holm was added to the protocol before test inference (D-036).

With 16 patients the power is low: the protocol reports intervals and effect sizes and does not claim significance
from unadjusted p-values. Below, the Holm adjustment is recomputed from the saved raw p-values with our own function
and compared with the saved adjusted values:

```python
from brainsight.evaluation.stats import holm

for subset in ("validation", "test"):
    c = nb.final()["subsets"][subset]["contrasts"]
    raw = [x["wilcoxon"]["p"] for x in c]
    assert np.allclose(holm(raw), [x["wilcoxon"]["p_holm"] for x in c])
print("Holm-adjusted p-values reproduced from the saved raw p-values (validation and test).")
```
