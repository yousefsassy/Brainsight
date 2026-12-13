## 11. Qualitative segmentation analysis

Examples were **not** chosen by appearance. The frozen protocol fixed the rule before test inference: from the
deployment default's (A2 s43) test predictions at threshold 0.5, rank the annotated slices by slice Dice and take the
90th, 50th and 10th percentile and the worst slice, plus the empty slice with the largest false-positive area; the
FLAIR-only example is the median FLAIR-only positive slice of **validation** (no FLAIR-only patient is in test).
Each architecture is shown with its best-validation seed. The images come from the saved evaluation outputs; no new
inference was run for this notebook.

```python
for k, v in protocol["qualitative_examples"].items():
    print(f"{k}: {v}")
```

<!-- cell -->

```python
nb.private_figure(
    nb.PRIVATE_EVAL / "figures/examples_deployment_default.png",
    "Figure 11.1 — Deployment default A2 s43: FLAIR, annotation, prediction (p > 0.5) and overlay "
    "(green true positive, orange false positive, violet false negative).",
    width=760,
)
```

<!-- cell -->

* **Successful predictions (90th percentile, median).** The large, bright abnormality is delineated almost exactly
  (slice Dice 0.960); at the median (0.897) the outline is right but part of a darker, heterogeneous interior is left
  out — errors concentrate where the FLAIR signal inside the annotation is not uniformly bright.
* **Under-segmentation (10th percentile, 0.431).** A large, irregular annotated region with moderate contrast: the
  model captures one bright part and misses most of the rest (violet).
* **Missed small abnormality (worst positive slice, 0.000).** The annotation consists of two small fragments of a few
  dozen pixels; nothing is predicted. Small abnormalities are the dominant failure mode (Section 9.5).
* **False positive on an empty slice.** The slice shows only a small, bright oval region of tissue and has no
  annotation; A2 labels part of it. Bright FLAIR signal without an annotation is the typical false-positive pattern.
* **FLAIR-only validation patient (median, 0.880).** All three input channels are FLAIR; the delineation is still
  good on this slice, although the two FLAIR-only validation patients score lower on average than complete-sequence
  patients (Section 12.5).

```python
nb.private_figure(
    nb.PRIVATE_EVAL / "figures/examples_all_architectures.png",
    "Figure 11.2 — The same slices for each architecture (best-validation seed).",
    width=900,
)
```

<!-- cell -->

**Comparison across architectures.** On easy slices all five models agree within about 0.01 Dice. They diverge on the
hard ones: on the 10th-percentile slice A1 reaches 0.804, A3 0.695, A2 0.431, A4 0.462, and **A5 predicts nothing**
(0.000), a complete miss of a large abnormality. On the empty slice A1 predicts nothing (Dice 1 by convention), A2 a
part of the bright region, and A3, A4 and A5 almost all of it. The worst positive slice is missed by every model.
These are single slices: they illustrate the aggregate findings, they do not establish them.

```python
nb.private_figure(
    nb.PRIVATE_EVAL / "figures/attention_maps.png",
    "Figure 11.3 — Attention coefficients α of the finest (256 px) and coarsest (32 px) gates of A2, A4 "
    "and A5; contour: annotation.",
    width=900,
)
```

<!-- cell -->

**Attention maps.** The finest gates are nearly uniform; the coarsest gates of A2 and A4 concentrate on the
annotated abnormality, consistent with the localization ratios of Section 10.3. They also light up the bright region
of the empty slice: the gates highlight bright FLAIR signal whether or not it is annotated, which explains why they
cannot prevent that false positive. In A5 the coarsest gate forms a ring around the region rather than covering it
(ratio < 1 in two seeds). Attention maps show where features are passed, not why a pixel is classified; they are
not explanations of the decision.

## 12. Classification and mathematical quantification

### 12.1 A5's classification head versus mask-derived presence

The A5 head predicts whether a slice contains annotated abnormality. Every segmentation model also answers that
question implicitly: the slice is positive if any pixel exceeds 0.5, i.e. if $\max_{ij}\hat p_{ij} > 0.5$. Test
results (204 positive and 368 empty slices):

```python
CLS = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "Specificity": "specificity",
    "F1": "f1",
    "AUROC": "auroc",
    "AUPRC": "auprc",
}
rows = []
for a in nb.ARCHS:
    m = nb.final()["subsets"]["test"]["per_arch"][a]["metrics"]
    rows.append(
        {
            "Score": f"{a} mask-derived (max p)",
            **{k: nb.mean_sd(m[f"classification.mask_derived.{v}"], 3) for k, v in CLS.items()},
        }
    )
m5 = nb.final()["subsets"]["test"]["per_arch"]["A5"]["metrics"]
rows.append(
    {
        "Score": "A5 classification head",
        **{k: nb.mean_sd(m5[f"classification.head.{v}"], 3) for k, v in CLS.items()},
    }
)
nb.show(pd.DataFrame(rows), "Slice presence on test (threshold 0.5; AUROC/AUPRC threshold-free)")
calib = {k: nb.mean_sd(m5[f"classification.head.{k}"], 3) for k in ("brier", "ece")}
dis = {
    k: m5[f"classification.disagreement.{k}"]["mean"]
    for k in ("rate", "head_positive_mask_empty", "head_negative_mask_present")
}
print(f"A5 head calibration: Brier {calib['brier']}, ECE (15 bins) {calib['ece']}")
print(
    f"Head/mask disagreement: {dis['rate']:.1%} of slices (head positive, mask empty: {dis['head_positive_mask_empty']:.1f}; "
    f"head negative, mask present: {dis['head_negative_mask_present']:.1f}; mean per seed)"
)
```

<!-- cell -->

```python
nb.figure(
    "fig08_classification_roc_pr.png",
    "Figure 12.1 — ROC and precision–recall curves on test: A5 head and mask-derived scores.",
)
nb.figure("fig09_classification_confusion.png", "Figure 12.2 — Confusion matrices at 0.5 (test).")
nb.figure(
    "fig10_a5_calibration.png",
    "Figure 12.3 — Reliability diagram of the A5 head (test).",
    width=760,
)
```

<!-- cell -->

The head is accurate (AUROC about 0.98) and reasonably calibrated (ECE about 0.03), and slightly above A5's *own*
mask-derived score. It is **not** better than the presence derived from the masks of A1–A4 (AUROC about 0.985),
which cost nothing extra; this difference was not tested statistically. In the application the head is therefore an
informational second opinion: when head and mask disagree (about 3 % of test slices) the report says so and the
mask is shown unchanged — it is never suppressed or overridden.

### 12.2 Mask quantification: algorithms

All measurements are deterministic geometry on the binary mask $\hat y \in \{0,1\}^{H\times W}$ (`brainsight.quantification`),
in **pixels**; coordinates are array indices with origin top-left, $x$ = column, $y$ = row. They are not anatomical.

| Quantity | Definition |
|---|---|
| Area | $A = \sum_{i,j} \hat y_{ij}$ (px²) |
| Image coverage | $100 \cdot A / (H W)$ (% of image pixels; $HW = 65{,}536$) |
| Centroid | $\bar x = \frac{1}{A}\sum_{\hat y_{ij}=1} j,\;\; \bar y = \frac{1}{A}\sum_{\hat y_{ij}=1} i$ |
| Bounding box | inclusive $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$; width $= x_{\max} - x_{\min} + 1$ |
| Perimeter $P$ | contour length through boundary-pixel centres (Benkrid–Crookes weights, as `skimage.measure.perimeter`): a square of side $n$ gives $4(n-1)$, a single pixel 0 |
| Equivalent diameter | $d = \sqrt{4A/\pi}$, the diameter of a disk with the same area |
| Circularity | $4\pi A / P^2$: about 1 for a disk, lower for elongated or irregular shapes; undefined if $P = 0$, may exceed 1 for tiny regions |
| Connected components | 8-connected labelling by breadth-first search (pixels touching at an edge or a corner belong to one region), measured individually, largest first |

**Worked example on a clearly labelled synthetic mask** (a disk of radius 20 px, a 6 × 6 square and a single pixel):

```python
from brainsight.quantification import measure_mask

mask = np.zeros((256, 256), bool)
mask[((yy - 90) ** 2 + (xx - 120) ** 2) <= 20**2] = True  # disk, radius 20 px
mask[180:186, 60:66] = True  # 6 × 6 square
mask[30, 200] = True  # single isolated pixel
meas = measure_mask(mask)
comp = pd.DataFrame(
    [
        {
            "Region": i + 1,
            "Area (px²)": c["area_px"],
            "Coverage (%)": round(c["percent_of_image"], 3),
            "Centroid (x, y)": f"({c['centroid']['x']:.1f}, {c['centroid']['y']:.1f})",
            "BBox w × h": f"{c['bounding_box']['width']} × {c['bounding_box']['height']}",
            "Perimeter (px)": round(c["perimeter_px"], 1),
            "Eq. diameter (px)": round(c["equivalent_diameter_px"], 1),
            "Circularity": None if c["circularity"] is None else round(c["circularity"], 3),
        }
        for i, c in enumerate(meas["components"])
    ]
)
nb.show(
    comp,
    f"measure_mask on a synthetic mask: {meas['n_components']} components, "
    f"total {meas['foreground']['area_px']} px² ({meas['foreground']['percent_of_image']:.2f} % of the image)",
)

disk, square = meas["components"][0], meas["components"][1]
assert square["area_px"] == 36 and square["perimeter_px"] == 4 * (6 - 1)
assert abs(disk["equivalent_diameter_px"] - np.sqrt(4 * disk["area_px"] / np.pi)) < 1e-9
print(
    f"Disk: area {disk['area_px']} px² vs πr² = {np.pi * 20**2:.0f} (digital disk); "
    f"equivalent diameter {disk['equivalent_diameter_px']:.1f} px vs 2r = 40"
)
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(mask, cmap="gray")
for c in meas["components"]:
    b = c["bounding_box"]
    ax.add_patch(
        plt.Rectangle(
            (b["x_min"] - 0.5, b["y_min"] - 0.5), b["width"], b["height"], fill=False, ec="#ffb000"
        )
    )
    ax.plot(c["centroid"]["x"], c["centroid"]["y"], "+", color="#e76f51", ms=9)
ax.set_title("Synthetic mask: boxes and centroids", fontsize=9)
plt.show()
```

<!-- cell -->

A real slice is measured the same way in the application (Section 14). In a recorded verification on a validation
slice, the deployment default predicted 2,081 px² against 2,182 px² annotated (Dice 0.948;
`docs/evidence/m8_app_verification.json`).

### 12.3 How accurate are the measurements? (test)

```python
QUANT = {
    "Area MAE (px²)": "quantification.area_mae_px",
    "Coverage MAE (%)": "quantification.coverage_mae_percent",
    "Bias (px²)": "quantification.area_bias_px",
    "Median rel. error": "quantification.relative_area_error_median",
    "Pearson r": "quantification.pearson_r_positive",
    "BA lower LoA (px²)": "quantification.bland_altman.loa_low_px",
    "BA upper LoA (px²)": "quantification.bland_altman.loa_high_px",
    "Centroid dist. (px)": "quantification.centroid_distance_px_mean",
}
nb.show(
    nb.arch_table("test", QUANT, digits=3),
    "Predicted versus annotated area and centroid on test (mean ± SD over seeds)",
)
nb.figure(
    "fig11_area_predicted_vs_annotated.png",
    "Figure 12.4 — Predicted versus annotated area per test slice (best-validation seed).",
)
nb.figure(
    "fig12_area_bland_altman.png",
    "Figure 12.5 — Bland–Altman agreement of predicted and annotated area (test).",
)
```

<!-- cell -->

Mean absolute area errors are 161–238 px² (about 0.25–0.36 % of the image), with a small positive median relative
error, but Bland–Altman limits of agreement of roughly ±1,900–2,500 px² show that individual slices can be far off.
Centroids are typically within about 5 px. These are **pixel** measurements of the predicted FLAIR abnormality on
one slice: the dataset has no pixel spacing, so no physical size, no volume and no tumour size can be derived, and
no left/right or anatomical location is reported.

### 12.4 Classification–segmentation disagreement and "double confirmation"

The professor's note "Double conf" has several readings (REQUIREMENTS.md N-07); one is double confirmation by two
predictors. A5 offers it: the agreement state (positive agreement, negative agreement, disagreement) is part of
every A5 report. The evidence above shows its limits: the second opinion comes from the same network, its
disagreements are rare, and A1–A4 masks detect presence at least as well.

### 12.5 Channel availability (validation only, descriptive)

```python
cg = nb.final()["subsets"]["validation"]["channel_groups"]
nb.show(
    pd.DataFrame(
        [
            {
                "Group": g.replace("_", " "),
                "Patients": v["patients"],
                **{a: f"{v['patient_dice_mean'][a]:.3f}" for a in nb.ARCHS},
            }
            for g, v in cg.items()
        ]
    ),
    "Validation patient Dice by channel availability (seed-averaged; no such patient in test)",
)
```

<!-- cell -->

The two FLAIR-only validation patients score lower (0.62–0.74 across architectures) than complete-sequence patients
(0.84–0.86); with two patients this is a description, not a test.

## 13. Intelligent reporting

### 13.1 Two very different models

| | Segmentation models A1–A5 | Language model |
|---|---|---|
| Origin | designed, implemented and **trained from scratch by our team** | **Qwen3 8B** [23], pretrained by the Qwen team, used as published (`qwen3:8b`, 4-bit, through Ollama) |
| Training by us | yes (15 runs, this notebook) | **none** — not trained, not fine-tuned |
| Role | produce the mask, the only source of findings | optionally rephrase structured findings into prose |
| Medical validity | research prototype | a general-purpose model, **not** a clinically validated medical language model |
| Required | yes | no: the deterministic template report always works offline |

### 13.2 Pipeline

```python
nb.flow_diagram(
    [
        [
            ("probability map\n+ mask (p > 0.5)", "conv"),
            ("measure_mask\n(pixels, components)", "up"),
            ("A5 only: head vs mask\nagreement state", "head"),
            ("structured findings\n(JSON, schema 1.0)", "data"),
            ("template narrative\n(deterministic, offline)", "data"),
            ("report (Markdown)\nalways available", "io"),
        ],
        [
            ("optional: de-identified\npayload (numbers only)", "loss"),
            ("Qwen3 8B via Ollama\nloopback only", "transformer"),
            ("validator: schema, presence,\nnumbers, forbidden terms", "loss"),
            ("accepted → LLM narrative,\nlabelled as such", "up"),
            ("rejected / unreachable →\ntemplate + reason", "io"),
        ],
    ],
    "Reporting pipeline: the LLM never sees images or identifiers and never changes a finding",
    notes=[
        "The tables and limitations of every report are template-generated; only two narrative paragraphs may come "
        "from the LLM."
    ],
)
```

<!-- cell -->

1. **Structured findings** (`build_findings`): presence, threshold, maximum and mean probability (raw, uncalibrated),
   all measurements, centroid and bounding box in image coordinates, A5 agreement state, warnings (border contact,
   tiny regions, identical channels) and fixed limitations.
2. **Deterministic report** (`template_narrative`, `render_report`): written from the findings only; the default.
3. **Optional LLM narrative.** The payload contains measurements and model type only — no image, file name, patient
   identifier or clinical metadata — and is sent only to a local model at a loopback address.
4. **Consistency checking** (`validate_narrative`): the reply must be the expected JSON; its presence statement must
   equal the findings; every number must exist in the findings (px² values must equal an area field, region counts
   must equal the component count); disagreement must be mentioned; and terms the findings cannot support are
   rejected — diagnoses, grades, physical units, anatomy and sides, treatment, prognosis, certainty words and other
   imaging findings.
5. **Fallback:** any failure (no model configured, unreachable, invalid output) yields the template report with the
   reason recorded.

### 13.3 Demonstration (offline, synthetic)

The synthetic mask of Section 12.2 is wrapped in a `Prediction` with a synthetic probability map and a made-up A5
classifier probability; the provenance marks it as a non-trained example.

```python
from brainsight.inference.predictor import Prediction
from brainsight.reporting import build_findings, generate_report, validate_narrative

demo = Prediction(
    image=synthetic,
    probability=np.where(mask, 0.93, 0.02).astype(np.float32),
    mask=mask,
    threshold=0.5,
    cls_probability=0.97,
    attention=None,
    warnings=[],
    provenance={
        "arch": "A5",
        "arch_name": nb.NAMES["A5"],
        "experiment": "synthetic demonstration",
        "seed": "–",
        "variant": "demo",
        "epoch": "–",
        "checkpoint_file": "none",
        "checkpoint_kind": "none (no model run)",
        "checkpoint_sha256": "none",
        "git_commit": "–",
        "git_dirty": None,
        "split_id": None,
        "validation_patient_dice": None,
        "development_checkpoint": True,
        "has_classifier": True,
        "has_attention": True,
    },
)
findings = build_findings(demo, source_name="synthetic.tif")
report = generate_report(findings, use_llm=False)
print("Report mode:", report.mode)
print("Narrative:", report.narrative["findings_text"])
print("Impression:", report.narrative["impression"])
print("Warnings:", findings["warnings"])
print("\nFirst lines of the rendered report:\n" + "\n".join(report.text.splitlines()[:16]))
```

<!-- cell -->

The validator applied to two narratives written for this demonstration — a faithful one and one that invents
clinical claims and numbers:

```python
import json as _json

faithful = dict(report.narrative)
invented = {
    "abnormality_detected": True,
    "findings_text": "A 14 mm tumour is seen in the left frontal lobe, with 2 regions totalling 1500 px².",
    "impression": "Confirmed low-grade glioma; recommend resection.",
}
for label, narrative in (("faithful (template)", faithful), ("invented", invented)):
    accepted, errors = validate_narrative(_json.dumps(narrative), findings)
    print(f"{label}: {'accepted' if accepted else 'rejected'}")
    for e in errors:
        print("   -", e)
```

<!-- cell -->

### 13.4 Verified examples with the real model

The real `qwen3:8b` was run on validation-slice findings during the M7/M8 verification (no test data, no images sent).
Recorded outcomes:

```python
llm = nb.evidence("m7_llm_reports.json")
nb.show(
    pd.DataFrame(
        [
            {
                "Case": c["case"].replace("_", " "),
                "Arch": c["arch"],
                "Agreement": c["agreement"].replace("_", " "),
                "Area (px²)": c["area_px"],
                "Report": c["report_mode"],
                "Fallback / validation errors": c["fallback_reason"]
                and (
                    c["fallback_reason"].split(":")[0]
                    + ("; " + "; ".join(c["validation_errors"]) if c["validation_errors"] else "")
                )
                or "–",
                "Seconds": c["seconds"],
            }
            for c in llm["cases"]
        ]
    ),
    f"Real LLM verification ({llm['llm'].split(' at ')[0]}, local)",
    "docs/evidence/m7_llm_reports.json",
)
```

<!-- cell -->

The validator caught real failures (an unsupported "confirmed", and a deliberately provoked clinical claim), and an
unreachable server produced the template with its reason. Residual limitation: numbers other than areas and region
counts are checked for existence, not for the quantity they are attached to, so LLM narratives stay labelled and the
template remains the default. LLM text is not part of any reported metric.

## 14. Deployment and Streamlit

### 14.1 Inference pipeline

```python
nb.flow_diagram(
    [
        [
            ("upload TIFF\n(or validation slice)", "data"),
            ("validate: uint8\n256×256×3", "data"),
            ("warnings: identical channels,\nnon-MRI background", "data"),
            ("per-slice z-score\n(from checkpoint)", "data"),
            ("model A1–A5\nCPU or GPU", "conv"),
            ("σ → probability map", "conv"),
        ],
        [
            ("threshold (default 0.5)\n→ mask", "up"),
            ("overlay, contour,\nheatmap, α maps", "up"),
            ("measurements\n(px, % of image)", "up"),
            ("findings JSON", "data"),
            ("template / LLM report", "io"),
            ("downloads: JSON,\nMarkdown, PNG", "io"),
        ],
    ],
    "From uploaded TIFF to measurements and report (brainsight.inference, .quantification, .reporting)",
    notes=[
        "Inputs of the wrong type, size or channel count are rejected; PNG/JPEG are rejected (no silent conversion)."
    ],
)
```

<!-- cell -->

### 14.2 The application

`app/streamlit_app.py` has five pages, all built on the same `brainsight` modules as this notebook:

| Page | Content |
|---|---|
| **Overview** | project scope, models available, environment, research-prototype notice |
| **Analysis** | upload a TIFF or pick a validation slice; model and seed selection; threshold slider (re-derived from stored probabilities, no re-inference); annotation toggle; attention maps (A2/A4/A5); measurements; A5 agreement panel |
| **Comparison** | the same slice through all five architectures (best-validation seeds), Dice when an annotation exists, latency and parameters |
| **Results** | the 15 runs, learning curves, γ; validation results and the final test evaluation shown separately |
| **Report** | structured findings, template report, optional LLM narrative (only on an explicit click, only at a loopback address, never while training runs), downloads |

* **Default model:** A2 seed 43 (D-033), chosen on validation **before** testing as a practical trade-off (fewer
  parameters, lower empty-slice false-positive rate). It stays the default although A1 leads numerically on test;
  changing it after seeing test results would be test-set selection (D-038). All five architectures stay selectable.
* **CPU/GPU:** CPU by default (72–82 ms per slice); GPU offered only when no training is running. At most two models
  are cached.
* **Portable checkpoints:** `scripts/export_models.py` writes an inference-only bundle (weights, preprocessing,
  provenance; no optimizer state) with a `MANIFEST.json` of SHA-256 hashes; the app refuses a checkpoint whose hash
  differs. Checkpoints are shared privately, never committed.
* The test subset is never listed in the application.

**Launching** (from the repository root, after receiving the checkpoint bundle in `checkpoints/m5/` or with `runs/`):

```text
uv sync --group app
uv run --group app streamlit run app/streamlit_app.py
```

or double-click `scripts\start_app.bat` on Windows (verifies the bundle first). The optional LLM needs Ollama with
`qwen3:8b` and `BRAINSIGHT_LLM_BASE_URL=http://127.0.0.1:11434/v1`, `BRAINSIGHT_LLM_MODEL=qwen3:8b` in `.env`.

```python
shots = sorted(nb.SCREENSHOTS.glob("*.png")) if nb.PRIVATE else []
captions = {
    "01_overview": "Overview",
    "02_analysis_A2_validation": "Analysis — A2 on a validation slice",
    "02b_analysis_A5_flair_only": "Analysis — A5 on a FLAIR-only validation slice",
    "03_comparison": "Comparison of the five architectures",
    "04_results": "Results page",
    "05_report_template": "Report — template",
    "05_report_llm": "Report — validated LLM narrative",
}
if shots:
    for s in shots:
        nb.private_figure(s, f"Screenshot — {captions.get(s.stem, s.stem)}", width=900)
else:
    nb.private_figure(
        nb.SCREENSHOTS / "02_analysis_A2_validation.png",
        "Application screenshots (seven pages and states, runtime-verified in M8)",
    )
```
